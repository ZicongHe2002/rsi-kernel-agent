"""Opt-in declaration-scoped reading. The legacy search/CLI contract is unchanged.

A trusted host supplies the catalog; neither search text nor source prose can
supply targets or declarations. Lanes reserve reading opportunities, never
certify applicability. Search and complete-fetch checks stay in KnowledgeClient.
"""
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import re

from .discovery import _MAX_READS, _public_url, _coverage
from .knowledge import KnowledgeClient, KnowledgeError, RevisionConflict
from .retrieval_scope import (POLICY_VERSION, catalog_digest, classify_source,
                              validate_annotation_evidence, validate_catalog,
                              validate_requests)

_MAX_CHARS = 240000
_LINKS_PER_REQUEST = 8
_MAX_LINKS = 32
_SUMMARY_FIELDS = ('id', 'revision', 'title', 'category', 'excerpt', 'updated')


def _budget(value):
    if type(value) is not int or not 1 <= value <= _MAX_READS:
        raise KnowledgeError('Scoped read limit must be 1..100')


def _key(note_id, revision):
    return note_id + '@' + revision


def _summary(row):
    # Do not let tool-supplied declarations, labels, or bodies cross the boundary.
    return {field: row[field] for field in _SUMMARY_FIELDS if type(row.get(field)) is str}


def _logged_client(knowledge, log):
    if knowledge is None:
        return None

    async def call(name, args):
        entry = {'channel': 'knowledge', 'operation': name, 'request': dict(args),
                 'at': datetime.now(timezone.utc).isoformat(), 'status': 'unavailable'}
        log.append(entry)
        try:
            response = await knowledge._call(name, args)
            summary = {field: response[field] for field in
                       (*_SUMMARY_FIELDS, 'total', 'next_offset', 'offset', 'total_chars') if field in response}
            if type(response.get('results')) is list:
                summary['results'] = [_summary(row) for row in response['results'] if type(row) is dict]
            if type(response.get('content')) is str:
                summary['content_sha256'] = sha256(response['content'].encode('utf-8')).hexdigest()
        except KnowledgeError as error:
            entry['reason'] = str(error)
            raise
        except Exception as error:
            # Preserve failure isolation without leaking malformed response text.
            entry['reason'] = f'MCP {name} response logging failed ({type(error).__name__})'
            raise KnowledgeError(entry['reason']) from error
        entry.update(status='available', response=summary)
        return response
    return KnowledgeClient(call)


def _candidate(note_id, revision, origin, summary=None):
    return {**(summary or {}), 'id': note_id, 'revision': revision,
            'source_key': _key(note_id, revision), 'origin': origin,
            'per_request': {}, 'status': 'not_selected', 'rrf': [0, 1]}


def _membership(request, annotation, revision, rank):
    stale = annotation is not None and annotation['revision'] != revision
    trusted = None if stale else annotation
    relation = classify_source(request, trusted)
    if stale:
        relation['reasons'] = ['stale_annotation']
    return {**relation, 'source_kind': trusted['declaration']['source_kind'] if trusted else None,
            'annotation_status': 'pending_evidence' if trusted else ('stale' if stale else 'missing'),
            'rank': rank, 'parents': []}


def _defer(request_id, reason, candidate=None, **details):
    return {'request_id': request_id, 'reason': reason,
            **({'id': candidate['id'], 'source_key': candidate['source_key']} if candidate else {}), **details}


async def _collect(local, requests, catalog, max_reads, log):
    cap = min(128, max(32, 4 * max_reads))
    annotations = {a['document_id']: a for a in catalog['entries']}
    rows, revisions, conflicts, scores = {}, {}, set(), {}
    deferred, unknowns = [], ['Source declarations do not establish applicability or local performance.']
    availability = {'knowledge': 'available' if local is not None else 'unavailable'}
    groups = {}
    for request in sorted(requests, key=lambda r: r['request_id']):
        groups.setdefault(request['query'], []).append(request)
    for query, members in sorted(groups.items()):
        if local is None:
            continue
        try:
            result = await local.search(query, page_size=50, max_results=cap)
        except KnowledgeError as error:
            availability['knowledge'] = 'partial'
            unknowns.append(str(error))
            for request in members:
                deferred.append(_defer(request['request_id'], 'read_failed', operation='search'))
            continue
        if not result['results']:
            unknowns.append('No lexical candidates for query: ' + query)
        for request in members:
            if not result['complete']:
                deferred.append(_defer(request['request_id'], 'candidate_limit', origin='search',
                                       total=result['total'], returned=len(result['results'])))
        for rank, item in enumerate(result['results'], 1):
            note_id, revision = item['id'], item['revision']
            if revisions.setdefault(note_id, revision) != revision:
                conflicts.add(note_id)
            key = _key(note_id, revision)
            row = rows.setdefault(key, _candidate(note_id, revision, 'search', _summary(item)))
            scores[key] = scores.get(key, Fraction()) + Fraction(1, 60 + rank)
            for request in members:
                row['per_request'][request['request_id']] = _membership(request, annotations.get(note_id), revision, rank)
    # Retain conservative identity observations even when a subsequent page
    # fails. These pages never contribute candidates or ranks unless the whole
    # bounded search passed KnowledgeClient's coverage checks.
    observations = {}
    for entry in log:
        if entry.get('operation') != 'search' or entry.get('status') != 'available':
            continue
        query = entry['request']['query']
        for item in entry.get('response', {}).get('results', []):
            note_id, revision = item.get('id'), item.get('revision')
            if not note_id or not revision or not re.fullmatch(r'[0-9a-f]{64}', revision):
                continue
            if revisions.setdefault(note_id, revision) != revision:
                conflicts.add(note_id)
            for request in groups[query]:
                observations.setdefault((note_id, revision), set()).add(request['request_id'])
    for (note_id, revision), request_ids in sorted(observations.items()):
        if note_id in conflicts:
            availability['knowledge'] = 'partial'
            for rid in sorted(request_ids):
                deferred.append(_defer(rid, 'revision_conflict', _candidate(note_id, revision, 'search')))
    for key, row in list(rows.items()):
        if row['id'] in conflicts:
            del rows[key]
        else:
            score = scores[key]
            row['rrf'] = [score.numerator, score.denominator]
    if conflicts:
        unknowns.append('Conflicting search revisions quarantined; no corpus snapshot is available.')
    if local is None:
        unknowns.append('Knowledge search transport is unavailable.')

    linked = set()
    per_request_links = {r['request_id']: set() for r in requests}
    # Truncate globally by parent rank/ID, not by exhausting one request first.
    parents = [(row['per_request'][r['request_id']]['rank'], row['id'], r['request_id'], row, r)
               for r in requests for row in rows.values()
               if row['per_request'].get(r['request_id'], {}).get('lane') == 'target_candidate']
    for _, _, rid, parent, request in sorted(parents, key=lambda item: item[:3]):
        declaration = annotations[parent['id']]['declaration']
        request_links = per_request_links[rid]
        for index, ref in enumerate(declaration['condition_refs']):
            note_id, revision = ref['document_id'], ref['revision']
            key = _key(note_id, revision)
            tagged = annotations.get(note_id)
            invalid = (note_id == parent['id'] or note_id in conflicts or tagged is None
                       or tagged['revision'] != revision
                       or revisions.get(note_id, revision) != revision
                       or tagged['declaration']['source_kind'] != 'condition'
                       or classify_source(request, tagged)['declared_relation'] == 'conflict')
            if invalid:
                deferred.append(_defer(rid, 'condition_missing', parent,
                                       condition_id=note_id, detail='invalid_or_missing_direct_declaration'))
                continue
            if (key not in request_links and len(request_links) >= _LINKS_PER_REQUEST
                    or key not in linked and len(linked) >= _MAX_LINKS):
                deferred.append(_defer(rid, 'candidate_limit', parent, origin='condition_link', condition_id=note_id))
                continue
            linked.add(key)
            request_links.add(key)
            row = rows.setdefault(key, _candidate(note_id, revision, 'condition_link'))
            membership = row['per_request'].setdefault(rid, _membership(request, tagged, revision, None))
            membership.update(lane='condition', reasons=['host_reviewed_direct_condition'])
            membership['parents'].append({'source_key': parent['source_key'],
                                          'rank': parent['per_request'][rid]['rank'], 'ref_index': index})
    return {'requests': requests, 'catalog_digest': catalog_digest(catalog), 'policy_version': POLICY_VERSION,
            'candidates': [rows[key] for key in sorted(rows)], 'deferred': deferred,
            'request_log': log, 'availability': availability, 'unknowns': unknowns,
            'limits': {'max_queries': 8, 'max_reads': max_reads, 'candidate_limit_per_query': cap,
                       'max_source_chars': _MAX_CHARS, 'condition_refs_per_parent': 4,
                       'linked_candidates_per_request': _LINKS_PER_REQUEST, 'max_linked_candidates': _MAX_LINKS}}


async def collect_candidates(knowledge, requests, catalog, *, max_reads):
    """Validate all caller inputs before transport; collect summaries, never fetch."""
    _budget(max_reads)
    requests, catalog = validate_requests(requests), validate_catalog(catalog)
    log = []
    return await _collect(_logged_client(knowledge, log), requests, catalog, max_reads, log)


def plan_reads(candidates: dict, requests: list[dict], *, max_reads: int) -> dict:
    """Pure scheduler over collect_candidates output; a failed attempt is not refunded."""
    _budget(max_reads)
    requests = sorted(validate_requests(requests), key=lambda r: r['request_id'])
    rows = {row['source_key']: row for row in candidates['candidates']}
    selected, used = [], set()

    def rank(key, rid):
        row = rows[key]
        return (-Fraction(*row['rrf']), row['per_request'][rid]['rank'] or 10**9, key)

    targets, ordinary = {}, {}
    for request in requests:
        rid = request['request_id']
        ordinary[rid] = sorted((key for key, row in rows.items() if rid in row['per_request']), key=lambda k: rank(k, rid))
        targets[rid] = [key for key in ordinary[rid] if rows[key]['per_request'][rid]['lane'] == 'target_candidate']

    def condition_parents(key, rid):
        return [p for p in rows[key]['per_request'][rid]['parents'] if p['source_key'] in used]

    def conditions(rid):
        keys = [key for key in ordinary[rid] if rows[key]['per_request'][rid]['lane'] == 'condition'
                and condition_parents(key, rid)]
        return sorted(keys, key=lambda k: min((p['rank'], p['ref_index'], k) for p in condition_parents(k, rid)))

    def add(key):
        selected.append(key)
        used.add(key)

    # First target opportunity. A selected target may serve multiple requests.
    target_heads = [(rid, keys[0]) for rid, keys in targets.items() if keys]
    for rid, key in sorted(target_heads, key=lambda pair: (rank(pair[1], pair[0])[0], pair[0])):
        if len(selected) == max_reads:
            break
        if not used.intersection(targets[rid]):
            add(key)

    # One direct prerequisite opportunity per served targeted request.
    condition_heads = [(r['request_id'], keys[0]) for r in requests if (keys := conditions(r['request_id']))]
    condition_heads.sort(key=lambda pair: (
        min((p['rank'], p['ref_index'], pair[1]) for p in condition_parents(pair[1], pair[0])), pair[0]))
    for rid, key in condition_heads:
        if len(selected) == max_reads:
            break
        if not used.intersection(conditions(rid)):
            add(key)

    def pool(request):
        rid = request['request_id']
        if request['purpose'] == 'mechanism':
            return ordinary[rid]
        # Merge queue heads by relevance without re-sorting the condition queue:
        # parent rank / declared ref order remains authoritative within it.
        queues = [list(targets[rid]), conditions(rid)]
        merged = []
        while any(queues):
            queue = min((q for q in queues if q), key=lambda q: rank(q[0], rid))
            merged.append(queue.pop(0))
        return merged

    # Remaining fair rounds. Shared new sources satisfy that round's opportunity.
    while len(selected) < max_reads:
        heads = [(request, keys[0]) for request in requests if (keys := [k for k in pool(request) if k not in used])]
        if not heads:
            break
        heads.sort(key=lambda pair: (rank(pair[1], pair[0]['request_id'])[0], pair[0]['request_id']))
        round_used = set()
        for request, _ in heads:
            choices = pool(request)
            if round_used.intersection(choices):
                continue
            key = next((key for key in choices if key not in used), None)
            if key is not None:
                add(key)
                round_used.add(key)
                if len(selected) == max_reads:
                    break

    plan, deferred = [], []
    for attempt, key in enumerate(selected, 1):
        row, served = rows[key], []
        for request in requests:
            rid = request['request_id']
            member = row['per_request'].get(rid)
            if member is None:
                continue
            lane = member['lane']
            parents = condition_parents(key, rid) if lane == 'condition' else []
            if request['purpose'] == 'mechanism' or lane == 'target_candidate' or parents:
                served.append({'request_id': rid, 'lane': lane,
                               'parent_source_keys': sorted({p['source_key'] for p in parents})})
        plan.append({'source_key': key, 'id': row['id'], 'revision': row['revision'],
                     'attempt': attempt, 'served': served})
    for request in requests:
        rid = request['request_id']
        if request['purpose'] == 'targeted':
            if not targets[rid]:
                deferred.append(_defer(rid, 'target_missing'))
            elif not used.intersection(targets[rid]):
                deferred.append(_defer(rid, 'budget_limit', detail='no_first_target_opportunity'))
            for parent in used.intersection(targets[rid]):
                if not any(any(p['source_key'] == parent for p in rows[k]['per_request'][rid]['parents'])
                           for k in conditions(rid)):
                    deferred.append(_defer(rid, 'condition_missing', rows[parent]))
        eligible = set(pool(request))
        for key in ordinary[rid]:
            member = rows[key]['per_request'][rid]
            if key in eligible:
                if key not in used:
                    deferred.append(_defer(rid, 'budget_limit', rows[key]))
            elif request['purpose'] == 'targeted':
                reason = ('conflict_reference' if member['declared_relation'] == 'conflict'
                          else 'condition_missing' if member['lane'] == 'condition' else 'target_unknown')
                deferred.append(_defer(rid, reason, rows[key], detail=member['reasons']))
    return {'read_plan': plan, 'deferred': deferred}


async def _web_call(external, operation, args, log):
    entry = dict(channel='external', operation=operation, request=dict(args),
                 at=datetime.now(timezone.utc).isoformat(), status='unavailable')
    log.append(entry)
    try:
        reply = await external(operation, dict(args))
        if not isinstance(reply, dict) or reply.get('status') != 'available':
            raise KnowledgeError('External provider unavailable')
        if operation == 'search':
            if type(reply.get('results')) is not list:
                raise KnowledgeError('Missing external results')
            results = []
            for item in reply['results'][:args['limit']]:
                try:
                    url = _public_url(item['url'])
                    if type(item['title']) is not str or not item['title'].strip() or len(url) > 2048:
                        raise KnowledgeError('Invalid web metadata')
                    results.append(dict(url=url, title=item['title'][:300]))
                except (ValueError, TypeError, KeyError):
                    entry['partial'] = True
            summary = dict(results=results)
            if 'engines' in reply:
                summary['engines'] = reply['engines']
            if reply.get('partial'):
                entry['partial'] = True
            value = results
        else:
            url = _public_url(reply['url'])
            content, title = reply['content'], reply['title']
            revision = reply.get('revision')
            if (url != args['url'] or type(content) is not str or not content.strip() or len(content) > _MAX_CHARS
                    or type(title) is not str or not title.strip() or reply.get('truncated')
                    or revision is not None and (type(revision) is not str or not revision.strip())):
                raise KnowledgeError('Invalid web capture')
            coverage = _coverage(content, reply.get('coverage'))
            if not coverage['complete'] or coverage['scope'] not in ('document', 'returned_content', 'extracted_text', 'abstract'):
                raise KnowledgeError('Incomplete web capture')
            digest = sha256(content.encode()).hexdigest()
            summary = dict(url=url, content_sha256=digest, upstream_revision=revision,
                           locator=f'chars:0:{len(content)}', coverage=coverage)
            value = dict(summary, id=url, title=title[:300], content=content, category='external', channel='external',
                         revision=digest, read_at=datetime.now(timezone.utc).isoformat())
        entry.update(status='available', response=summary)
        return value
    except Exception as error:
        entry['reason'] = 'External ' + operation + ' failed: ' + type(error).__name__
        raise KnowledgeError(entry['reason']) from error


async def _web_plan(result, requests, external, budget, queries):
    # Preserve the local scheduler, including the first target and its direct prerequisites.
    result.setdefault('availability', {}).setdefault('external', 'unavailable')
    local = plan_reads(result, requests, max_reads=budget)
    targets = {r['request_id'] for r in requests if r['purpose'] == 'targeted'}
    reserved = sum(any(m['request_id'] in targets for m in item['served']) for item in local['read_plan'])
    limit = min(budget - reserved, max(1, budget // 4)) if local['read_plan'] else budget
    if local['read_plan']:
        limit = min(limit, budget - 1)
    groups = {}
    for r in requests:
        if r['purpose'] == 'mechanism' and (queries is None or r['request_id'] in queries):
            query = r['query'] if queries is None else queries[r['request_id']]
            groups.setdefault(query, []).append(r)
    if not groups or limit <= 0:
        return local
    hits, log = {}, result['request_log']
    for query, members in sorted(groups.items()):
        try:
            items = await _web_call(external, 'search', dict(query=query, limit=budget), log)
        except KnowledgeError as error:
            result['unknowns'].append(str(error))
            continue
        if not items:
            result['unknowns'].append('No eligible web results for query: ' + query)
        for rank, item in enumerate(items, 1):
            url = item['url']
            row = hits.setdefault(url, _candidate(url, 'pending', 'external_search', dict(title=item['title'])))
            for r in members:
                row['per_request'].setdefault(r['request_id'], _membership(r, None, None, rank))
    searches = [e for e in log if e['channel'] == 'external']
    ok = sum(e['status'] == 'available' for e in searches)
    result['availability']['external'] = ('unavailable' if not ok else 'partial' if ok != len(searches)
                                          or any(e.get('partial') for e in searches) else 'available')
    if not hits:
        return local
    for row in hits.values():
        score = sum(Fraction(1, 60 + m['rank']) for m in row['per_request'].values())
        row['rrf'] = [score.numerator, score.denominator]
    count = min(limit, len(hits))
    if len(local['read_plan']) + count > budget:
        local = plan_reads(result, requests, max_reads=budget-count)
    web = plan_reads({'candidates': list(hits.values())}, [r for r in requests if r['purpose'] == 'mechanism'],
                     max_reads=count)
    result['candidates'].extend(hits.values())
    local['deferred'].extend(web['deferred'])
    base_attempt = len(local['read_plan'])
    for offset, item in enumerate(web['read_plan'], 1):
        item['attempt'] = base_attempt + offset
        local['read_plan'].append(item)
    return local


async def search_scoped_sources(knowledge, requests: list[dict], *, catalog: dict, max_reads: int = _MAX_READS,
                                external=None, web_queries=None) -> dict:
    """Read a fixed source-attempt plan. Only full, version/quote-checked captures succeed."""
    _budget(max_reads)
    requests, catalog = validate_requests(requests), validate_catalog(catalog)
    log = []
    local = _logged_client(knowledge, log)
    result = await _collect(local, requests, catalog, max_reads, log)
    planned = (plan_reads(result, requests, max_reads=max_reads) if external is None else
               await _web_plan(result, requests, external, max_reads, web_queries))
    result['deferred'].extend(planned['deferred'])
    annotations = {a['document_id']: a for a in catalog['entries']}
    rows = {row['source_key']: row for row in result['candidates']}
    documents, status, successes = [], [], set()
    for item in planned['read_plan']:
        row = rows[item['source_key']]
        row['status'] = 'planned'
        reason = 'read_failed'
        record = {**item, 'outcome': 'unavailable'}
        try:
            if row['origin'] == 'external_search':
                capture = await _web_call(external, 'read', {'url': item['id']}, log)
                # The search hit has no upstream pin. Bind the actual text revision only after a complete read.
                for ref in (row, item, record):
                    ref.update(revision=capture['revision'], source_key=_key(capture['id'], capture['revision']))
            else:
                doc = await local.fetch_document(item['id'], expected_revision=item['revision'], max_chars=_MAX_CHARS)
                annotation = annotations.get(item['id'])
                if annotation is not None and annotation['revision'] == item['revision']:
                    reason = 'invalid_declaration_evidence'
                    validate_annotation_evidence(doc, annotation)
                capture = {**asdict(doc), 'url': None, 'channel': 'knowledge', 'upstream_revision': doc.revision,
                           'locator': f'chars:0:{len(doc.content)}',
                           'coverage': {'scope': 'document', 'expected_chars': len(doc.content),
                                        'read_chars': len(doc.content), 'complete': True},
                           'content_sha256': sha256(doc.content.encode('utf-8')).hexdigest(),
                           'read_at': datetime.now(timezone.utc).isoformat()}
            documents.append(capture)
            successes.add(item['source_key'])
            row['status'] = 'read'
            for member in row['per_request'].values():
                if member['annotation_status'] == 'pending_evidence':
                    member['annotation_status'] = 'evidence_checked'
            record['outcome'] = 'read'
        except KnowledgeError as error:
            if isinstance(error, RevisionConflict):
                reason = 'revision_conflict'
            row['status'] = 'unavailable'
            result['availability']['external' if row['origin'] == 'external_search' else 'knowledge'] = 'partial'
            result['unknowns'].append(str(error))
            record['reason'] = reason
            for served in item['served']:
                result['deferred'].append(_defer(served['request_id'], reason, row))
        status.append(record)
    # Resolve parent success after all attempts; planned opportunities are not success.
    for record in status:
        record['served'] = [dict(served) for served in record['served']]
        for served in record['served']:
            if served['lane'] == 'condition':
                parent_read = bool(successes.intersection(served['parent_source_keys']))
                served.update(parent_target_read=parent_read,
                              orphan_condition=record['outcome'] == 'read' and not parent_read,
                              condition_status='read' if record['outcome'] == 'read' else 'condition_unavailable')
    result.update(schema_version=2, contract=POLICY_VERSION, read_plan=planned['read_plan'],
                  documents=documents, reading_status=status, applicability='unknown',
                  knowledge_corpus_snapshot_consistent=False, combined_atomic_snapshot=False)
    return result
