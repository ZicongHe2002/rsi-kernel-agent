"""Trusted-host reading declarations, not hardware applicability evidence.

No text inference, fixture labels, file discovery, authentication, or I/O here.
Validation detaches JSON; a catalog's review label is not an authentication token.
"""
from datetime import datetime
from hashlib import sha256
import json
import re

from .contracts import ValidationError, canonical_json
from .knowledge import KnowledgeError, SourceDocument

POLICY_VERSION = 'scoped_reading.v1'
AXES = {'hardware': frozenset(('tpu', 'cuda_gpu')),
        'phase': frozenset(('decode', 'prefill')),
        'density': frozenset(('dense', 'sparse'))}
_REVISION = re.compile(r'[0-9a-f]{64}\Z')
_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z')
_RESERVED = re.compile(r'^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', re.I)
_ENTRY_FIELDS = {'document_id', 'revision', 'declaration', 'reviewed_by', 'reviewed_at', 'assertion_kind', 'evidence'}


def _require(condition, message):
    if not condition:
        raise KnowledgeError(message)


def _fields(value, names, message):
    _require(type(value) is dict and set(value) == set(names), message)


def _text(value):
    return type(value) is str and bool(value.strip())


def _copy(value, limit):
    try:
        encoded = canonical_json(value)
        _require(len(encoded.encode('utf-8')) <= limit, 'Scoped input exceeds JSON byte limit')
        return json.loads(encoded)
    except (ValidationError, UnicodeError) as error:
        raise KnowledgeError('Scoped input must be bounded finite JSON') from error


def validate_requests(requests: list[dict]) -> list[dict]:
    _require(type(requests) is list and 1 <= len(requests) <= 8, 'Expected 1..8 scoped requests')
    checked = _copy(requests, 64 * 1024)
    seen = set()
    for item in checked:
        _fields(item, ('request_id', 'query', 'purpose', 'target'), 'Unexpected scoped request fields')
        rid = item['request_id']
        _require(type(rid) is str and _ID.fullmatch(rid) and rid not in seen, 'Distinct safe request_id required')
        seen.add(rid)
        _require(type(item['query']) is str and len(item['query']) <= 1000, 'Search query exceeds 1000 characters')
        _require(item['purpose'] in ('targeted', 'mechanism'), 'Unknown scoped request purpose')
        if item['purpose'] == 'mechanism':
            _require(item['target'] is None, 'Mechanism exploration must not infer a target')
        else:
            target = item['target']
            _fields(target, AXES, 'Targeted requests require explicit hardware/phase/density')
            for axis, values in AXES.items():
                _require(target[axis] is None or type(target[axis]) is str and target[axis] in values,
                         'Unknown explicit target value: ' + axis)
            _require(any(value is not None for value in target.values()), 'At least one explicit target dimension required')
    return checked


def _source_identity(item):
    note_id, revision = item['document_id'], item['revision']
    _require(type(note_id) is str and bool(note_id) and len(note_id) <= 2048, 'Local Markdown ID required')
    parts = note_id.split('/')
    _require(len(parts) <= 13 and note_id.lower().endswith('.md') and all(
        part and part == part.strip() and not part.startswith('.') and not part.endswith('.')
        and len(part) <= 150 and not re.search(r'[<>:"\\|?*\x00-\x1f\x7f]', part)
        and not _RESERVED.match(part) for part in parts), 'Unsafe local Markdown ID')
    _require(type(revision) is str and _REVISION.fullmatch(revision), 'Captured SHA-256 revision required')


def _validate_annotation(item):
    _fields(item, _ENTRY_FIELDS, 'Unexpected annotation fields')
    _source_identity(item)
    _require(_text(item['reviewed_by']) and len(item['reviewed_by']) <= 200, 'Host review attribution required')
    _require(type(item['reviewed_at']) is str and 'T' in item['reviewed_at'], 'Timezone-aware review timestamp required')
    try:
        timestamp = datetime.fromisoformat(item['reviewed_at'])
    except ValueError as error:
        raise KnowledgeError('Invalid review timestamp') from error
    _require(timestamp.utcoffset() is not None, 'Review timestamp must include a timezone')
    _require(item['assertion_kind'] == 'source_declared', 'Reading declaration cannot claim verified applicability')
    declaration = item['declaration']
    _fields(declaration, ('source_kind', *AXES, 'condition_refs'), 'Unexpected declaration fields')
    _require(declaration['source_kind'] in ('implementation', 'mechanism', 'condition'), 'Unknown source_kind')
    required_evidence = {'source_kind'}
    for axis, allowed in AXES.items():
        scope = declaration[axis]
        _fields(scope, ('allow', 'exclude', 'closed'), 'Scope requires allow/exclude/closed')
        _require(type(scope['closed']) is bool, 'closed must be a boolean')
        for name in ('allow', 'exclude'):
            values = scope[name]
            _require(type(values) is list and all(type(value) is str and value in allowed for value in values),
                     'Unknown declaration value: ' + axis)
            _require(len(values) == len(set(values)), 'Duplicate declaration value')
            scope[name] = sorted(values)
        _require(not set(scope['allow']) & set(scope['exclude']), 'Conflicting allow/exclude declaration')
        if scope['allow'] or scope['exclude'] or scope['closed']:
            required_evidence.add(axis)
    refs = declaration['condition_refs']
    _require(type(refs) is list and len(refs) <= 4, 'At most four direct condition references per source')
    seen = set()
    for ref in refs:
        _fields(ref, ('document_id', 'revision'), 'Condition link requires ID and revision')
        _source_identity(ref)
        _require(ref['document_id'] not in seen, 'Duplicate condition reference')
        seen.add(ref['document_id'])
    if refs:
        required_evidence.add('condition_refs')
    evidence = item['evidence']
    _require(type(evidence) is list and 1 <= len(evidence) <= 16, 'Expected 1..16 source evidence slices')
    present = set()
    for ref in evidence:
        _fields(ref, ('field', 'start', 'end', 'quote'), 'Unexpected evidence fields')
        _require(type(ref['field']) is str and ref['field'] in {'source_kind', *AXES, 'condition_refs'},
                 'Unknown evidence field')
        _require(type(ref['start']) is int and type(ref['end']) is int
                 and 0 <= ref['start'] < ref['end'] <= 240000, 'Invalid evidence character range')
        _require(_text(ref['quote']) and len(ref['quote']) <= 2000
                 and ref['end'] - ref['start'] == len(ref['quote']), 'Quote length differs from evidence range')
        present.add(ref['field'])
    _require(required_evidence <= present, 'Every asserted field needs source evidence')
    item['evidence'] = sorted(evidence, key=lambda ref: (ref['field'], ref['start'], ref['end'], ref['quote']))


def validate_catalog(catalog: dict) -> dict:
    _fields(catalog, ('schema_version', 'entries'), 'Unexpected source catalog fields')
    _require(type(catalog['schema_version']) is int and catalog['schema_version'] == 1, 'Unknown catalog version')
    _require(type(catalog['entries']) is list and len(catalog['entries']) <= 2048, 'Catalog entry limit exceeded')
    checked = _copy(catalog, 2 * 1024 * 1024)
    by_id, portable = {}, {}
    for item in checked['entries']:
        _validate_annotation(item)
        note_id = item['document_id']
        _require(portable.setdefault(note_id.casefold(), note_id) == note_id, 'Case-conflicting source IDs')
        if note_id in by_id:
            _require(by_id[note_id] == item, 'Conflicting declarations or revisions for source ID')
        by_id[note_id] = item
    return {'schema_version': 1, 'entries': [by_id[key] for key in sorted(by_id)]}


def catalog_digest(catalog: dict) -> str:
    return sha256(canonical_json(catalog).encode('utf-8')).hexdigest()


def classify_source(request: dict, annotation: dict | None) -> dict:
    """Pure classification of validated inputs; condition links are resolved later."""
    if annotation is None:
        return {'declared_relation': 'unknown', 'lane': 'unknown', 'reasons': ['missing_annotation']}
    if request['purpose'] == 'mechanism':
        return {'declared_relation': 'unknown', 'lane': 'reference', 'reasons': ['mechanism_exploration']}
    declaration = annotation['declaration']
    conflicts, unknowns = [], []
    for axis in AXES:
        target = request['target'][axis]
        if target is None:
            continue
        scope = declaration[axis]
        if target in scope['exclude'] or scope['closed'] and target not in scope['allow']:
            conflicts.append(axis)
        elif target not in scope['allow']:
            unknowns.append(axis)
    if conflicts:
        return {'declared_relation': 'conflict', 'lane': 'reference',
                'reasons': ['declared_conflict:' + axis for axis in conflicts]}
    relation = 'unknown' if unknowns else 'match'
    kind = declaration['source_kind']
    lane = 'reference' if kind != 'implementation' else ('unknown' if unknowns else 'target_candidate')
    return {'declared_relation': relation, 'lane': lane,
            'reasons': ['unspecified_scope:' + axis for axis in unknowns] or ['source_declared_only']}


def validate_annotation_evidence(document: SourceDocument, annotation: dict) -> None:
    _require(type(document) is SourceDocument and document.id == annotation['document_id']
             and document.revision == annotation['revision'], 'Annotation source identity or revision differs')
    for ref in annotation['evidence']:
        _require(document.content[ref['start']:ref['end']] == ref['quote'], 'Source quote does not match its declared slice')
