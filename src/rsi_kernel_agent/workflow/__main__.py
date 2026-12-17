"""One entrypoint for fixed Tasks, conversation sessions and explicit execution."""
import argparse
import asyncio
import json
from pathlib import Path

from ..contracts import Decision, Task, Workload, EvaluationContext, Strategy, canonical_json, record_from_dict, record_to_dict
from ..knowledge_mcp import StdioKnowledge
from ..memory import MemoryReader
from ..profiler.inputs import AnalysisRequest, capture_inputs, load_manifest
from ..profiler.session import start_session, submit_response
from ..profiler.outputs import publish_result
from ..contracts import ArtifactRef
from ..store import ExperimentStore
from .controller import Controller, stable
from .execution import SyntheticBackend
from .intake import intake_publication


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_object(path):
    value = read_json(path)
    if type(value) is not dict:
        raise ValueError('Command specification must be a JSON object')
    return value


def session_limits(args):
    return {'max_turns': getattr(args, 'max_turns', None),
            'max_tool_calls': getattr(args, 'max_tool_calls', None),
            'max_response_chars': getattr(args, 'max_response_chars', 60000)}


def create_task(store, spec):
    if set(spec)!={'task','workload','context','strategies'}:
        raise ValueError('Task specification requires task/workload/context/strategies')
    records=[record_from_dict(kind,spec[key]) for kind,key in
             [('Task','task'),('Workload','workload'),('EvaluationContext','context')]]
    records += [record_from_dict('Strategy',value) for value in spec['strategies']]
    if records[2].provenance not in ('synthetic', 'real'):
        raise ValueError('A saved context is historical evidence, not an executable Task specification')
    if records[2].provenance == 'real':
        from .real_protocol import validate_context
        validate_context(store, records[2], records[1])
    if any(record.task_id!=records[0].id for record in records[1:]):
        raise ValueError('Task specification mixes Tasks')
    if records[2].workload_id!=records[1].id:
        raise ValueError('Context belongs to another Workload')
    for record in records:
        store.append(record,stable('wf-create',record.id))
    return {'task_id':records[0].id,'context_id':records[2].id,'provenance':records[2].provenance}


def colab_remote(config_path):
    if not config_path:
        raise ValueError('Real execution requires --colab-config for an existing pinned Runtime')
    config = read_json(config_path)
    names = {'python', 'session', 'runtime_id', 'nonce', 'remote_root', 'cache'}
    if type(config) is not dict or not names <= set(config) or set(config) - names - {'remote_python'} or any(type(config[k]) is not str or not config[k].strip() for k in names):
        raise ValueError('Colab configuration requires python/session/runtime_id/nonce/remote_root/cache')
    from .colab_bridge import ColabBridge
    from .colab_remote import ColabRemote
    bridge = ColabBridge(config['python'], config['session'], config['runtime_id'])
    return ColabRemote(bridge, config['remote_root'], config['nonce'], Path(__file__).with_name('colab_worker.py'),
                       Path(__file__).with_name('mla_runner.py'), config['cache'], remote_python=config.get('remote_python'))


def make_backend(store, args, task_id):
    contexts = [r for r in store.history(task_id) if type(r) is EvaluationContext]
    provenance = {c.provenance for c in contexts}
    if provenance == {'synthetic'}:
        return SyntheticBackend(store, args.workspaces or str(Path(args.db).parent / 'workspaces'))
    if provenance != {'real'}:
        raise ValueError('Execution needs one explicit real or synthetic provenance per Task; saved/mixed contexts are not executable')
    from .colab import ColabBackend
    remote = colab_remote(args.colab_config)
    if not any(c.environment['runtime_session_id'] == remote.runtime_id for c in contexts):
        raise ValueError('Colab configuration Runtime differs from immutable Task contexts')
    return ColabBackend(store, remote)


async def dispatch(args):
    if args.command=='demo':
        from .demo import run_demo
        return await run_demo(args.output)
    if args.command == 'colab-bootstrap':
        return colab_remote(args.colab_config).bootstrap()
    if args.command == 'knowledge-search':
        from ..discovery import search_sources
        external = None
        if args.web:
            from ..web_search import PublicWebSearch
            external = PublicWebSearch()
        async with StdioKnowledge(args.website) as knowledge:
            return await search_sources(
                knowledge, read_json(args.queries), mode=args.mode,
                external=external, max_reads=args.max_reads,
            )
    store=ExperimentStore(args.db,args.artifacts)
    if args.command == 'llo-export':
        from .llo_results import export_compile_attempt
        return export_compile_attempt(store, args.attempt, args.output_dir)
    if args.command in ('llo-import', 'llo-diff', 'diagnostic-capture'):
        from .diagnostics import import_compile_attempt, compare_compile_attempts, capture_baseline_diagnostic, read_compile_attempt
        from ..profiler.diagnostic_contracts import parse_diagnostic_json
        if args.command == 'llo-diff':
            marker = compare_compile_attempts(store, args.before, args.after, key=args.key)
        else:
            spec = parse_diagnostic_json(Path(args.spec).read_bytes())
            if args.command == 'llo-import':
                from .llo_results import import_result_llo, read_result_llo, export_compile_attempt
                result_id = getattr(args, 'result', None)
                marker = (import_result_llo(store, result_id, spec, Path(args.dump), key=args.key) if result_id
                          else import_compile_attempt(store, spec, Path(args.dump), key=args.key))
                if result_id or getattr(args, 'output_dir', None):
                    attempt_id = read_result_llo(store, marker.id)['compile_attempt_id'] if result_id else marker.id
                    payload = read_compile_attempt(store, attempt_id)
                    output = dict(marker=record_to_dict(marker), compile_attempt_id=attempt_id, analysis=payload['analysis'])
                    if getattr(args, 'output_dir', None):
                        output['files'] = export_compile_attempt(store, attempt_id, args.output_dir)
                    return output
            else:
                marker = capture_baseline_diagnostic(store, spec, key=args.key)
        return record_to_dict(marker)
    if args.command=='create': return create_task(store,read_json(args.spec))
    if args.command == 'preparation-begin':
        from .offline_preparation import begin_preparation
        async with StdioKnowledge(args.website) as knowledge:
            prep = await begin_preparation(store, knowledge, args.task, args.historical_context,
                args.preparation_key, read_object(args.assessments), parents=read_object(args.parents),
                knowledge_refs=read_object(args.knowledge_refs) if args.knowledge_refs else None)
        return record_to_dict(prep)
    if args.command == 'preparation-route':
        from .offline_preparation import preparation_manifest
        manifest = preparation_manifest(store, args.preparation, args.strategy)
        packet = start_session(store, manifest, args.session, model_label='current conversation model', **session_limits(args))
        return {'packet': str(packet), 'manifest': record_to_dict(manifest.artifact_ref)}
    if args.command == 'preparation-finish':
        from .offline_preparation import seal_preparation_route, _preparation, _route, read_route
        from .offline_checks import check_drafts
        directory = Path(args.session)
        session = read_object(directory / 'session.json')
        if session['result_digest'] is None:
            raise ValueError('Offline analysis session is incomplete')
        result = read_object(directory / 'result.json')
        from .intake import _digest
        if _digest(result) != session['result_digest']:
            raise ValueError('Offline session result digest differs')
        manifest = load_manifest(store, ArtifactRef(**session['manifest']))
        drafts = read_object(args.drafts)
        previous = _route(store, _preparation(store, args.preparation), args.strategy)
        if previous is not None:
            saved = read_route(store, previous.id)
            return record_to_dict(seal_preparation_route(store, args.preparation, args.strategy,
                                                         result, drafts, saved['checks']))
        checks = check_drafts(store, manifest, result, drafts, cpu_python=args.cpu_python,
                              output_dir=directory / 'checks') if result['plan_set']['plans'] else None
        marker = seal_preparation_route(store, args.preparation, args.strategy, result, drafts, checks)
        return record_to_dict(marker)
    if args.command == 'preparation-complete':
        from .offline_preparation import complete_preparation
        return record_to_dict(complete_preparation(store, args.preparation))
    if args.command == 'preparation-variants':
        from .offline_preparation import bind_prepared_variants
        from .offline_checks import check_drafts
        revisions = {}
        for publication_id, drafts in (read_object(args.revisions) if args.revisions else {}).items():
            marker = store.get(publication_id)
            manifest = load_manifest(store, ArtifactRef(**marker.details['manifest']))
            result = json.loads(store.artifacts.read(ArtifactRef(**marker.details['result'])))
            checks = check_drafts(store, manifest, result, drafts, cpu_python=args.cpu_python,
                                  output_dir=Path(args.checks_dir))
            revisions[publication_id] = {'drafts': drafts, 'checks': checks}
        return bind_prepared_variants(store, args.batch, revisions=revisions)
    if args.command == 'design-begin':
        from .design import begin_design_round
        async with StdioKnowledge(args.website) as knowledge:
            batch = await begin_design_round(store, knowledge, args.task, args.context, args.round_id,
                read_object(args.assessments), parents=read_object(args.parents) if args.parents else None,
                knowledge_refs=read_object(args.knowledge_refs) if args.knowledge_refs else None,
                preparation_id=args.preparation,
                **({'diagnostics': read_object(args.diagnostics)} if getattr(args, 'diagnostics', None) else {}))
        return record_to_dict(batch)
    if args.command == 'design-route':
        from .design import route_manifest
        manifest = route_manifest(store, args.batch, args.strategy)
        packet = start_session(store, manifest, args.session, model_label='current conversation model', **session_limits(args))
        return {'packet': str(packet), 'manifest': record_to_dict(manifest.artifact_ref)}
    if args.command == 'design-finish':
        from .design import finish_route_design
        return record_to_dict(finish_route_design(store, args.batch, args.strategy, args.publication))
    if args.command == 'design-complete':
        from .design import complete_design_round
        return record_to_dict(complete_design_round(store, args.batch))
    if args.command == 'exploration-status':
        from .exploration import exploration_status
        records = store.history(args.task)
        return {'task_id': args.task, 'strategies': {r.id: exploration_status(records, r.id)
                for r in records if type(r) is Strategy}}
    if args.command == 'exploration-admit':
        from .exploration import admit_strategy
        return admit_strategy(store, **read_object(args.spec))
    if args.command == 'exploration-feedback':
        from .exploration import record_round_feedback
        return record_round_feedback(store, args.task, args.round_id, args.strategy, **read_object(args.spec))
    if args.command == 'exploration-state':
        from .exploration import set_exploration_state
        return set_exploration_state(store, **read_object(args.spec))
    if args.command == 'exploration-research':
        from .exploration import reserve_research_attempt
        return reserve_research_attempt(store, **read_object(args.spec))
    if args.command=='round':
        request=AnalysisRequest.from_dict(read_json(args.request))
        async with StdioKnowledge(args.website) as knowledge:
            manifest=await capture_inputs(store,knowledge,request)
        packet=start_session(store,manifest,args.session,model_label='current conversation model', **session_limits(args))
        return {'packet':str(packet),'manifest':{'digest':manifest.artifact_ref.digest,'size':manifest.artifact_ref.size}}
    if args.command=='next-round':
        from .rounds import prepare_round
        async with StdioKnowledge(args.website) as knowledge:
            prepared=await prepare_round(store,knowledge,args.task,args.context,args.strategies.split(','),
                args.round_id,read_json(args.knowledge_refs),parent_policy='branch_best')
        packet=start_session(store,prepared['manifest'],args.session,model_label='current conversation model', **session_limits(args))
        return {'packet':str(packet),'snapshot':prepared['snapshot'],'cards':prepared['cards']}
    if args.command=='respond':
        session=read_json(Path(args.session)/'session.json')
        manifest=load_manifest(store,ArtifactRef(**session['manifest']))
        offline = manifest.to_dict()['request']['environment'].get('analysis_phase') == 'offline_preparation'
        if not offline and not args.key:
            raise ValueError('Formal publication requires --key')
        result=submit_response(store,args.session,args.response)
        if result is None:return {'status':'awaiting conversation response'}
        if offline:
            return {'status': 'draft_complete', 'result': str(Path(args.session) / 'result.json'),
                    'executable': False}
        marker=publish_result(store,manifest,result,args.key)
        return {'status':'published','publication_id':marker.id}
    if args.command=='intake':
        async with StdioKnowledge(args.website) as knowledge:
            result=await intake_publication(store,args.publication,args.round_id,read_json(args.variants),knowledge=knowledge,
                                            retry_key=getattr(args, 'retry_key', None))
        controller=Controller(store,result['task_id'],None)
        controller.accept_intake(result)
        return result
    if args.command=='cards':
        snapshot=store.create_snapshot(args.task,args.key or stable('wf-view',str(len(store.history(args.task)))))
        view=MemoryReader(store).open_snapshot(snapshot['id'])
        return {'snapshot':snapshot,'cards':view.status_cards(args.context)}
    backend = make_backend(store, args, args.task) if args.command in ('run', 'recover') else None
    controller=Controller(store,args.task,backend)
    if args.command in ('run','recover'): return controller.run_until_idle(args.max_steps)
    if args.command=='pause': return controller.pause(args.strategy,args.reason)
    if args.command=='resume': return controller.resume(args.strategy,args.reason)
    if args.command=='resume-job': return controller.resume_job(args.job,args.reason)
    if args.command=='cancel': return controller.cancel(args.reason)
    if args.command=='repair-packet': return controller.repair_packet(args.job)
    if args.command=='repair': return {'job_id':controller.submit_repair(args.job,read_json(args.response),args.key)}
    if args.command=='retry': return {'job_id':controller.retry(args.job,args.key)}
    if args.command=='extend-budget': return controller.extend_budget(read_json(args.grant),args.key)
    state=controller.status()
    if args.command=='queue':return [j for j in state['jobs'].values() if j['state'] in ('queued','active','evaluating','deferred','blocked')]
    if args.command=='results':return [j for j in state['jobs'].values() if j['result']]
    if args.command=='failures':return [j for j in state['jobs'].values() if j['state']=='failed' or j.get('repair_of')]
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',default='rsi.sqlite3')
    parser.add_argument('--artifacts',default='rsi-artifacts')
    parser.add_argument('--workspaces')
    parser.add_argument('--colab-config', help='Pinned existing Runtime bridge configuration; never allocates a Runtime')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('create');p.add_argument('--spec',required=True)
    p=sub.add_parser('demo');p.add_argument('--output',required=True)
    for command in ('llo-import', 'diagnostic-capture'):
        p = sub.add_parser(command)
        p.add_argument('--spec', required=True); p.add_argument('--key', required=True)
        if command == 'llo-import':
            p.add_argument('--dump', required=True)
            p.add_argument('--result', help='Existing workflow_result.v1 marker to associate; no execution')
            p.add_argument('--output-dir', help='New directory for archived JSON and offline HTML')
    p = sub.add_parser('llo-export')
    p.add_argument('--attempt', required=True); p.add_argument('--output-dir', required=True)
    p = sub.add_parser('llo-diff')
    for name in ('before', 'after', 'key'): p.add_argument('--' + name, required=True)
    sub.add_parser('colab-bootstrap')
    p=sub.add_parser('knowledge-search', allow_abbrev=False)
    p.add_argument('--web', action='store_true', help='Send the provided public queries to the web search engines')
    for name in ('website','queries'):p.add_argument('--'+name,required=True)
    p.add_argument('--mode',choices=('directed','exploratory'),default='exploratory')
    p.add_argument('--max-reads',type=int,default=8)
    p=sub.add_parser('preparation-begin')
    for name in ('task','historical-context','preparation-key','assessments','parents','website'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--knowledge-refs')
    p=sub.add_parser('preparation-route')
    for name in ('preparation','strategy','session'):p.add_argument('--'+name,required=True)
    for name in ('max-turns','max-tool-calls'):p.add_argument('--'+name,type=int)
    p.add_argument('--max-response-chars',type=int,default=60000)
    p=sub.add_parser('preparation-finish')
    for name in ('preparation','strategy','session','drafts'):p.add_argument('--'+name,required=True)
    p.add_argument('--cpu-python')
    p=sub.add_parser('preparation-complete');p.add_argument('--preparation',required=True)
    p=sub.add_parser('preparation-variants');p.add_argument('--batch',required=True)
    p.add_argument('--revisions');p.add_argument('--cpu-python')
    p.add_argument('--checks-dir',default='offline-checks')
    p=sub.add_parser('design-begin')
    for name in ('task','context','round-id','assessments','website'):p.add_argument('--'+name,required=True)
    for name in ('parents','knowledge-refs','preparation','diagnostics'):p.add_argument('--'+name)
    p=sub.add_parser('design-route')
    for name in ('batch','strategy','session'):p.add_argument('--'+name,required=True)
    for name in ('max-turns','max-tool-calls'):p.add_argument('--'+name,type=int)
    p.add_argument('--max-response-chars',type=int,default=60000)
    p=sub.add_parser('design-finish')
    for name in ('batch','strategy','publication'):p.add_argument('--'+name,required=True)
    p=sub.add_parser('design-complete');p.add_argument('--batch',required=True)
    p=sub.add_parser('exploration-status');p.add_argument('--task',required=True)
    for name in ('exploration-admit','exploration-state','exploration-research'):
        p=sub.add_parser(name);p.add_argument('--spec',required=True)
    p=sub.add_parser('exploration-feedback')
    for name in ('task','round-id','strategy','spec'):p.add_argument('--'+name,required=True)
    p=sub.add_parser('round')
    for name in ('request','website','session'):p.add_argument('--'+name,required=True)
    for name in ('max-turns','max-tool-calls'):p.add_argument('--'+name,type=int)
    p.add_argument('--max-response-chars',type=int,default=60000)
    p=sub.add_parser('next-round')
    for name in ('task','context','strategies','round-id','knowledge-refs','website','session'):p.add_argument('--'+name,required=True)
    for name in ('max-turns','max-tool-calls'):p.add_argument('--'+name,type=int)
    p.add_argument('--max-response-chars',type=int,default=60000)
    p=sub.add_parser('respond')
    for name in ('session','response'):p.add_argument('--'+name,required=True)
    p.add_argument('--key',help='Required for formal publication; offline responses remain drafts')
    p=sub.add_parser('intake')
    for name in ('publication','round-id','variants','website'):p.add_argument('--'+name,required=True)
    p.add_argument('--retry-key',help='Append a bounded v2 retry after waiting/rejected; saved keys replay idempotently')
    p=sub.add_parser('cards');p.add_argument('--task',required=True);p.add_argument('--context',required=True);p.add_argument('--key')
    p=sub.add_parser('extend-budget')
    for name in ('task','grant','key'):p.add_argument('--'+name,required=True)
    for name in ('status','queue','results','failures','run','recover','pause','resume','resume-job','cancel','repair-packet','repair','retry'):
        p=sub.add_parser(name);p.add_argument('--task',required=True)
        if name in ('run','recover'):p.add_argument('--max-steps',type=int,default=1000)
        if name in ('pause','resume'):p.add_argument('--strategy',required=True)
        if name in ('pause','resume','resume-job','cancel'):p.add_argument('--reason',required=True)
        if name in ('resume-job','repair-packet','repair','retry'):p.add_argument('--job',required=True)
        if name in ('repair','retry'):p.add_argument('--key',required=True)
        if name=='repair':p.add_argument('--response',required=True)
    args=parser.parse_args()
    try:
        result=asyncio.run(dispatch(args))
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as error:
        parser.exit(2,str(error)+'\n')
    print(canonical_json(result))


if __name__=='__main__':main()
