"""Bounded wrappers over existing analytical models, never measured FLOPs/traffic."""
from .diagnostic_contracts import (artifact, detached, fields, input_descriptors, require, scope_digest, strings,
                                   text, validate_binding_payload)
from .models import calculate
from ..contracts import canonical_json


_UNITS = dict(semantic_flops='FLOP', algorithm_flops='FLOP', padded_executed_estimate='FLOP',
              logical_bytes='byte', observed_hbm_bytes='byte')
_ROLES = dict(semantic=('compute_memory', 'work_flops', 'semantic_flops'),
              algorithm=('compute_memory', 'work_flops', 'algorithm_flops'),
              padding=('tile', 'padded_flops', 'padded_executed_estimate'))


def _metric(name, value, scope, refs, calculation=None, reason=None):
    return dict(value=value, unit=_UNITS[name], evidence_kind='model_predicted', scope_id=scope,
                availability='available' if value is not None else 'unavailable',
                reason=reason, basis_refs=refs, method=calculation['model'] if calculation else None,
                assumptions=calculation['assumptions'] if calculation else [],
                omitted_costs=calculation['omitted_costs'] if calculation else [])


def _case(value, case_id):
    if type(value) is dict and type(value.get('cases')) is list:
        selected = [row for row in value['cases'] if row.get('case_id', row.get('id')) == case_id]
        require(len(selected) == 1, 'Cost reference does not select one fixed case')
        return selected[0]
    require(type(value) is dict, 'Cost reference must contain a JSON object')
    require(value.get('case_id', case_id) == case_id, 'Cost reference case differs')
    return value


def _signature_bound(scope, resolved_refs):
    """Known array contradictions are errors; absent signatures remain unknown."""
    values = [_case(reference['value'], scope['case_id']) for reference in resolved_refs.values()]
    rows = input_descriptors(*values)
    known = {row['name']: row for row in rows}
    for row in scope['input_signature']:
        if row['name'] not in known: continue
        actual = {key: known[row['name']].get(key) for key in ('name', 'shape', 'dtype', 'layout')}
        require(canonical_json(actual) == canonical_json(row), 'Cost input signature differs from fixed evidence')
    return all(row['name'] in known for row in scope['input_signature'])


def _matmul_scope(scope, inputs):
    # These models cover two dense operands only, never an entire attention/public call.
    rows = scope['input_signature']
    widths = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'float64': 8,
              'int8': 1, 'int16': 2, 'int32': 4, 'int64': 8}
    return (scope['boundary'] in ('component', 'kernel_unit') and scope['component'] == 'matmul'
            and scope['included_ops'] == ['matmul'] and len(rows) == 2
            and rows[0]['shape'] == [inputs['m'], inputs['k']]
            and rows[1]['shape'] == [inputs['k'], inputs['n']]
            and all(widths.get(row['dtype']) == inputs['dtype_bytes'] for row in rows))


def build_cost_report(spec: dict, *, binding: dict, resolved_refs: dict[str, dict]) -> dict:
    binding = validate_binding_payload(binding)
    fields(spec, 'scopes terms', 'cost specification')
    spec = detached(spec)
    require(type(spec['scopes']) is dict and type(spec['terms']) is list, 'Invalid cost collections')
    signatures = {}
    for ref in resolved_refs.values(): artifact(ref['artifact_ref'])
    for key, value in spec['scopes'].items():
        require(scope_digest(value) == key and value['case_id'] == binding['case_id'], 'Cost scope identity differs')
        signatures[key] = _signature_bound(value, resolved_refs)
        for ref in value['length_basis_refs']:
            require(ref in resolved_refs, 'Unknown length evidence reference')
            lengths = _case(resolved_refs[ref]['value'], binding['case_id']).get('lengths')
            require(lengths is not None and canonical_json(lengths) == canonical_json(value['effective_lengths']),
                    'Lengths differ from cited evidence')
    terms, seen, issues = [], set(), []
    for raw in spec['terms']:
        fields(raw, 'id role model inputs input_bindings scope_id evidence_refs assumptions', 'cost term')
        text(raw['id'], 'cost term ID')
        require(raw['id'] not in seen, 'Duplicate cost term')
        seen.add(raw['id'])
        require(raw['role'] in _ROLES and raw['model'] == _ROLES[raw['role']][0], 'Unsupported cost role/model')
        require(raw['scope_id'] in spec['scopes'], 'Unknown cost scope')
        strings(raw['evidence_refs']); strings(raw['assumptions'])
        require(type(raw['inputs']) is dict and type(raw['input_bindings']) is dict
                and set(raw['inputs']) == set(raw['input_bindings']), 'Every model input needs a binding')
        for ref in raw['evidence_refs']:
            require(ref in resolved_refs, 'Unknown cost evidence reference')
            artifact(resolved_refs[ref]['artifact_ref'])
        assumed = False
        for name, source in raw['input_bindings'].items():
            require(type(source) is dict, 'Invalid input binding')
            if set(source) == {'assumption'}:
                require(source['assumption'] in raw['assumptions'], 'Input assumption was not declared')
                assumed = True
                continue
            fields(source, 'ref path', 'cost input binding')
            require(source['ref'] in raw['evidence_refs'], 'Input must cite declared evidence')
            path = source['path']
            require(type(path) is list and all(type(p) in (str, int) for p in path), 'Invalid cost evidence path')
            if name not in ('m', 'n', 'k'):
                require(bool(path) and path[-1] == name, 'Cost units/parameter must cite its named field or an assumption')
            value = resolved_refs[source['ref']]['value']
            try:
                for part in path:
                    if type(value) is list:
                        require(type(part) is int and 0 <= part < len(value), 'Invalid cost array index')
                    else:
                        require(type(value) is dict and type(part) is str, 'Invalid cost object path')
                    value = value[part]
            except (KeyError, IndexError, TypeError) as error:
                raise ValueError('Unavailable cost input path') from error
            require(canonical_json(value) == canonical_json(raw['inputs'][name]), 'Cost input differs from evidence')
        calculation = calculate(raw['model'], raw['inputs'], evidence_refs=raw['evidence_refs'], assumptions=raw['assumptions'])
        _, output, metric = _ROLES[raw['role']]
        sid = raw['scope_id']
        refs = list(raw['evidence_refs'])
        metrics = {metric: _metric(metric, calculation['outputs'][output], sid, refs, calculation),
                   'logical_bytes': _metric('logical_bytes', calculation['outputs'][
                       'tiled_total_bytes' if raw['model'] == 'tile' else 'total_bytes'], sid, refs, calculation)}
        terms.append({**raw, 'calculation': calculation, 'metrics': metrics})
        if assumed:
            issues.append({'code': 'assumed_cost_input', 'reference': raw['id'],
                           'reason': 'Assumed dimensions cannot establish complete workload cost'})
    assumed_ids = {issue['reference'] for issue in issues}
    totals = {}
    for sid, scope in spec['scopes'].items():
        rows = [term for term in terms if term['scope_id'] == sid]
        complete = (scope['coverage'] == 'complete' and len(rows) == 1 and rows[0]['id'] not in assumed_ids
                    and signatures[sid] and _matmul_scope(scope, rows[0]['inputs']))
        if scope['coverage'] == 'complete' and not complete:
            issues.append(dict(code='unverified_cost_coverage', reference=sid,
                               reason='Only a single evidence-bound dense matmul component has a modeled total'))
        totals[sid] = {}
        for name in _UNITS:
            selected = rows[0]['metrics'].get(name) if complete else None
            totals[sid][name] = selected or _metric(name, None, sid, [], reason=(
                'No verified same-scope measured HBM counter' if name == 'observed_hbm_bytes'
                else 'No single complete evidence-bound term for this metric and scope'))
    return detached(dict(schema_version=1, binding=binding, scopes=spec['scopes'], terms=terms,
                         totals=totals, issues=issues))
