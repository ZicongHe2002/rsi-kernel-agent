"""Bounded structural search over the normalized-attention expression."""

import ast
import re
from dataclasses import replace
from hashlib import sha256
from itertools import combinations

from ..discovery import validate_method_review
from ..knowledge import method_to_dict
from ..profiler.attention import RULES, derive, validate_ops
from ..profiler.models import calculate
from .tpu_history import check

# Alternative names are a reason to request comparison, never proof of novelty.
PATTERNS = {
    "base2": r"binary[ _-]*softmax|base[ _-]*two[ _-]*online",
    "normalize": r"reciprocal[ _-]*placement|pre[ _-]*normalized[ _-]*contraction",
    "panel": r"panel[ _-]*local[ _-]*masked[ _-]*normalization",
    "tree": r"(?:balanced|binary|pairwise|tree)[ _-]*(?:key[ _-]*)?(?:state|softmax|reduction|merge)|split[ _-]*kv",
    "fold": r"augment(?:ed)?[ _-]*(?:value|v\b)|append[ _-]*(?:one|constant)|normalizer[ _-]*fusion",
    "stripe": r"feature[ _-]*(?:stripe|stream|strip)|value[ _-]*replay|channel[ _-]*stream",
    "peel": r"ragged[ _-]*diagonal|prefix[ _-]*(?:suffix|state)[ _-]*merge|diagonal[ _-]*peel",
    "rope": r"(?:native[ _-]*layout|strided)[ _-]*(?:pe|rope|positional)|split[ _-]*rope",
}


def source_features(source, cfg):
    """Read executable syntax, without loading or running candidate code."""
    tree = ast.parse(source)
    lines = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func).split(".")[-1]
            if name in ("dot_general", "dot", "exp", "_mla_exp2", "sum", "where", "maximum", "concatenate"):
                lines.setdefault(name, []).append(node.lineno)
    check(
        {"dot", "dot_general"} & lines.keys() and {"exp", "_mla_exp2"} & lines.keys() and "sum" in lines,
        "Cannot establish attention reduction in pinned source",
    )
    features = {"sites": {k: sorted(v) for k, v in sorted(lines.items())}}
    if cfg["kernel"] == "mla_fwd":
        # Only the audited A09 triangular branch supports this upper-bound panel model.
        widths = [
            n.value.value
            for f in tree.body
            if isinstance(f, ast.FunctionDef) and f.name == "_mla_attention_a09_kernel"
            for branch in ast.walk(f)
            if isinstance(branch, ast.If) and ast.unparse(branch.test) == "triangular_a09"
            for n in branch.body
            if isinstance(n, ast.Assign)
            and ast.unparse(n.targets[0]) == "tile"
            and isinstance(n.value, ast.Constant)
        ]
        check(
            len(widths) == 1
            and cfg["params"].get("assume_a09_safe")
            and cfg["tiling"]["block_kv"] == cfg["shape"]["seq_len"] == 1024,
            "Unknown causal lowering",
        )
        features["panel_width"] = widths[0]
    return features


def _match(ops, signature, methods, sources, kernel):
    tokens = set(re.findall(r"[a-z]{3,}", " ".join(RULES[op][2] for op in ops)))
    scores = {}
    possible = []
    exact = []
    for mid, m in sorted(methods.items()):
        text = m["description"].casefold()
        shared = tokens & set(re.findall(r"[a-z]{3,}", text))
        hits = [op for op in ops if re.search(PATTERNS[op], text)]
        scope = kernel in m.get("applicable_workloads", []) or any(
            kernel in s["document_id"] for s in m.get("source_refs", [])
        )
        scores[mid] = {"shared": sorted(shared), "hits": hits, "in_scope": scope}
        if m.get("mechanism") == signature:
            exact.append(mid)
        elif len(hits) == len(ops):
            possible.append(mid)
    seen = [ref for ref, text in sources if all(re.search(PATTERNS[op], text, re.IGNORECASE) for op in ops)]
    nearest = next(iter(exact or possible), None) or max(
        scores,
        key=lambda k: (scores[k]["in_scope"], len(scores[k]["hits"]), len(scores[k]["shared"])),
        default=None,
    )
    match = "existing" if exact else "possible_overlap" if possible or seen else "unmatched"
    return {"match": match, "closest": nearest, "comparisons": scores, "source_matches": seen}


# Compositions have a dedicated source template AND a full-input shadow implementation.
COMPOSITIONS = {"gqa_fwd": ("base2", "peel"), "mla_decode": ("base2", "normalize"),
                "mla_fwd": ("normalize", "panel")}


def web_matches(ops, content):
    """Yield eligible locators, including matches cited before our ranking changed."""
    topics = [
        ({'fold'}, r'(?:multiples? of 128|128 lanes|8[, ]+128|128[, ]+128|128x128|128 x 128|128-element|128 elements)',
         'Align the extra value channels to 128 and account for padded contraction work.'),
        ({'peel'}, r'group(?:ed)?[- ]query attention',
         'Check query-to-KV head grouping and the work assigned to each causal tile.'),
        ({'normalize'}, r'latent attention',
         'Check latent-state reconstruction and the precision of normalization.'),
        ({'base2'}, r'key[- ]value cache|KV cache|memory bandwidth',
         'Check cache traversal and memory traffic before attributing a speedup.'),
        ({'panel'}, r'work partitioning|IO[- ]awareness|causal attention',
         'Check panel partitioning and synchronization at the causal boundary.'),
        ({'stripe', 'peel', 'panel', 'rope', 'fold'}, r'matrix multiplication|matmul|tile size',
         'Check matrix tile alignment and the number of contractions after lowering.'),
        ({'base2', 'normalize', 'tree'}, r'accumulat(?:or|ion)|reduction|float32|bfloat16',
         'Check accumulation precision and the point at which rounding occurs.'),
        ({'stripe', 'peel', 'panel', 'tree'}, r'double buffering|pipelining|pipeline',
         'Check whether splitting a tile adds pipeline or transfer work.'),
    ]
    for applicable, pattern, risk in topics:
        if applicable.intersection(ops):
            match = re.search(pattern, content, re.I)
            if match:
                yield list(match.span()), risk


def web_evidence(ops, documents):
    """Use the first matching concept per document, never a plan, review or timing."""
    evidence = []
    for key, doc in sorted(documents.items()):
        match = next(web_matches(ops, doc['content']), None)
        if match:
            span, risk = match
            evidence.append(dict(ref=key, url=doc['url'], span=span, risk=risk))
    return evidence


def explore(arm, decision, methods, sources, *, compositions=False):
    """Enumerate legal single and two-axis rewrites. Priority is ordinal, not predicted speedup."""
    cfg = arm["config"]
    hlo = arm["hlo"]
    kernel = cfg["kernel"]
    inputs = {"config": cfg, "ops": [], "copy_inputs": hlo["copies"], "cache_width": arm.get("cache_width")}
    if kernel == "mla_fwd":
        inputs["panel_width"] = arm["features"]["panel_width"]

    def model(ops):
        return calculate("attention", dict(inputs, ops=ops), evidence_refs=[arm["run"], arm["source"]])

    base = model([])
    before = base["outputs"]
    legal = ["fold", "stripe"]
    if before["steps"] > 2:
        legal.append("tree")
    if before["visible_pairs"] < before["panel_pairs"]:
        legal.append("peel")
    if kernel == "mla_fwd" and {2, 3} <= set(hlo["copies"]):
        legal.append("rope")
    if decision.get("llo_analyzed"):
        legal += ["normalize", "panel" if kernel=="mla_fwd" else "base2"]
    pressure = any(
        a is not None and b is not None and b > a and r["runs"][0] == arm["run"]
        for r in decision["reversals"]
        for a, b in [r["scoped_bytes"]]
    )
    options = []
    for size in (1, 2):
        for combo in combinations(sorted(legal), size):
            ops = list(combo)
            try:
                validate_ops(ops)
            except ValueError:
                continue
            modelled = model(ops)
            after = modelled["outputs"]
            delta = {k: after[k] - v for k, v in before.items() if after[k] != v}
            reasons = []
            if delta.get("entry_copies", 0) < 0:
                reasons.append((5, "entry_copies"))
            if pressure and delta.get("kv_tile_bytes", 0) < 0:
                reasons.append((5, "scoped_memory_reversal"))
            if delta.get("panel_pairs", 0) < 0:
                reasons.append((4, "masked_panel_work"))
            if delta.get("merge_depth", 0) < 0:
                reasons.append((3, "serial_state_dependency"))
            if delta.get("row_sum_terms", 0) < 0:
                reasons.append((2, "separate_normalizer"))
            if decision.get("llo_analyzed"):
                units = arm["llo"]
                scheduled = sum(x.get("scheduled_bundles",0) for x in units.values())
                check(scheduled>0, "Missing scheduled listing")
                if delta.get("exponent_terms",0)<0:
                    reasons.append((7,"dense_exponentiation_outside_causal_panels"))
                if delta.get("binary_exp_terms",0)>0:
                    reasons.append((6,"native_exponential_on_scheduled_path"))
                if "normalize" in ops:
                    reasons.append((5,"final_normalization_dependency"))
            if not reasons:
                reasons.append((1, "working_set_tradeoff"))
            signature = "attention.v1/" + "+".join(ops)
            prior = _match(ops, signature, methods, sources, kernel)
            options.append(
                dict(
                    ops=ops,
                    id="rewrite-" + "-".join(ops),
                    signature=signature,
                    mechanism=" + ".join(RULES[op][1] for op in ops),
                    modification=" then ".join(RULES[op][2] for op in ops),
                    priority=max(r[0] for r in reasons),
                    reasons=[r[1] for r in reasons],
                    risks=[RULES[op][4] for op in ops],
                    derivation=derive(ops),
                    original=base,
                    transformed=modelled,
                    delta=delta,
                    **prior,
                )
            )
    if decision.get("llo_analyzed"):
        reference = "mla_decode_contiguous_attention" if kernel=="mla_decode" else next(iter(arm["llo"]))
        for option in options:
            option["measured_jobs"] = decision.get("measured_rewrites",{}).get(option["id"],[])
            option["template_available"] = len(option["ops"])==1 and option["ops"][0] in (
                {"panel", "normalize", "rope"} if kernel=="mla_fwd" else {"base2", "normalize", "stripe" if kernel=="mla_decode" else "peel"})
            if compositions and option['ops'] == ['fold'] and decision.get('measured_rewrites', {}).get(
                'rewrite-' + '-'.join(COMPOSITIONS[kernel])
            ):
                option['template_available'] = True
                option['modification'] += ('. B replicates the constant over 128 aligned channels. '
                                           'C sums BF16-rounded weights in FP32 separately.')
                option['risks'].append('The extra 128 columns can cost more than the saved reduction.')
            if compositions and tuple(option['ops']) == COMPOSITIONS.get(kernel):
                option['template_available'] = True
            option["compiler_basis"] = {"attempt":arm["compile_attempt_id"],"unit":reference,"metrics":arm["llo"][reference]}
    ranked = sorted(
        options,
        key=lambda p: (
            p["match"] == "existing",
            p["match"] == "possible_overlap",
            -p["priority"],
            len(p["ops"]),
            p["id"],
        ),
    )


    if not decision.get("llo_analyzed"):
        return ranked
    # Keep all single-axis controls and the highest ranked combinations within Analyzer's call budget.
    singles = [p for p in ranked if len(p["ops"]) == 1]
    combos = [p for p in ranked if len(p["ops"]) > 1]
    if compositions:
        combos.sort(key=lambda p: not p['template_available'])
    keep = singles + combos[:10-len(singles)]
    return [p for p in ranked if p in keep]


def review_option(option, origin, inventory, row):
    """Validate an offline proposal. Do not publish an inferred method into the live index."""
    sid = row["strategy"]
    sig = option["signature"]
    known = option["match"] == "existing"
    method = replace(
        origin,
        method_id="proposal-" + sha256(sig.encode()).hexdigest(),
        method_name=option["mechanism"],
        description=option["modification"],
        mechanism=sig,
        validation_status="unverified",
        applicable_workloads=(row["kernel"],),
        known_risks=tuple(option["risks"]),
        local_experiment_refs=({"run_id": row["binding"]["run_id"]},),
    )
    code = [k for k, v in inventory["references"].items() if v["kind"] == "Source" and v["read"]]
    plans = [k for k, v in inventory["references"].items() if v["kind"] == "Plan" and v["read"]]
    nearest = option["closest"]
    tried = known and sid in inventory["method_strategies"].get(nearest, [])
    difference = f"{sig} vs {nearest}: {option['match']}. {option['modification']}. Text matching alone cannot establish novelty."
    req = {
        "inventory_digest": inventory["digest"],
        "closest_method_id": nearest,
        "mechanism_difference": difference,
        "structural_change": "same" if known else RULES[option["ops"][0]][0],
        "code_refs": code,
        "plan_refs": plans,
        "global_relation": "same" if known else "unknown",
        "task_relation": "tried" if tried else "unknown",
        "route_action": "reuse" if tried else "unknown",
        "strategy_id": sid,
        "reviewed_strategy_ids": [sid],
        "reviewed_method_ids": sorted(option["comparisons"]),
        "lineage": None,
        "coverage_rationale": [
            {
                "strategy_id": sid,
                "mechanism_difference": difference,
                "refs": [k for k in code + plans if inventory["references"][k]["strategy_id"] == sid],
            }
        ],
    }
    review = validate_method_review(method, req, inventory)
    return {
        "method": method_to_dict(method),
        "review": review,
        "request": req,
        "application_status": "proposed",
        "executable": False,
    }
