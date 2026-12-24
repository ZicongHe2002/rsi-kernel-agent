"""Check the local evidence for one complete TPU round and index it for review."""

import json
import sys
from hashlib import file_digest, sha256
from math import isclose
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / ".artifacts/tpu-campaign-20261214"
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def device_p50(profile):
    """Recompute one invocation from the 3 x 20 device durations (ps to us)."""
    windows = profile["windows"]
    assert profile["qualified"] and len(windows) == 3
    assert all(w["qualified"] and w["raw_qualified"] and len(w["samples_ps"]) == 20 for w in windows)
    samples = [x for w in windows for x in w["samples_ps"]]
    assert min(samples) > 0
    value = median(samples) / 1_000_000
    assert isclose(value, profile["pooled_us"]["p50"], rel_tol=1e-12)
    return value


def audit_web(r):
    """Verify recorded locators against the sealed text without re-ranking the sources."""
    from rsi_kernel_agent.profiler.research import digest as identity
    from rsi_kernel_agent.workflow.tpu_discovery import web_matches

    search = r['search']
    documents = [d for d in search['documents'] if d['channel'] == 'external']
    docs = {d['url']: d for d in documents}
    events = [e for e in search['request_log'] if e['channel'] == 'external' and e['status'] == 'available']
    returned = {h['url'] for e in events if e['operation'] == 'search' for h in e['response']['results']}
    reads = {e['request']['url']: e['response'] for e in events if e['operation'] == 'read'}
    if len(docs) != len(documents) or not docs or not docs.keys() <= returned or docs.keys() != reads.keys():
        raise ValueError('Missing, duplicate or untracked web source')
    for url, doc in docs.items():
        content = doc['content']
        revision = sha256(content.encode()).hexdigest()
        coverage = doc['coverage']
        record = {k: doc[k] for k in ('url', 'content_sha256', 'upstream_revision', 'locator', 'coverage')}
        if (not content.strip() or doc['id'] != url or not revision == doc['content_sha256'] == doc['revision']
                or not coverage['complete'] or not coverage['read_chars'] == coverage['expected_chars'] == len(content)
                or doc['locator'] != f'chars:0:{len(content)}' or reads[url] != record):
            raise ValueError('Incomplete or altered web capture')

    proposal = r['analyzer']['proposal']
    plans = {plan['id']: plan for plan in proposal['plans']}
    cited = {url: set() for url in docs}
    linked_options, paper_options = set(), set()
    for option in r['options']:
        pid = option['id']
        plan = plans[pid]
        refs = set(plan['refs']) & set(proposal['research'][pid]['source_refs'])
        for item in option.get('web_evidence', []):
            url, span, risk = item['url'], item['span'], item['risk']
            doc = docs.get(url)
            if doc is None or item['ref'] not in refs or risk not in plan['risks'] or risk not in option['risks']:
                raise ValueError('Unbound web source or risk')
            key = identity(dict(id=url, revision=doc['revision']))
            if item['ref'] != 'research-source:' + plan['strategy_id'] + ':' + key:
                raise ValueError('Web source identity differs')
            if (type(span) is not list or len(span) != 2 or not all(type(x) is int for x in span)
                    or (span, risk) not in web_matches(option['ops'], doc['content'])):
                raise ValueError('Web source locator does not support the recorded risk')
            cited[url].add(pid)
            linked_options.add(pid)
            if doc['coverage']['scope'] == 'abstract':
                paper_options.add(pid)
    return dict(returned_urls=len(returned), read_urls=len(docs), cited_urls=sum(map(bool, cited.values())),
                linked_options=len(linked_options), paper_options=len(paper_options),
                sources=[dict(url=url, scope=docs[url]['coverage']['scope'], cited_by=sorted(cited[url]))
                         for url in sorted(docs)])


def verify_archives(r, option):
    docs = {d['url']: d for d in r['search']['documents'] if d['channel'] == 'external'}
    for evidence in option.get('web_evidence', []):
        ref = r.get('web_archives', {}).get(evidence['ref'])
        doc = docs.get(evidence['url'])
        if not ref or not doc or ref['url'] != doc['url'] or ref['content_sha256'] != doc['content_sha256']:
            raise ValueError('No matching local capture')
        directory = ROOT / 'knowledge-site/content/RSI/Sources'
        path = ROOT / 'knowledge-site/content' / ref['id']
        if (path.resolve().parent != directory.resolve() or not path.is_file()
                or digest(path) != ref['revision'] or not path.read_text(encoding='utf8').endswith('\n\n' + doc['content'])):
            raise ValueError('Changed local capture')


def verify_web_selection(r, *, fold=False):
    """Check that the reviewed preflight composition is cited and CPU-bound."""
    selected = r.get('selected')
    option = next((o for o in r['options'] if o['id'] == selected), None)
    if option is None or r.get('cpu', {}).get('ops') != option['ops']:
        raise ValueError('Selected mechanism is not CPU-bound')
    if fold:
        if selected != 'rewrite-fold' or option['ops'] != ['fold']:
            raise ValueError('Unexpected single-axis rewrite')
        verify_archives(r, option)
    elif len(option['ops']) != 2:
        raise ValueError('Expected a composition')
    stats = audit_web(r)
    if not any(selected in source['cited_by'] for source in stats['sources']):
        raise ValueError('Selected option has no web evidence')
    return stats


def verify_next_choice(r):
    """The current round has its own CPU gate. Here we inspect only follow-up eligibility."""
    supported = [o for o in r["options"] if o["template_available"]]
    assert supported
    untried = [o for o in supported if not o["measured_jobs"]]
    if r["selected"] is None:
        assert not untried and r["cpu"]["status"] == "no_reviewed_option"
        return "no_untried_supported_rewrite"
    assert r["selected"] in {o["id"] for o in untried if o["match"] == "unmatched"}
    assert r["cpu"]["status"] == "passed" and r["cpu"]["failed_elements"] == 0
    return "full_shape_passed"


def verify_preflight(d, receipt, fixtures):
    state = d / "state"
    gate = load(d / "upload-preflight.json")
    delta = load(d / "delta-preflight.json")
    plan = load(state / "plan.json")
    assert receipt["round_id"] == gate["round_id"] == d.name
    assert gate["status"] == "passed" and delta["rehearsed"]
    assert gate["resources"] == {"accelerators": "tpu-v6e-1", "use_spot": False}
    assert (
        receipt["plan_sha256"] == gate["plan_sha256"] == delta["plan_sha256"] == digest(state / "plan.json")
    )
    assert (
        receipt["zip_sha256"]
        == gate["zip_sha256"]
        == delta["target_sha256"]
        == digest(state / (plan["name"] + ".zip"))
    )
    assert delta["sha256"] == digest(state / (plan["name"] + "-delta.zip"))
    assert gate["admission_sha256"] == digest(d / "admission.json")
    assert gate["payload_manifest_sha256"] == digest(d / "payload-manifest.json")
    admission = load(d / "admission.json")
    layout = load(d / "layout/summary.json")
    modules = load(d / "layout/main.json")
    assert gate["round_sha256"] == layout["round_sha256"] == digest(d / "round.json")
    assert not layout["failures"] and layout["verified"] == layout["modules"] == len(modules) == 24
    candidates = {c["id"]: c for c in load(d / "round.json")["candidates"]}
    assert admission["verified"] == len(admission["rows"]) == len(candidates) == 18
    assert {c["id"] for c in admission["rows"]} == candidates.keys() == {m["id"] for m in modules}
    locks = load(d / "yaml-locks.json")
    for row in admission["rows"]:
        kernel = row["kernel"]
        config = candidates[row["id"]]["config"]
        assert all(
            config[key] == locks[kernel]["config"][key]
            for key in ("kernel", "shape", "devices", "dtype", "seed", "tolerance")
        )
        assert row["passed"] and row["fixture_sha256"] == fixtures[kernel + "/fixture.json"]
        assert kernel != "mla_decode" or row["cache_bit_exact"]
        assert row["cpu_sha256"] == digest(d / "preflight" / row["id"] / "report.json")
    for m in modules:
        assert m["verified"] and m["hlo_sha256"] == digest(d / "preflight" / m["id"] / "public.hlo")
    return {"full_zip_bytes": gate["zip_size_bytes"], "delta_bytes": delta["size_bytes"]}


def verify_research(r):
    a = r["decision"]
    parent = next(c for c in a["calls"] if c["run"] == a["parent_run"])
    analysis = r["analyzer"]
    observation = next(o for o in analysis["proposal"]["observations"] if o["id"] == "static-listing")
    assert observation["predicate"]["value"] == parent["llo"]
    assert r["coverage"]["index_complete"] and not r["coverage"]["missing"]
    assert r["coverage"]["source_count"] == r["coverage"]["source_read_count"]
    options = r["options"]
    assert len(options) == len({o["id"] for o in options}) == 10
    assert {p["id"]: p["status"] for p in analysis["plan_set"]["plans"]} == {
        o["id"]: "research_design_reviewed" for o in options
    }
    assert analysis["calculations"]["original"]["outputs"] == options[0]["original"]["outputs"]
    for o in options:
        basis = o["compiler_basis"]
        assert (
            basis["attempt"] == parent["compile_attempt_id"]
            and basis["metrics"] == parent["llo"][basis["unit"]]
        )
        assert o["measured_jobs"] == a["measured_rewrites"].get(o["id"], [])
        assert analysis["calculations"]["cost-" + o["id"]]["outputs"] == o["transformed"]["outputs"]
        assert o["review"]["derivation"]["status"] == "reviewed_under_assumptions"
        assert o["review"]["numerics"]["status"] == "passed"
        assert o["review"]["finite_precision"]["status"] == "checked_in_declared_domain"
    return verify_next_choice(r)


def inspect_round(n):
    if not __debug__ or n not in (6, 7, 8, 9, 10):
        raise ValueError("Run with validation enabled for rounds 6–10")
    d = C / f"round-{n:02}"
    state = d / "state"
    receipt = load(state / "submission.json")
    job = receipt["job_id"]
    manifest = load(state / "publication_manifest.json")
    comparison = load(d / "evidence/comparison.json")
    reg = load(d / "yaml-locks.json")
    fixed = load(C / "round-05/yaml-locks.json")
    fixtures = load(d / "fixture-hashes.json")
    assert fixtures == load(C / "round-05/fixture-hashes.json") and len(fixtures) == 29
    transfer = verify_preflight(d, receipt, fixtures)
    status = load(d / "job-status.json")
    assert status["status"] == "SUCCEEDED" and status["job_id"] == comparison["job_id"] == job
    assert status["job_name"] == receipt["job_name"] and manifest["publication_complete"]
    assert manifest["input_zip_sha256"] == receipt["zip_sha256"] and manifest["measurement_exit_code"] == 0
    assert digest(state / "audit.zip") == manifest["audit_bundle"]["sha256"]
    with ZipFile(state / "audit.zip") as z:
        compiler_files = {f for f in z.namelist() if "/dump_jf/" in f}
        assert len(compiler_files) == 176 and len(z.namelist()) == len(set(z.namelist()))
        raw = z.read("download-manifest.json")
        assert sha256(raw).hexdigest() == manifest["download_manifest_sha256"]
        inventory = json.loads(raw)
    assert digest(d / "evidence/report.json") == comparison["source_report"]
    report = load(d / "evidence/report.json")
    assert report["job_id"] == job and report["round_sha256"] == digest(d / "round.json")
    assert all(
        report["coverage"][k] == 33
        for k in ("planned", "attempted", "graph_pass", "numerics_pass", "qualified_calls")
    )
    assert report["coverage"]["raw_windows"] == 99 and len(report["rows"]) == 33
    assert report["audit_sha256"] == manifest["audit_bundle"]["sha256"]
    assert report["download_manifest_sha256"] == manifest["download_manifest_sha256"]
    assert [r["candidate_id"] for r in report["rows"]] == load(d / "experiment.json")["order"]
    assert all(
        r["eligible"] and r["graph"]["passed"] and r["numerics"]["passed"] and not r["issues"]
        for r in report["rows"]
    )
    assert len({w["raw_xplane"]["sha256"] for r in report["rows"] for w in r["profile"]["windows"]}) == 99
    runs = {r["run_id"]: r for r in report["rows"]}
    times = {run: device_p50(row["profile"]) for run, row in runs.items()}
    assert sum(len(w["samples_ps"]) for r in report["rows"] for w in r["profile"]["windows"]) == 1980
    caches = load(d / "evidence/decode-abi.json")
    assert len(caches) == 11 and all(
        c["cache_matches"] and c["cache"]["size_bytes"] == 167772160 for c in caches
    )
    assert {c["run_id"] for c in caches} == {run for run, r in runs.items() if r["kernel"] == "mla_decode"}
    assert all(len(c["hlo"]) == 2 and all(h["matches"] for h in c["hlo"].values()) for c in caches)
    llo = load(d / "diagnostics/summary.json")
    assert len(llo) == 33 and sum(map(len, llo.values())) == 44
    memory = load(d / f"history/memory-{job}-receipt.json")
    assert memory["verified_restoration"] and memory["feedback_snapshots"] == 3
    assert digest(d / f"history/memory-{job}.zip") == memory["sha256"]
    allrows = load(d / f"history/memory-{n}.json")["rows"]
    assert len(allrows) == memory["records"]["Run"] == 158 + 33 * (n - 5)
    meta = {r["original_run"]: r for r in allrows if r["job"] == str(job)}
    assert len(meta) == 33 and set(meta) == set(llo) == set(runs)
    res = C / ("web-research" if n >= 9 else "research") / str(job)
    res = res / load(res / "latest.json")["version"]
    research = load(res / "summary.json")
    assert research["verified_restoration"] and research["memory_sha256"] == memory["sha256"]
    assert digest(res / "research-store.zip") == research["sealed_sha256"]
    groups = {}
    for k, info in load(d / "controller-variants.json").items():
        assert (
            fixed[k]["config"] == reg[k]["config"]
            and digest(ROOT / "PallasKernels" / reg[k]["path"]) == fixed[k]["workspace_sha256"]
        )
        assert info["review"]["coverage"]["complete"] and info["review"]["route_action"] == "retry"
        assert info["parent_job"] == load(C / f"round-{n - 1:02}/state/submission.json")["job_id"]
        assert digest(C / info["study_file"]) == info["study_hash"]
        parent = load(C / info["study_file"])
        if n >= 9:
            web_before = verify_web_selection(parent, fold=n == 10)
        assert (
            parent["decision"]["job_id"] == info["parent_job"] and parent["selected"] == info["selection"]
        )
        assert parent["cpu"]["status"] == "passed" and info["study"] == parent["note"]
        assert (
            parent["cpu"]["failed_elements"] == 0
            and parent["cpu"]["fixture_sha256"] == fixtures[k + "/fixture.json"]
        )
        assert not info["promoted"] and info["round"] == n
        g = comparison["groups"][k]
        treatments = [r for r in report["rows"] if r["kernel"] == k and not r["baseline"]]
        assert [v["arm"] for v in info["rows"]] == list("ABCBA")
        p50 = {letter: [] for letter in "ABC"}
        for variant, measured in zip(info["rows"], treatments, strict=True):
            run = measured["run_id"]
            arm = variant["arm"]
            assert (
                meta[run]["binding"]["source_ref"]["digest"]
                == variant["source_sha256"]
                == info["source_refs"][arm]
            )
            p50[arm].append(times[run])
        for arm, values in p50.items():
            assert all(isclose(x, y, rel_tol=1e-12) for x, y in zip(values, g["p50_us"][arm], strict=True))
            assert isclose(mean(values), g["means_us"][arm], rel_tol=1e-12)
        assert isclose(
            100 * (1 - mean(p50["B"]) / mean(p50["A"])), g["b_vs_a_reduction_pct"], abs_tol=1e-10
        )
        assert [v["id"] for v in info["rows"]] == [
            r["candidate_id"] for r in report["rows"] if r["kernel"] == k and not r["baseline"]
        ]
        assert g["snapshot"] and g["feedback"] and not g["winner_confirmed"]
        r = load(res / k / "research.json")
        assert digest(res / k / "research.json") == research["kernels"][k]["sha256"]
        a = r["decision"]
        assert (
            a["job_id"] == job
            and a["llo_analyzed"]
            and len(a["calls"]) == 11
            and a["runtime_link"] == "unverified"
        )
        assert (
            a["report_sha256"] == comparison["source_report"]
            and a["audit_sha256"] == report["audit_sha256"]
        )
        assert {c["run"] for c in a["calls"]} == {run for run, rr in runs.items() if rr["kernel"] == k}
        for call in a["calls"]:
            run = call["run"]
            assert meta[run]["compile_attempt_id"] == call["compile_attempt_id"]
            assert call["source"] == meta[run]["binding"]["source_ref"]["digest"]
            assert isclose(call["us"], times[run], rel_tol=1e-12)
            assert call["xplane"] == [w["raw_xplane"]["sha256"] for w in runs[run]["profile"]["windows"]]
            attempt = load(d / "diagnostics" / run / "attempt.json")
            assert attempt["binding"] == meta[run]["binding"] and attempt["analysis"]["status"] == "parsed"
            assert (
                not attempt["runtime_link"]["mismatches"]
                and attempt["runtime_link"]["status"] == a["runtime_link"]
            )
            assert len(attempt["dump_inventory"]["files"]) == 4 * len(llo[run])
            for item in attempt["dump_inventory"]["files"]:
                name = "runs/" + run + "/dump_jf/" + item["path"]
                compiler_files.remove(name)
                assert inventory[name]["sha256"] == item["artifact_ref"]["digest"]
            assert {name.rsplit(".", 1)[0]: u for name, u in llo[run].items()} == call["llo"]
        assert (
            info["selection"] in a["measured_rewrites"]
            and str(job) in a["measured_rewrites"][info["selection"]]
        )
        assert (
            r["extracted"]
            and r["search"]["documents"]
            and r["search"]["availability"]["knowledge"] == "available"
        )
        assert "static-listing" in {o["id"] for o in r["analyzer"]["proposal"]["observations"]}
        assert r["analyzer"]["review_enabled"] and not r["analyzer"]["winner_selected"]
        assert all(
            o["derivation"]["valid"]
            and o["admission"]["review"]["coverage"]["complete"]
            and o["review"]["cost"]["status"] == "modeled"
            and o["checks"]["failures"] == o["checks"]["rounded_failures"] == 0
            and len(o["checks"]["cases"]) == o["checks"]["negative_controls"] == 80
            for o in r["options"]
        )
        follow_up = verify_research(r)
        if n >= 9:
            web_after = audit_web(r)
            measured = next(o for o in r['options'] if o['id'] == info['selection'])
            assert measured['template_available'] and str(job) in measured['measured_jobs']
        primary = (
            "mla_decode_contiguous_attention"
            if k == "mla_decode"
            else ("gqa_fwd" if k == "gqa_fwd" else "mla_fwd_single_call")
        )
        abc = [next(c for c in a["calls"] if c["candidate"] == g["identities"][letter]) for letter in "ABC"]
        groups[k] = dict(
            controller=info["id"],
            study_before=info["study_file"],
            study_after=str((res / k / "research.json").relative_to(C).as_posix()),
            selection=info["selection"],
            pre_tpu_cpu=parent["cpu"]["status"],
            next_check=follow_up,
            calculations=len(r["analyzer"]["calculations"]),
            runtime_link=a["runtime_link"],
            method_review=info["review"]["route_action"],
            global_relation=info["review"]["global_relation"],
            docs=len(r["search"]["documents"]),
            extracted=r["extracted"],
            index=r["coverage"]["method_count"],
            options=len(r["options"]),
            cases=sum(len(o["checks"]["cases"]) for o in r["options"]),
            scheduled_bundles=[c["llo"][primary]["scheduled_bundles"] for c in abc],
            spills=[c["llo"][primary].get("listed_vmem_spills") for c in abc],
            allocation_bytes=[c["hlo"]["scoped_bytes"] for c in abc],
            copies=[c["hlo"]["copies"] for c in abc],
            control=a["parent_run"],
            decision=a["action"],
            next_selection=r["selected"],
            **({"web_before": web_before, "web_after": web_after} if n >= 9 else {}),
            **g,
        )
    assert set(groups) == {"gqa_fwd", "mla_fwd", "mla_decode"}
    assert not compiler_files
    result = {
        "round": n,
        "job": job,
        "groups": groups,
        "transfer": transfer,
        "fixtures": 29,
        "cpu": 18,
        "mosaic": 24,
        "tpu": 33,
        "windows": 99,
        "samples": 1980,
        "caches": 11,
        "compiler_passes": 176,
        "llo_units": 44,
        "archive_sha256": manifest["audit_bundle"]["sha256"],
        "store": memory["records"],
        "snapshots": 3,
        "restored": True,
        "winner_confirmed": False,
    }
    (d / "integration.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        "Verified",
        n,
        job,
        [
            (k, v["selection"], v["means_us"], v["scheduled_bundles"], v["next_selection"])
            for k, v in groups.items()
        ],
    )
    return result


if __name__ == "__main__":
    for n in sys.argv[1:]:
        inspect_round(int(n))
