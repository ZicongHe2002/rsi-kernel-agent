import math
import pytest
from tools.rsi_device.verify import compare_windows, summarize


def block():
    return [dict(layout="L", arm=arm, direction=d, samples_ps=[val*1000000]*20,
                 id=f"flex_packed:L:{arm}:{d}", family="flex_packed", events=20,
                 scope="main_kernel", program_id=pid, executable="exe-"+arm,
                 trace_sha256=d) for d in ("forward","reverse")
            for arm, val, pid in [("P",100,1),("Q",97,2),("A",100,3),("B",101,4),("C",97,2),("D",241,5)]]


def test_unit_aliasing_and_explicit_pairing():
    from rsi_kernel_agent.loop.screen import project_layout
    rows = block()
    x = project_layout(rows, "P", job=42, descriptor="sha", prediction=dict(bits="0010", hypotheses=list("RFNU")),
                       rule=dict(max_drift=.02, min_gain_exclusive=.02))
    assert x["p50_ms"]["P"] == .1
    assert x["passed"] == ["C", "Q"] and x["independent_programs_passed"] == 1
    assert x["misses"] == ["R", "F", "U"]
    assert x["interaction_log"] == pytest.approx(math.log(241/100)-math.log(97/101))
    assert len(x["effects"]) == 5
    for row in x["effects"]:
        assert row["status"] == "observed" and row["confirmation"] is False
        assert len(row["pairs"]) == 2
        assert all(p["control"].endswith(p["direction"]) and p["trial"].endswith(p["direction"]) for p in row["pairs"])


@pytest.mark.parametrize("defect", ["scope", "id", "direction", "program_id", "samples_ps", "family"])
def test_broken_window_never_enters_memory(defect):
    from rsi_kernel_agent.loop.screen import project_layout
    rows = block()
    rows[-1][defect] = {"scope":"public_call", "direction":"forward", "id":rows[0]["id"],
                        "program_id":77, "samples_ps":[1]*19, "family":"mla_decode"}[defect]
    with pytest.raises(ValueError):
        project_layout(rows, "P", job=42, descriptor="sha", prediction=dict(bits="0010",hypotheses=list("RFNU")),
                       rule=dict(max_drift=.02, min_gain_exclusive=.02))


def test_drift_is_not_a_negative_label():
    from rsi_kernel_agent.loop.screen import project_layout
    rows=block()
    rows[6]["samples_ps"] = [111000000]*20
    x=project_layout(rows,"P",job=42,descriptor="sha",prediction=dict(bits="1111", hypotheses=list("RFNU")),
                     rule=dict(max_drift=.02, min_gain_exclusive=.02))
    assert x["misses"] == [] and x["effects"] == [] and x["interaction_log"] is None


def test_projection_checks_original_statistics_and_reopens_counterexamples(tmp_path):
    from rsi_kernel_agent.loop.screen import project_screen, persist_screen
    from rsi_kernel_agent.loop.memory import retrieve_before
    rows = block()
    manifest = dict(windows=[{k:v for k,v in r.items() if k not in ("program_id","executable","trace_sha256","samples_ps")} for r in rows],
                    selected_layouts=["L"], predictions_frozen=True, predictions=[dict(layout="L",bits="0010",hypotheses=list("RFNU"),claim="Q_vs_P_screen")],
                    screen=dict(max_drift=.02, min_gain_exclusive=.02, allow_promotion=False))
    report = dict(job=42, decision="retain", confirmation=False, scope="screen_only", n_windows=12, device_samples=240,
                  windows=[dict(id=r["id"],scope=r["scope"],executable=r["executable"],trace_sha256=r["trace_sha256"],stats=summarize(r["samples_ps"])) for r in rows],
                  comparisons={"L":{a:compare_windows(rows,"P",a,manifest["screen"]) for a in "QABCD"}})
    out = project_screen(manifest, rows, report, descriptor="sha", archive="audit")
    assert len(out["effects"]) == 5
    assert out["prediction_errors"]["F"] == ["L"]
    assert persist_screen(out, tmp_path) == persist_screen(out, tmp_path)
    result = retrieve_before(out["effects"], cutoff=43, workload="flex_packed", scope="main_kernel")
    assert [r["previous_context"]["trial"] for r in result["counterexamples"]] == ["Q"]
    assert not retrieve_before(out["effects"], cutoff=42, workload="flex_packed", scope="main_kernel")["matches"]
    report["windows"][0]["stats"]["p50_ps"] += 1
    with pytest.raises(ValueError):
        project_screen(manifest, rows, report, descriptor="sha", archive="audit")


def test_mla_parent_and_pooled_times_include_both_directions():
    from rsi_kernel_agent.loop.screen import project_layout
    rows = [dict(family="mla_decode", layout="decode", scope="public_call", arm=a, direction=d, events=20,
                 id=f"mla_decode:decode:{a}:{d}", samples_ps=[t*1000000+i*1000]*20, program_id=a,
                 executable=a, trace_sha256=a+d) for i,d in enumerate(("forward","reverse"))
            for a,t in [("MLA-P",262),("MLA-0",785),("MLA-X",262)]]
    x=project_layout(rows,"MLA-P",job=42,descriptor="sha",prediction=dict(claim="probe_vs_parent"),
                     rule=dict(max_drift=.02, min_gain_exclusive=.02))
    assert x["p50_ms"]["MLA-P"] == pytest.approx(.2620005)
    assert x["misses"] == ["probe_vs_parent"] and len(x["effects"]) == 2


def paired_screen():
    rows = block()
    for direction in ("forward", "reverse"):
        for a,t in [("MLA-P",262),("MLA-0",785),("MLA-X",262)]:
            rows.append(dict(family="mla_decode", layout="decode", scope="public_call", arm=a,
                             direction=direction, events=20, id=f"mla_decode:decode:{a}:{direction}",
                             samples_ps=[t*1000000]*20, program_id=a, executable=a, trace_sha256=a+direction))
    plan = dict(windows=[{k:v for k,v in r.items() if k not in ("program_id","executable","trace_sha256","samples_ps")} for r in rows],
                selected_layouts=["L"], predictions_frozen=True,
                predictions=[dict(layout="L",bits="0010",hypotheses=list("RFNU"),claim="Q_vs_P_screen"),
                             dict(layout="decode",claim="probe_vs_parent")],
                screen=dict(max_drift=.02, min_gain_exclusive=.02, allow_promotion=False))
    report = dict(job=42, decision="retain", confirmation=False, scope="screen_only", n_windows=18, device_samples=360,
                  windows=[dict(id=r["id"],scope=r["scope"],executable=r["executable"],trace_sha256=r["trace_sha256"],stats=summarize(r["samples_ps"])) for r in rows],
                  comparisons={"L":{a:compare_windows(rows[:12],"P",a,plan["screen"]) for a in "QABCD"},
                               "decode":{a:compare_windows(rows[12:],"MLA-P",a,plan["screen"]) for a in ("MLA-X","MLA-0")}})
    return plan, rows, report


def test_paired_replay_includes_decode_and_preserves_observed_times(tmp_path):
    from rsi_kernel_agent.loop.screen import project_screen, persist_screen
    from rsi_kernel_agent.loop.memory import retrieve_before
    out = project_screen(*paired_screen(), descriptor="sha", archive="audit")
    assert len(out["effects"]) == 7 and len(out["layouts"]) == 2
    assert all(e["status"] == "observed" for e in out["effects"])
    assert out["prediction_errors"]["probe_vs_parent"] == ["decode"]
    results = retrieve_before(out["effects"], cutoff=43, workload="mla_decode", scope="public_call")
    assert len(results["matches"]) == 2 and len(results["counterexamples"]) == 1
    persist_screen(out, tmp_path)
    (tmp_path/"screen-projection.v1.json").write_text("{}")
    with pytest.raises(ValueError):
        persist_screen(out, tmp_path)


@pytest.mark.parametrize("case", ["count", "extra", "duplicate", "scope", "p90", "program", "trace", "prediction", "comparison", "order"])
def test_paired_replay_rejects_incomplete_evidence(case):
    from rsi_kernel_agent.loop.screen import project_screen
    plan, rows, report = paired_screen()
    if case == "count": report["device_samples"] -= 1
    if case == "extra": rows.append(rows[0])
    if case == "duplicate": report["windows"].append(report["windows"][0])
    if case == "scope": report["windows"][0]["scope"] = "host"
    if case == "p90": report["windows"][0]["stats"]["p90_ps"] += 1
    if case == "program": report["windows"][0]["executable"] = "other"
    if case == "trace": report["windows"][0]["trace_sha256"] = "other"
    if case == "prediction": plan["predictions_frozen"] = False
    if case == "comparison": report["comparisons"]["decode"]["MLA-X"]["passed"] = True
    if case == "order": rows.reverse()
    with pytest.raises(ValueError):
        project_screen(plan, rows, report, descriptor="sha", archive="audit")
