"""Reconcile complete selection/pilot tables. No authority to activate a version."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import exp, log
from random import Random
from statistics import mean

from .pilot import BudgetLedger, check_leakage, continual_check, paired_score
from .scoring import paired_block


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def variants_for(plan):
    if plan["profile"] == "selection":
        return {"parent":dict(policy="R0",memory="M1"),"trial":dict(policy="trial",memory="M1")}
    require(plan["profile"] == "pilot-3arm", "unknown suite")
    return {"A":dict(policy="R0",memory="M0"), "B":dict(policy="R0",memory="M1"), "C":dict(policy="R1",memory="M1")}


def scope_for(task):
    return "main_kernel" if task.split("/")[-1].startswith("flex_packed:") else "public_call"


def _contrast(times, baseline, candidate):
    by_task = defaultdict(list)
    for (task, seed), values in times.items():
        ratio = paired_score(values[baseline], values[candidate])["speedup"]
        by_task[task].append(log(ratio))
    families = defaultdict(list)
    for task, ratios in by_task.items():
        families[task.split(":")[0]].append(mean(ratios))
    logs = {family: mean(scores) for family,scores in families.items()}
    # Seeds are paired within each task. Resample families, never individual events.
    rng = Random(17)
    values = list(logs.values())
    samples = sorted(exp(mean(rng.choices(values,k=len(values)))) for _ in range(1000))
    return dict(speedup=exp(mean(values)), family_cluster_ci95=[samples[24],samples[974]],
                tasks={k:exp(mean(v)) for k,v in by_task.items()},
                leave_family_out={name:exp(mean(val for k,val in logs.items() if name != k)) for name in logs})


def _search_inventory(plan, table, variants, ledger):
    caches, submissions, counts = set(), {}, Counter()
    require(len(plan["searches"]) == len(table["searches"]), "search inventory")
    for item, row in zip(plan["searches"],table["searches"],strict=True):
        identity = tuple(item[k] for k in ("task","seed","variant"))
        require(identity not in submissions and identity == tuple(row[k] for k in ("task","seed","variant")), "search binding")
        require(all(row[k]==v for k,v in variants[row["variant"]].items()), "policy/memory mismatch")
        require(row["cache"] and row["cache"] not in caches, "cache reuse")
        caches.add(row["cache"])
        require(len(row["slots"])==4 and len(row["control_events"])==4, "round inventory")
        events=0
        for i,slot in enumerate(row["slots"],1):
            status, n = slot["status"], slot["events"]
            require(slot["slot"]==i and status in ("measured","duplicate","timeout","compile_failed","numeric_failed")
                    and type(n) is int and (n==20 if status=="measured" else n==0), "slot identity or count")
            counts[status]+=1
            events+=n
        require(all(type(x) is int and x in (0,20) for x in row["control_events"]), "control events")
        for i in (0,2):
            if any(slot["events"] for slot in row["slots"][i:i+2]):
                require(row["control_events"][i:i+2]==[20,20], "missing search control")
        ledger.reserve("proposals",4,reservation_id=digest(identity))
        events+=sum(row["control_events"])
        if events:
            require(ledger.reserve("search_events",events,reservation_id=digest(identity))["status"]=="reserved", "search budget")
        sub=row["submission"]
        if sub is not None:
            require(sub["program"] and sub["source"] and sub["seal"]==digest([*identity,sub["source"],sub["program"]]), "changed submission")
        submissions[identity]=sub
    return submissions, counts


def score_experiment(plan,table):
    variants=variants_for(plan)
    keys=("schema_version","profile","tasks","searches","private","counts","events_per_window","config_digest")
    require(plan["protocol_digest"]==digest({k:plan[k] for k in keys})==table["protocol_digest"], "protocol binding")
    require(plan["events_per_window"]==20 and table["budget_violation"] is False, "budget")
    require([r["task"] for r in table["splits"]] == plan["tasks"] and
            all(r["group"] == plan["profile"] for r in table["splits"]) and
            len(set(r["signature"] for r in table["splits"]))==len(plan["tasks"]) and
            check_leakage(table["splits"])["status"]=="passed", "leakage")
    limits={k:plan["counts"][k] for k in ("search_events","private_events","proposals")}
    ledger=BudgetLedger(limits)
    submissions, counts=_search_inventory(plan,table,variants,ledger)
    times=defaultdict(lambda:defaultdict(list))
    failures=0
    missing=sum(s is None for s in submissions.values())
    pairs=[("parent","trial")] if plan["profile"]=="selection" else [("B","C"),("A","B"),("A","C")]
    base,trial=pairs[0]
    worst50=worst90=-1.0
    traces,inputs,parents=set(),{},{}
    require(len(table["blocks"])*2==len(plan["private"]), "private block inventory")
    for i,block in enumerate(table["blocks"]):
        forward,reverse=plan["private"][2*i:2*i+2]
        task,seed,index=identity=tuple(block[k] for k in ("task","seed","input"))
        require(all(identity==tuple(row[k] for k in ("task","seed","input")) for row in (forward,reverse))
                and forward["windows"]==reverse["windows"][::-1], "input pairing")
        fingerprint=block["input_digest"]
        require(fingerprint and inputs.setdefault((task,index),fingerprint)==fingerprint
                and len(set(inputs.values()))==len(inputs), "private input identity")
        parent=block["parent_program"]
        require(parent and parents.setdefault(task,parent)==parent and set(block["correct"])==set(variants), "parent binding")
        programs={"P":parent}
        fallback=set()
        for arm in variants:
            submission=submissions[task,seed,arm]
            ok=block["correct"][arm]
            require(type(ok) is bool,"correctness evidence")
            if submission is None or not ok:
                fallback.add(arm)
                failures+=int(not ok)
            programs[arm]=parent if submission is None else submission["program"]
        rows=block["sweeps"]
        for sweep in rows:
            for row in sweep:
                require(row["trace_id"] and row["trace_id"] not in traces,"reused trace")
                traces.add(row["trace_id"])
        result=paired_block(rows,forward["windows"][1::2],programs=programs,scope=scope_for(task),drift_limit=.02)
        require(result["status"]=="measured",result.get("reason","invalid block"))
        charge=ledger.reserve("private_events",len(result["windows"])*20,reservation_id=digest(identity))
        require(charge["status"]=="reserved", "private budget")
        effective=result["equivalent_ps"]
        for arm in variants:
            if arm in fallback:
                effective[arm]=result["common_p_ps"]
            times[task,seed][arm].append(effective[arm])
        worst50=max(worst50,effective[trial]/effective[base]-1)
        # p90 risk is checked separately on each direction, with adjacent P normalization.
        n=len(forward["windows"])
        for start in (0,n):
            win=result["windows"][start:start+n]
            q={win[j]["arm"]:win[j]["p90_ps"]/mean([win[j-1]["p90_ps"],win[j+1]["p90_ps"]]) for j in range(1,n,2)}
            worst90=max(worst90,q[trial]/q[base]-1)
    require(ledger.used["proposals"]==limits["proposals"] and ledger.used["private_events"]==limits["private_events"],"budget inventory")
    contrasts={new+"_vs_"+old:_contrast(times,old,new) for old,new in pairs}
    speedup=contrasts[trial+"_vs_"+base]["speedup"]
    retention=continual_check(table["generations"])
    passed=not (failures or missing) and retention["status"]=="passed" and speedup>=1.02 and worst50<=.03 and worst90<=.05
    return dict(status="scored", decision="retain", primary_speedup=speedup, contrasts=contrasts,
                worst_p50_regression=worst50,worst_p90_regression=worst90, gates_passed=passed,
                usage=dict(**ledger.used,total_events=ledger.used["search_events"]+ledger.used["private_events"]),
                numeric_failures=failures,failed_submissions=missing,slot_status=dict(counts),retention=retention["status"])
