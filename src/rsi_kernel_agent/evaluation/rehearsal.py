"""Deterministic synthetic inputs for exercising the complete evaluation protocol."""
from .experiment import digest, variants_for, scope_for


def make_table(plan, *, delays=None):
    variants = variants_for(plan)
    delays = delays or dict.fromkeys(variants, 100)
    table = dict(protocol_digest=plan["protocol_digest"], evidence_kind="synthetic", searches=[], blocks=[],
                 splits=[dict(task=k, signature=digest(k), group=plan["profile"]) for k in plan["tasks"]],
                 generations=[], budget_violation=False)
    programs = {}
    for item in plan["searches"]:
        task, seed, arm = (item[k] for k in ("task", "seed", "variant"))
        key = digest([task,seed,arm])
        source = digest([key,"source"])
        programs[task,seed,arm]=key
        slots = [dict(slot=i, status="measured", events=20) for i in range(1,5)]
        table["searches"].append(dict(task=task,seed=seed,variant=arm,cache=key,slots=slots,control_events=[20]*4,
            **variants[arm], submission=dict(source=source,program=key,seal=digest([task,seed,arm,source,key]))))
    for row in plan["private"][::2]:
        task, seed, i = (row[k] for k in ("task","seed","input"))
        programs[task,seed,"P"] = digest([task,"P"])
        def window(arm,index):
            time = delays.get(arm,100)
            if isinstance(time,list):
                time=time[i]
            return dict(arm=arm,scope=scope_for(task),device="fixture",program=programs[task,seed,arm],
                        trace_id=digest([task,seed,i,index]),samples_ps=[time]*20)
        seq=row["windows"]
        table["blocks"].append(dict(task=task,seed=seed,input=i,input_digest=digest([task,i]),
            correct=dict.fromkeys(variants,True),parent_program=programs[task,seed,"P"],
            sweeps=[[window(a,j+offset) for j,a in enumerate(order)] for offset,order in ((0,seq),(len(seq),seq[::-1]))]))
    return table
