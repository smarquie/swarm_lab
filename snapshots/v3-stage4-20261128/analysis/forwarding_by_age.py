import sys,json,numpy as np,collections
sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
import learning_diagnose as D
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import load_params, read_jsonl
params=load_params("real/runs/learning/v3-pre-stage3-fit/params.json")
out=collections.defaultdict(list)
for run in ("real/runs/learning/dev","real/runs/learning/train"):
    st=json.loads((Path(run)/"meta.json").read_text()).get("set")
    probs=P.load_problems(Path("real/data/learning")/st/"problems.json")
    jobs={j["pid"]:j for j in json.loads((Path("real/data/learning")/st/"jobs.json").read_text())}
    for sw in read_jsonl(Path(run)/"swarms.jsonl"):
        if sw["arm"]=="answers": continue
        sw=dict(sw); sw["adj"]=jobs[sw["pid"]]["adj"]; p=probs[sw["pid"]]
        for e in D.events(p,sw,params):
            v=sw["views"][e["t"]][e["i"]]
            miss={c for m in e["nb_lacks"].values() for c in m if p.clues[c].kind=="elim"}
            for c in miss:
                src=v["record"][c]
                if src[0]=="own": age="own"
                else: age=min(e["t"]-(src[1]+1),3)
                key=(e["type"], age if age=="own" else min(age,1), len(e["cites"])>=3)
                out[key].append((c in e["cites"], e["m_pc"].get(c,0)))
print("clue a neighbour lacks: forwarded?   age = rounds since the agent received it (0 = just arrived)")
for k in sorted(out,key=str):
    v=out[k]; print(f"  {k[0]:<9} age {k[1]!s:<4} list full {k[2]!s:<5}  n={len(v):<5} real {np.mean([x[0] for x in v]):.2f}  model(v3, same view) {np.mean([x[1] for x in v]):.2f}")
