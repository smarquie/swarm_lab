import sys,json,numpy as np,collections
sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
import learning_diagnose as D
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import load_params, read_jsonl
params=load_params("real/runs/learning/v3-stage3-fit/params.json")
out=collections.defaultdict(list)
for run in ("real/runs/learning/dev","real/runs/learning/train"):
    st=json.loads((Path(run)/"meta.json").read_text()).get("set")
    probs=P.load_problems(Path("real/data/learning")/st/"problems.json")
    jobs={j["pid"]:j for j in json.loads((Path("real/data/learning")/st/"jobs.json").read_text())}
    for sw in read_jsonl(Path(run)/"swarms.jsonl"):
        if sw["arm"]=="evidence": continue
        sw=dict(sw); sw["adj"]=jobs[sw["pid"]]["adj"]; p=probs[sw["pid"]]
        for e in D.events(p,sw,params):
            if e["informed"] or e["prev"]==p.truth: continue
            n_truth=sum(1 for b in e["nb_prev"] if b==p.truth)
            if n_truth==0: continue
            rec=e["record"]
            standing=[y for y in range(p.K) if not any(p.clues[c].kind=="elim" and y in p.clues[c].elim for c in rec)]
            own_out=e["prev"] not in standing
            share=n_truth/len(e["nb_prev"])
            # how many consecutive rounds has some neighbour stated the truth?
            A=[[m["a"] for m in row] for row in sw["msgs"]]
            nb=[j for j in range(len(sw["types"])) if sw["adj"][e["i"]][j]]
            run_=0
            for s_ in range(e["t"]-1,-1,-1):
                if any(A[s_][j]==p.truth for j in nb): run_+=1
                else: break
            key=(f"own answer {'ruled out' if own_out else 'standing  '}", f"truth stated by {'all' if share==1 else 'some'} neighbours", f"for {min(run_,3)}{'+' if run_>=3 else ''} round(s)")
            out[key].append((e["a"]==p.truth, e["m_pa"][p.truth]))
print("uninformed agent, not on the truth, at least one neighbour states the truth: adopts the truth next round")
for k in sorted(out):
    v=out[k]
    if len(v)<8: continue
    print(f"  {' | '.join(k):<70} n={len(v):<4} real {np.mean([x[0] for x in v]):.2f}  model {np.mean([x[1] for x in v]):.2f}")
