import sys,json,numpy as np,collections
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from swarm_lab.learning import model as mA, runner as R
import learning as L
from argparse import Namespace
c=L.cfg_of(Namespace(config=None,data_dir='real/data/learning',run_dir='real/runs/learning'))
Rr='real/runs/learning'
PS={'S3':R.load_params(f'{Rr}/v3-stage3-fit/params.json'),'S3+conf':R.load_params(f'{Rr}/20261128-091540-fit/params.json')}
rng=np.random.default_rng(3); out=collections.defaultdict(list)
for run,st in ((f'{Rr}/20261127-125818-stage2',2),(f'{Rr}/20261127-143823-stage2b','2b'),(f'{Rr}/20261127-181037-stage2c','2c'),(f'{Rr}/20261128-075938-stage3','3')):
    rows,probs=L.load_trial_rows(run,c,st)
    for r in rows:
        v=r['view']; t=v['t']
        if t<1 or v['arm']=='evidence' or r['a'] is None: continue
        p=probs[r['pid']]; rec=v['record']
        standing=[y for y in range(p.K) if not any(p.clues[x].kind=='elim' and y in p.clues[x].elim for x in rec)]
        last=[h[t-1] for h in v['nbrs'] if len(h)>=t and h[t-1].get('a') is not None]
        if not last: continue
        b,nb=collections.Counter(m['a'] for m in last).most_common(1)[0]
        G=p.G(); top=[y for y in standing if G[y]==max(G[z] for z in standing)]
        if b not in standing or b in top: continue
        conf=np.mean([m['kappa'] for m in last if m['a']==b])
        key=('all' if nb==len(last) else 'some', 'conf>=.9' if conf>=0.9 else 'conf<.9', '2 standing' if len(standing)<=2 else '3+')
        m={}
        for lab,pp in PS.items():
            th=pp[r['type']]; m[lab]=np.mean([mA.act(rng,p,v,th).a==b for _ in range(40)])
        out[key].append((r['a']==b, m))
print("single-agent trials: neighbours state a standing candidate the witnesses do not favour; P(answer it)")
for k in sorted(out):
    v=out[k]; print(f"  {' | '.join(k):<32} n={len(v):<5} real {np.mean([x[0] for x in v]):.2f}  "+'  '.join(f"{l} {np.mean([x[1][l] for x in v]):.2f}" for l in PS))
