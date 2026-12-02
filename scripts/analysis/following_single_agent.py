import sys,json,numpy as np,collections
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from swarm_lab.learning import model as mA, runner as R
import learning as L, learning_diagnose as D
from argparse import Namespace
c=L.cfg_of(Namespace(config=None,data_dir='real/data/learning',run_dir='real/runs/learning'))
Rr='real/runs/learning'; params=R.load_params(f'{Rr}/v3-stage3-fit/params.json')
out=collections.defaultdict(list)
for run,st in ((f'{Rr}/20261127-125818-stage2',2),(f'{Rr}/20261127-143823-stage2b','2b'),(f'{Rr}/20261127-181037-stage2c','2c'),(f'{Rr}/20261128-075938-stage3','3')):
    rows,probs=L.load_trial_rows(run,c,st)
    for r in rows:
        v=r['view']; t=v['t']
        if t<1 or v['arm']=='evidence' or r['a'] is None: continue
        p=probs[r['pid']]; rec=v['record']
        standing=[y for y in range(p.K) if not any(p.clues[x].kind=='elim' and y in p.clues[x].elim for x in rec)]
        last=[h[t-1] for h in v['nbrs'] if len(h)>=t and h[t-1].get('a') is not None]
        if not last: continue
        tg=collections.Counter(m['a'] for m in last)
        b,nb=tg.most_common(1)[0]
        G=p.G(); top=[y for y in standing if G[y]==max(G[z] for z in standing)]
        if b not in standing or b in top: continue          # testimony for a standing candidate the witnesses do not favour
        share=nb/len(last); conf=np.mean([m['kappa'] for m in last if m['a']==b])
        if conf<0.85: continue
        key=(f"stage {st if st=='3' else '2*'}", 'all neighbours' if share==1 else 'some neighbours', '2 standing' if len(standing)<=2 else '3+ standing')
        pa,_,_,_=D.model_step(p,v,params[r['type']])
        out[key].append((r['a']==b, pa[b]))
print("single agent: neighbours state, at >=85%, a standing candidate the witnesses do not favour; agent adopts it")
for k in sorted(out):
    v=out[k]; print(f"  {' | '.join(k):<50} n={len(v):<4} real {np.mean([x[0] for x in v]):.2f}  model {np.mean([x[1] for x in v]):.2f}")
