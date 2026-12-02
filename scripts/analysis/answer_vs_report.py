import sys,json,numpy as np,collections
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from swarm_lab.learning import model as mA
import learning as L
from argparse import Namespace
c=L.cfg_of(Namespace(config=None,data_dir='real/data/learning',run_dir='real/runs/learning'))
Rr='real/runs/learning'; out=collections.defaultdict(list)
for run,st in ((f'{Rr}/20261127-125818-stage2',2),(f'{Rr}/20261127-143823-stage2b','2b'),(f'{Rr}/20261127-181037-stage2c','2c'),(f'{Rr}/20261128-075938-stage3','3')):
    rows,probs=L.load_trial_rows(run,c,st)
    for r in rows:
        v=r['view']; t=v['t']
        if r['a'] is None or r['report'] is None: continue
        rep=np.array(r['report']); a=r['a']
        last=[h[t-1] for h in v['nbrs'] if t>=1 and len(h)>=t and h[t-1].get('a') is not None]
        stated={m['a'] for m in last}
        top=rep.max(); is_top=rep[a]>=top-1e-9
        key=('answer stated by a neighbour' if a in stated else 'answer not stated by any neighbour')
        out[(r['type'],key)].append((is_top, top-rep[a]))
for k in sorted(out):
    v=out[k]; print(f"{k[0]:<9} {k[1]:<36} n={len(v):<5} answer is own top-reported candidate {np.mean([x[0] for x in v]):.3f}   mean gap when not {np.mean([x[1] for x in v if not x[0]] or [0]):.2f}")
