import sys,json,numpy as np,collections
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from swarm_lab.learning import model as mA, runner as R
import learning as L
from argparse import Namespace
c=L.cfg_of(Namespace(config=None,data_dir='real/data/learning',run_dir='real/runs/learning'))
Rr='real/runs/learning'; PS=R.load_params(f'{Rr}/v3-stage3-fit/params.json')
rows_out=[]
for run,st in ((f'{Rr}/20261127-125818-stage2',2),(f'{Rr}/20261127-143823-stage2b','2b'),(f'{Rr}/20261127-181037-stage2c','2c'),(f'{Rr}/20261128-075938-stage3','3')):
    rows,probs=L.load_trial_rows(run,c,st)
    for r in rows:
        v=r['view']; t=v['t']
        if t<1 or v['arm']=='evidence' or r['report'] is None: continue
        p=probs[r['pid']]; rec=v['record']
        standing=[y for y in range(p.K) if not any(p.clues[x].kind=='elim' and y in p.clues[x].elim for x in rec)]
        if len(standing)!=2: continue
        last=[h[t-1] for h in v['nbrs'] if len(h)>=t and h[t-1].get('a') is not None]
        if not last: continue
        G=p.G(); w=max(standing,key=lambda y:G[y]); b=[y for y in standing if y!=w][0]
        n_b=sum(m['a']==b for m in last); n_w=sum(m['a']==w for m in last)
        f=mA.features(p,v); bel=mA.belief(f,PS[r['type']],False)
        rows_out.append((r['type'], n_b>n_w, n_b>0, r['report'][b], bel[b], r['a']==b))
A=collections.defaultdict(list)
for x in rows_out: A[('more neighbours say the other one' if x[1] else ('some say it' if x[2] else 'none say it'))].append(x)
for k,v in A.items():
    rep=np.array([x[3] for x in v]); bel=np.array([x[4] for x in v])
    print(f"{k:<36} n={len(v):<4} real report on the non-witness candidate: mean {rep.mean():.2f}, share >0.5 {np.mean(rep>0.5):.2f} | model belief mean {bel.mean():.2f} | answers it {np.mean([x[5] for x in v]):.2f}")
