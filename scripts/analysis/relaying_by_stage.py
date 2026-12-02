import sys,json,numpy as np,collections
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from swarm_lab.learning import model as mA, runner as R, protocol as pr
import learning as L, learning_diagnose as D
from argparse import Namespace
pr.set_version('ls-2')
c=L.cfg_of(Namespace(config=None,data_dir='real/data/learning',run_dir='real/runs/learning'))
pr.set_version('ls-2')
Rr='real/runs/learning'; params=R.load_params(sys.argv[1])
out=collections.defaultdict(list)
for run,st in ((f'{Rr}/20261128-141937-stage2-ls-2',2),(f'{Rr}/20261128-143914-stage2c-ls-2','2c'),(f'{Rr}/20261128-144345-stage3-ls-2','3'),(f'{Rr}/20261128-150357-stage4-ls-2','4')):
    rows,probs=L.load_trial_rows(run,c,st)
    for r in rows[::2]:
        v=r['view']
        if v['t']<1 or v['arm']=='answers' or r['a'] is None: continue
        p=probs[r['pid']]; f=mA.features(p,v)
        if st in ('2','2c'): f.own_history=False
        _,pc,_,_=D.model_step(p,v,params[r['type']],draws=30)
        for k,cid in enumerate(f.cite_ids):
            if f.cite_own[k]: age='own'
            elif cid in f.prev_cites: continue
            elif f.cite_new[k]: age='new'
            else: age='older'
            out[(f'stage {st}', age)].append((cid in r['cites'], pc.get(cid,0)))
for k in sorted(out):
    v=out[k]; print(f"{' | '.join(k):<20} n={len(v):<5} real {np.mean([a for a,b in v]):.2f}  model {np.mean([b for a,b in v]):.2f}")
