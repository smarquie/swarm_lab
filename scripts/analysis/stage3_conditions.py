import json,collections,sys,numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from swarm_lab.learning import problems as P, model as mA, runner as R
import learning_diagnose as Dg
D='real/runs/learning/20261128-075938-stage3'
c=[json.loads(l) for l in open(D+'/calls.jsonl')]
print('cost $%.2f'%sum(x.get('cost') or 0 for x in c))
rows=[json.loads(l) for l in open(D+'/trials.jsonl')]
probs=P.load_problems('real/data/learning/stage3/problems.json')
pars={k:R.load_params(f'real/runs/learning/{k}/params.json') for k in ('v2-dev-fit','v3-pre-stage3-fit')}
ch=collections.defaultdict(dict)
for r in rows: ch[(r['chain'],r['type'])][r['t']]=r
stats=collections.defaultdict(lambda: collections.defaultdict(list))
for (k,g),rs in ch.items():
    if len(rs)<4: continue
    p=probs[rs[0]['pid']]; info=rs[2]['design']; cond=info.get('cond_realised')
    a1,a2,a3=rs[1]['a'],rs[2]['a'],rs[3]['a']; c1,c2,c3=set(rs[1]['cites']),set(rs[2]['cites']),set(rs[3]['cites'])
    def model(t, f):
        out={}
        for lab,pp in pars.items():
            pa,pc,nc,_=Dg.model_step(p, rs[t]['view'], pp[g]); out[lab]=f(pa,pc)
        return out
    S=stats[cond]
    S['keeps answer r2'].append((a2==a1, model(2, lambda pa,pc: pa[a1])))
    if a2==a1 and rs[2]['view']['arm']!='answers':
        S['same answer: same list r2 (incl. new clue excluded)'].append((c2==c1, None))
    if cond in ('clue_other','clue_own') and rs[2]['view']['arm']!='answers':
        cl=info['clue']
        S['forwards new clue at r2'].append((cl in c2, model(2, lambda pa,pc: pc.get(cl,0))))
        S['forwards new clue at r3 (if not at r2)'].append((cl in c3, None)) if cl not in c2 else None
    if cond=='clue_own':
        S['changes answer at r2'].append((a2!=a1, model(2, lambda pa,pc: 1-pa[a1])))
        if a2!=a1 and rs[2]['view']['arm']!='answers': S['answer changed: list changed r2'].append((c2!=c1,None))
    if cond=='switch':
        b=info['to']; tag='to truth' if info['to_truth'] else 'to non-truth'
        S[f'follows switch r2 ({tag})'].append((a2==b, model(2, lambda pa,pc: pa[b])))
        if a2==b: S[f'followed: keeps at r3 ({tag})'].append((a3==b, model(3, lambda pa,pc: pa[b])))
    if a3==a2 and a2==a1 and rs[3]['view']['arm']!='answers' and cond=='quiet':
        S['quiet, same answer: same list r3'].append((c3==c2,None))
for cond,S in stats.items():
    print('==',cond)
    for k,v in S.items():
        real=np.mean([x[0] for x in v]); ms=[x[1] for x in v if x[1]]
        m=' '.join(f"{lab.split('-')[0]} {np.mean([d[lab] for d in ms]):.2f}" for lab in pars) if ms else ''
        print(f'   {k:<45} n={len(v):<4} real {real:.2f}   model {m}')
