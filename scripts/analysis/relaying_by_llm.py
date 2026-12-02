import sys,json,numpy as np,collections
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl, load_params
import learning_diagnose as D
R='real/runs/learning/'
params=load_params(sys.argv[1])
runs=[R+'20261128-145258-swarms-dev-ls-2',R+'20261128-144923-swarms-training-ls-2']
out=collections.defaultdict(list)
for run in runs:
    st=json.loads((Path(run)/'meta.json').read_text())['set']
    probs=P.load_problems(Path('real/data/learning')/st/'problems.json'); D._PROBS.update(probs)
    jobs={j['pid']:j for j in json.loads((Path('real/data/learning')/st/'jobs.json').read_text())}
    for sw in read_jsonl(Path(run)/'swarms.jsonl'):
        if sw['arm']=='answers': continue
        sw=dict(sw); sw['adj']=jobs[sw['pid']]['adj']; p=probs[sw['pid']]
        for e in D.events(p,sw,params):
            v=sw['views'][e['t']][e['i']]
            miss={x for m in e['nb_lacks'].values() for x in m if p.clues[x].kind=='elim'}
            for x in miss:
                src=v['record'][x]; age='own' if src[0]=='own' else ('new' if e['t']-(src[1]+1)==0 else 'older')
                full=len([c for c in v['record'] if p.clues[c].kind=='elim'])>3
                out[(e['type'],age)].append((x in e['cites'], e['m_pc'].get(x,0)))
                out[('ALL',age, 'more than 3 records held' if full else '3 or fewer held')].append((x in e['cites'], e['m_pc'].get(x,0)))
for k in sorted(out,key=str):
    v=out[k]; print(f"{' | '.join(k):<45} n={len(v):<4} real {np.mean([a for a,b in v]):.2f}  model {np.mean([b for a,b in v]):.2f}")
