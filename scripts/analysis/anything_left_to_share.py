import sys,json,numpy as np,collections
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
R='real/runs/learning/'
for lab,runs in (('ls-1',[R+'dev',R+'train']),('ls-2',[R+'20261128-145258-swarms-dev-ls-2',R+'20261128-144923-swarms-training-ls-2'])):
    byr=collections.defaultdict(lambda: [0,0,0,0]); bytype=collections.defaultdict(lambda:[0,0]); full=[0,0]
    for run in runs:
        st=json.loads((Path(run)/'meta.json').read_text())['set']
        probs=P.load_problems(Path('real/data/learning')/st/'problems.json'); D._PROBS.update(probs)
        jobs={j['pid']:j for j in json.loads((Path('real/data/learning')/st/'jobs.json').read_text())}
        for sw in read_jsonl(Path(run)/'swarms.jsonl'):
            if sw['arm']=='answers': continue
            sw=dict(sw); sw['adj']=jobs[sw['pid']]['adj']; p=probs[sw['pid']]
            for e in D.events(p,sw):
                miss={x for m in e['nb_lacks'].values() for x in m if p.clues[x].kind=='elim'}
                t=min(e['t'],6); b=byr[t]; b[0]+=1
                if miss:
                    b[1]+=1; fw=any(x in e['cites'] for x in miss); b[2]+=fw
                    bytype[e['type']][0]+=1; bytype[e['type']][1]+=fw
                    if not fw: full[0]+=1; full[1]+= len(e['cites'])>=3
                # uninformed neighbours exist?
                b[3]+= (not e['informed'])
    print(f'== {lab}: agent-rounds holding >=1 clue a neighbour lacks, and what they do')
    for t in sorted(byr):
        n,h,f,u=byr[t]; print(f"  round {t}{'+' if t==6 else ' '}: holds something to give {h/n:5.0%} of agent-rounds ({h:4d}); gives it {f/max(h,1):4.0%};  agents still uninformed {u/n:4.0%}")
    print('  by LLM (agent-rounds holding something / share giving):', {g:(v[0], f"{v[1]/v[0]:.0%}") for g,v in sorted(bytype.items())})
    print(f'  when not giving, the citation list was full (3 clues): {full[1]/max(full[0],1):.0%} of {full[0]}')
