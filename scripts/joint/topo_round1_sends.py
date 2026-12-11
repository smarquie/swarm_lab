import sys,json,numpy as np
sys.path.insert(0,'.')
from swarm_lab.joint import problems as J, swarm as S, modelx as X, versions as V
from swarm_lab.learning import protocol as pr
from collections import Counter
D='data/joint/swarms-test'; P=J.load_problems(D+'/problems.json'); jobs={j['key']:j for j in json.load(open(D+'/jobs.json'))}
def classify(p,msgs,job):
    nos=job['node_of_seat']; son={n:s for s,n in enumerate(nos)}; N=len(nos)
    own=[set(p.seats[son[i]]) for i in range(N)]; need=set(c for S_ in p.meta['combos'] for c in S_)
    sent0=[set(msgs[0][i].get('send') or []) for i in range(N)]
    C=Counter()
    for i in range(N):
        for c in msgs[1][i].get('send') or []:
            C['own unsent' if c in own[i] and c not in sent0[i] else 'own resent' if c in own[i] else 'received']+=1
            C['needed' if c in need else 'not needed']+=1
        C['n_agents']+=1; C['n_sent']+=len(msgs[1][i].get('send') or [])
    return C
R=Counter()
for l in open('runs/joint/20261209-071039-swarms-test/swarms.jsonl'):
    r=json.loads(l)
    if r['cell'] in('bc-complete','bc-complete-conf'): R+=classify(P[r['pid']],r['msgs'],jobs[r['key']])
pr.set_version('ls-4'); TH=V.load(sys.argv[1] if len(sys.argv)>1 else 'jx-5'); rng=np.random.default_rng(5); M=Counter()
for j in jobs.values():
    if j['cell']!='bc-complete': continue
    p=P[j['pid']]
    for _ in range(3):
        sw=S.JSwarm(p,np.array(j['adj']),node_of_seat=j['node_of_seat'],rng=rng)
        offs={g:rng.normal(0,TH[g].sigma,p.K) for g in set(j['types'])}
        for t in range(2):
            ds=[]
            for i in range(sw.N):
                d=X.xact(rng,p,sw.model_view(i),TH[j['types'][i]],offset=offs[j['types'][i]]); ds.append(dict(report=d.report,a=d.a,send=d.cites))
            sw.commit(ds)
        M+=classify(p,sw.msgs,j)
for name,C in (('real',R),('model',M)):
    n=C['n_sent']; print(name,'records per agent at round 1:',round(n/C['n_agents'],2), {k:round(C[k]/n,2) for k in ('own unsent','own resent','received','needed','not needed')})
# own records left unsent after round 0
