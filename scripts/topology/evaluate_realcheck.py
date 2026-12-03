"""Evaluate the real-swarm check against its registration (topology paper, section 7.3). No API calls.

    python scripts/topology/evaluate_realcheck.py RUN_DIR [RUN_DIR ...]
        [--registration runs/topocheck/registrations/realcheck1.json]

Reads every swarms.jsonl in the run folders, keeps the swarms of the registered jobs, checks the design hashes,
applies rules R1-R4 and writes RUN_DIR/evaluation_realcheck1.json (the first run folder)."""
import sys, json, hashlib, argparse
import numpy as np
from pathlib import Path
from scipy.stats import fisher_exact

sys.path.insert(0, '.')
from swarm_lab.learning import problems as P


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+'); ap.add_argument('--registration', default='runs/topocheck/registrations/realcheck1.json')
    a = ap.parse_args()
    reg = json.loads(Path(a.registration).read_text())
    data = Path('data/topocheck/pilot')
    for f in ('jobs.json', 'problems.json'):
        if sha(data / f) != reg['hashes'][f]:
            sys.exit(f'{f} does not match the registration')
    jobs = {j['key']: j for j in json.loads((data / 'jobs.json').read_text())}
    probs = P.load_problems(data / 'problems.json')
    T = reg['T']
    rows = {}
    for rd in a.runs:
        for line in open(Path(rd) / 'swarms.jsonl'):
            r = json.loads(line)
            if r['key'] in jobs:
                rows[r['key']] = r
    out, counts = {}, {}
    for cell in reg['cells']:
        keys = [k for k, j in jobs.items() if j['cell'] == cell]
        got = [rows[k] for k in keys if k in rows]
        res = []
        for r in got:
            p = probs[r['pid']]
            A = np.array([[m['a'] for m in row] for row in r['msgs']])
            last = A[T]
            v, c = np.unique(last, return_counts=True); k = int(np.argmax(c))
            same = [len(set(A[t])) == 1 and A[t, 0] != p.truth for t in range(1, T + 1)]
            filled = sum('filled' in (m.get('parse') or []) for row in r['msgs'] for m in row)
            res.append(dict(key=r['key'], stuck=bool(c[k] > len(last) / 2 and v[k] != p.truth),
                            wrong_cons=bool(any(same)), cc=bool((last == p.truth).all()),
                            final_acc=float((last == p.truth).mean()), filled=int(filled)))
        n = len(res); s = sum(x['stuck'] for x in res)
        counts[cell] = (s, n)
        pr_ = reg['predictions'][cell]
        out[cell] = dict(n=n, of=len(keys), stuck=s / n if n else None, wrong_cons=np.mean([x['wrong_cons'] for x in res]) if n else None,
                         cc=np.mean([x['cc'] for x in res]) if n else None,
                         final_acc=np.mean([x['final_acc'] for x in res]) if n else None,
                         filled_messages=sum(x['filled'] for x in res),
                         model_stuck=pr_['stuck'], swarms=res)

    def fisher(a_, b_):
        (sa, na), (sb, nb) = counts[a_], counts[b_]
        if not na or not nb:
            return None
        return float(fisher_exact([[sa, na - sa], [sb, nb - sb]], alternative='greater')[1])

    rules = dict(R1=fisher('K16-qwen16', 'K16-mixed'), R2=fisher('K16-qwen8gpt8', 'K16-mixed'),
                 R3=fisher('D8-qwen16', 'D8-qwen14glm2'))
    R4 = {c: (out[c]['stuck'] is not None and out[c]['model_stuck']['lo'] - 1e-9 <= out[c]['stuck'] <= out[c]['model_stuck']['hi'] + 1e-9)
          for c in reg['cells'] if out[c]['n']}
    ev = dict(registration=a.registration, runs=a.runs, cells={c: {k: v for k, v in o.items() if k != 'swarms'} for c, o in out.items()},
              p_values=rules, R1=rules['R1'] is not None and rules['R1'] < 0.05,
              R2=rules['R2'] is not None and rules['R2'] < 0.05, R3=rules['R3'] is not None and rules['R3'] < 0.05,
              R4=R4, swarms={c: o['swarms'] for c, o in out.items()})
    fn = Path(a.runs[0]) / 'evaluation_realcheck1.json'
    fn.write_text(json.dumps(ev, indent=1, default=float))
    print(f"{'cell':15s} {'n':>5s}  real wrong maj.  model [95% interval]   real wrong cons.  real all correct")
    for c in reg['cells']:
        o = out[c]
        if not o['n']:
            print(f'{c:15s}     0  (not run)'); continue
        m = o['model_stuck']
        print(f"{c:15s} {o['n']:2d}/{o['of']:2d}  {o['stuck']:.2f}             {m['mean']:.2f} [{m['lo']:.2f}, {m['hi']:.2f}]"
              f"      {o['wrong_cons']:.2f}              {o['cc']:.2f}")
    print('p-values', rules, '| R1', ev['R1'], 'R2', ev['R2'], 'R3', ev['R3'], '| R4', R4)
    print(f'wrote {fn}')


if __name__ == '__main__':
    main()
