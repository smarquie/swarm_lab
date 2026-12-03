"""Summarise runs_comp.jsonl (topology paper, section 6): per condition, means with 95% bootstrap intervals
over problems.

    python scripts/topology/analyse_composition.py RUNDIR      -> RUNDIR/summary_comp.json and printed tables"""
import sys, json, collections
import numpy as np
from pathlib import Path

KEYS = ('tau', 'cc', 'wrong_cons', 'stuck', 't_cons')


def boot(by_problem, rng, B=1000):
    keys = list(by_problem)
    means = [np.mean([v for v in by_problem[k] if v is not None]) if any(v is not None for v in by_problem[k])
             else np.nan for k in keys]
    means = np.array(means, float)
    m = np.nanmean(means)
    idx = rng.integers(0, len(keys), (B, len(keys)))
    bs = np.nanmean(means[idx], axis=1)
    return [float(m), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def main():
    d = Path(sys.argv[1])
    rows = collections.defaultdict(list)
    for line in open(d / 'runs_comp.jsonl'):
        r = json.loads(line)
        rows[r['cond']].append(r)
    conds = {c['id']: c for c in json.loads((d / 'conditions_comp.json').read_text())}
    rng = np.random.default_rng(0)
    out = {}
    for cid, rs in rows.items():
        s = dict(conds.get(cid, {}), runs=len(rs))
        for k in KEYS:
            byp = collections.defaultdict(list)
            for r in rs:
                v = r[k]
                byp[r['problem']].append(None if v is None else float(v))
            s[k] = boot(byp, rng)
        types = sorted({g for r in rs for g in r['correct_by_type']})
        s['correct_by_type'] = {g: float(np.mean([r['correct_by_type'][g] for r in rs if g in r['correct_by_type']]))
                                for g in types}
        out[cid] = s
    (d / 'summary_comp.json').write_text(json.dumps(out, indent=1))
    for exp in ('dose', 'pairs', 'hub', 'schedule'):
        print(f'\n== {exp}')
        for cid in sorted(c for c in out if out[c].get('exp') == exp):
            s = out[cid]
            print(f"{cid:42s} tau {s['tau'][0]:5.1f}  cc {s['cc'][0]:.2f}  wrong {s['wrong_cons'][0]:.3f} "
                  f"[{s['wrong_cons'][1]:.3f},{s['wrong_cons'][2]:.3f}]  stuck {s['stuck'][0]:.3f}  "
                  f"tcons {s['t_cons'][0]:5.1f}  by type {({g: round(v, 2) for g, v in s['correct_by_type'].items()})}")


if __name__ == '__main__':
    main()
