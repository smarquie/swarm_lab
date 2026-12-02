"""Fit the agent's response (paper, Definition of the quantal response) on planted trials.

    python scripts/fit_response.py --none runs/<stage 2> runs/<stage 2b> --split runs/<stage 2f> \
        [--recognition] [--exclude kimi:135] [--base runs/<fit>.json --receivers <model>] --out runs/<fit>.json

For every model and every content condition found in the given runs ('none' from the --none runs, 'split' from
the --split runs), maximizes the likelihood of the observed choices (keep, an alternative, a new answer) under

    v(G)   = log tau(G) + omega 1{G top} + (kappa + kknow 1{own correct}) 1{G own} + krecog 1{G correct, not own}
    v(new) = log tau(none) + nu,          P(G) proportional to exp(beta v(G)),

with krecog fixed at 0 unless --recognition is given (and at 0 for a model and condition without any trial in
which the agent was wrong and a correct alternative was displayed). Parameters are bounded (log beta in [-3, 3], the bonuses
in [-5, 5], nu in [-12, 5]) because single display types span a narrow range of probabilities. The correctness
of an alternative is read from the trials in which its author was the receiver. The creation parameter zeta is
copied from --zeta-from (default runs/stage2-fit.json). Prints the per-choice log-likelihood and the observed and
fitted keep and recognition rates; refuses to overwrite --out.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["logbeta", "kappa", "omega", "nu", "kknow", "krecog"]
BOUNDS = [(-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0), (-12.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)]


def load(run, exclude):
    rows = [json.loads(l) for l in open(Path(run) / "planted.jsonl")]
    out = []
    for r in rows:
        if r.get("skipped"):
            continue
        right = {}                                       # cluster -> correct, from the receivers' own answers
        for t in r["trials"]:
            right[t["own"]["cluster"]] = bool(t["own_correct"])
        for t in r["trials"]:
            if (t["receiver"], str(r["qid"])) in exclude:
                continue
            alts = [bool(a.get("correct", right.get(a["cluster"], False))) for a in t["alternatives"][:t["n_alt"]]]
            out.append(dict(t, qid=r["qid"], alt_correct=alts))
    return out


def prep(ts):
    data = []
    for t in ts:
        ps = [t["p_own"]] + list(t["p_alts"]) + [t["p_none"]]
        n = len(ps)
        top = np.zeros(n); top[int(np.argmax(ps[:-1]))] = 1
        own = np.zeros(n); own[0] = 1
        new = np.zeros(n); new[-1] = 1
        rec = np.zeros(n)
        for k, c in enumerate(t["alt_correct"]):
            rec[k + 1] = float(c)
        opts = ["keep"] + [f"alt{k + 1}" for k in range(t["n_alt"])] + ["new"]
        data.append((np.log(ps), own, top, new, rec, opts.index(t["choice"]), float(bool(t["own_correct"]))))
    return data


def probs(p, d):
    u, own, top, new, rec, _, know = d
    v = p["beta"] * (u + (p["kappa"] + p["kknow"] * know) * own + p["omega"] * top + p["nu"] * new
                     + p.get("krecog", 0.0) * rec)
    v = np.exp(v - v.max())
    return v / v.sum()


def nll(th, data, names):
    p = dict(zip(names, th)); p["beta"] = math.exp(p.pop("logbeta"))
    return -sum(math.log(max(probs(p, d)[d[5]], 1e-300)) for d in data)


def fit(data, recognition):
    names = NAMES if recognition else NAMES[:-1]
    bounds = BOUNDS[:len(names)]
    best = None
    for s in ([0.5, 0.2, 0.5, -1.0, 0.8, 0.5], [1.0, -0.2, 0.3, -3.0, 1.2, 0.0], [0.3, 0.5, 1.0, -0.5, 0.3, 1.0]):
        r = minimize(nll, s[:len(names)], args=(data, names), method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    p = dict(zip(names, map(float, best.x))); p["beta"] = math.exp(p.pop("logbeta"))
    p.setdefault("krecog", 0.0)
    return p, best.fun


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--none", nargs="+", required=True, help="planted runs whose 'none' trials fit the no-content response")
    ap.add_argument("--split", nargs="*", default=[], help="planted runs whose 'split' trials fit the response to the cases")
    ap.add_argument("--recognition", action="store_true", help="fit krecog (otherwise fixed at 0)")
    ap.add_argument("--exclude", nargs="*", default=["kimi:135"], help="model:qid pairs left out (default kimi:135)")
    ap.add_argument("--zeta-from", default="runs/stage2-fit.json")
    ap.add_argument("--base", default=None, help="an existing fit file whose entries are kept unless refitted here")
    ap.add_argument("--receivers", nargs="*", default=None, help="fit only these models (default: every receiver)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    exclude = {tuple(x.split(":")) for x in a.exclude}
    sets = {"none": [t for r in a.none for t in load(r, exclude) if t["accounts"] == "none"],
            "split": [t for r in a.split for t in load(r, exclude) if t["accounts"] == "split"]}
    zf = ROOT / a.zeta_from if not Path(a.zeta_from).is_absolute() else Path(a.zeta_from)
    base = json.load(open(ROOT / a.base if not Path(a.base).is_absolute() else a.base)) if a.base else {}
    out = dict(base)
    out.update({"_zeta": json.load(open(zf))["_zeta"],
           "_note": f"fit_response.py; recognition={a.recognition}; none from {a.none}; split from {a.split}; "
                    f"excluded {sorted(exclude)}" + (f"; other entries from {a.base}" if a.base else "")})
    print(f"recognition term: {'fitted' if a.recognition else 'fixed at 0'}")
    for cond, T in sets.items():
        for m in sorted({t["receiver"] for t in T} & set(a.receivers or {t["receiver"] for t in T})):
            ts = [t for t in T if t["receiver"] == m]
            d = prep(ts)
            informative = any(x[6] == 0 and x[4].any() for x in d)
            p, f = fit(d, a.recognition and informative)
            if a.recognition and not informative:
                print(f"  {m} {cond}: no trial with a wrong own answer and a correct alternative; krecog set to 0")
            p["n"] = len(ts)
            out[f"{m}|{cond}"] = p
            keep_o = np.mean([x[5] == 0 for x in d]); keep_f = np.mean([probs(p, x)[0] for x in d])
            rec = [x for x in d if x[6] == 0 and x[4].any()]
            rec_o = np.mean([x[4][x[5]] == 1 for x in rec]) if rec else float("nan")
            rec_f = np.mean([probs(p, x)[x[4] == 1].sum() for x in rec]) if rec else float("nan")
            print(f"{m:9s} {cond:6s} n {len(ts):5d}  loglik/choice {-f / len(ts):.3f}  keep obs {keep_o:.2f} fit {keep_f:.2f}"
                  f"  | wrong, correct alt shown: adopt it obs {rec_o:.2f} fit {rec_f:.2f}  "
                  + str({k: round(v, 2) for k, v in p.items() if k != 'n'}))
    dest = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    if dest.exists():
        raise SystemExit(f"{dest} exists: not overwritten")
    json.dump(out, open(dest, "w"), indent=1)
    print("written", dest)
