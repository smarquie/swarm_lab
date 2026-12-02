"""Fit the arm-F account parameters from Stage 2c (paper, Definition 5: quantal response on
v = log tau + (kappa + kappa_K 1{own correct}) 1{own} + omega 1{top}, v(new) = log tau(none) + nu).

    python scripts/fit_stage2c.py runs/<planted2c run> [runs/<planted2d run> ...] [--base runs/stage2-fit.json] [--out ...]
Several runs are pooled (Stage 2c, contested displays, with Stage 2d, clear displays: the full range).

Writes the base fit with, for every receiver model, the key "<model>|targeted" (fitted on the targeted-account
trials). For diagnosis it also reports, on the same trials, the log-likelihood per choice of the existing
"three" and "none" parameters and of the refit, and the keep / top-alternative / new shares by condition.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
FREE = ["logbeta", "kappa", "omega", "nu", "kknow"]
# Ambiguous displays span a narrow range of probabilities, so the parameters are bounded to the range seen in
# Stages 2 and 2b (beta up to 20, the bonuses within +-5) to keep near-deterministic cells finite.
BOUNDS = [(-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0), (-12.0, 5.0), (-5.0, 5.0)]


def prep(ts):
    out = []
    for t in ts:
        ps = [t["p_own"]] + list(t["p_alts"]) + [t["p_none"]]
        opts = ["keep"] + [f"alt{k + 1}" for k in range(t["n_alt"])] + ["new"]
        u = np.log(ps); disp = np.array(ps[:-1])
        top = np.zeros(len(ps)); top[int(np.argmax(disp))] = 1
        own = np.zeros(len(ps)); own[0] = 1
        new = np.zeros(len(ps)); new[-1] = 1
        out.append((u, own, top, new, opts.index(t["choice"]), float(bool(t["own_correct"]))))
    return out


def nll_params(p, data):
    L = 0.0
    for u, own, top, new, c, know in data:
        v = p["beta"] * (u + (p["kappa"] + p["kknow"] * know) * own + p["omega"] * top + p["nu"] * new)
        v -= v.max()
        L -= v[c] - math.log(np.exp(v).sum())
    return L


def nll(th, data):
    p = dict(zip(FREE, th)); p["beta"] = math.exp(p.pop("logbeta"))
    return nll_params(p, data)


def fit(data):
    best = None
    for s in ([0.5, 0.2, 0.5, -1.0, 0.8], [1.0, -0.2, 0.3, -3.0, 1.2], [0.3, 0.5, 1.0, -0.5, 0.3]):
        r = minimize(nll, s, args=(data,), method="L-BFGS-B", bounds=BOUNDS)
        if best is None or r.fun < best.fun:
            best = r
    p = dict(zip(FREE, map(float, best.x))); p["beta"] = math.exp(p.pop("logbeta")); p["nu"] = max(p["nu"], -12.0)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="+")
    ap.add_argument("--base", default="runs/stage2-fit.json")
    ap.add_argument("--out", default="runs/stage2-fit-F.json")
    a = ap.parse_args()
    base = json.load(open(ROOT / a.base if not Path(a.base).is_absolute() else a.base))
    rows = [json.loads(l) for d in a.run for l in open(Path(d) / "planted.jsonl")]
    T = [t for r in rows if not r.get("skipped") for t in r["trials"]]
    out = dict(base)
    COND = "split" if any(t["accounts"] == "split" for t in T) else "targeted"
    out["_note"] = base.get("_note", "") + f"; '|{COND}' keys fitted on {', '.join(a.run)}"
    print(f"{len(T)} trials")
    for m in sorted({t["receiver"] for t in T}):
        for cond in ("none", COND):
            ts = [t for t in T if t["receiver"] == m and t["accounts"] == cond]
            if not ts:
                continue
            d = prep(ts); n = len(ts)
            keep = np.mean([t["choice"] == "keep" for t in ts])
            topalt = np.mean([t["choice"] != "keep" and t["choice"] != "new" and
                              t["p_alts"][int(t["choice"][3:]) - 1] == max(t["p_alts"]) for t in ts])
            newsh = np.mean([t["choice"] == "new" for t in ts])
            line = f"{m:9s} {cond:9s} n {n:4d}  keep {keep:.2f}  top alt {topalt:.2f}  new {newsh:.2f}"
            line += f" | loglik/choice: three {-nll_params(base[m + '|three'], d) / n:.3f}" \
                    f"  none {-nll_params(base[m + '|none'], d) / n:.3f}"
            if cond == COND:
                p = fit(d); p["n"] = n
                out[f"{m}|{COND}"] = p
                line += f"  refit {-nll_params(p, d) / n:.3f}  " + str({k: round(v, 2) for k, v in p.items() if k != 'n'})
            print(line)
    print(f"by display (own answer vs strongest rival): keep share, none / {COND}")
    def kind(t):
        g = t["p_own"] - max(t["p_alts"])
        return "contested" if abs(g) < 0.15 else "own ahead" if g > 0 else "own behind"
    for m in sorted({t["receiver"] for t in T}):
        line = f"  {m:9s}"
        for k in ("own ahead", "contested", "own behind"):
            v = [np.mean([t["choice"] == "keep" for t in T if t["receiver"] == m and kind(t) == k and t["accounts"] == c] or [np.nan])
                 for c in ("none", COND)]
            line += f" | {k}: {v[0]:.2f} / {v[1]:.2f}"
        print(line)
    dest = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    if dest.exists():
        raise SystemExit(f"{dest} exists: not overwritten")
    json.dump(out, open(dest, "w"), indent=1)
    print("written", dest)
