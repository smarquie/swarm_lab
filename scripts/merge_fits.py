"""Merge fits run in parallel by type (fit --types ...) into one fit folder.

Usage: python scripts/merge_fits.py OUT_DIR FIT_DIR [FIT_DIR ...]

Each FIT_DIR holds params.json and fit_report.json for some types. Types must not overlap, and every FIT_DIR must
have used the same data and prompt version (checked on meta.json). Non-type keys of fit_report.json (such as
beta_T_star) are taken from the first folder.
"""
import json
import sys
from pathlib import Path


def main():
    out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
    if out.exists():
        raise SystemExit(f"{out} exists: choose a new folder")
    metas = [json.loads((d / "meta.json").read_text()) for d in dirs]
    keys = ("stage0", "stage1", "stage2", "stage2b", "stage2c", "stage3", "stage4", "bootstrap", "prompt_version")
    for k in keys:
        vals = {str(m.get(k)) for m in metas}
        if len(vals) > 1:
            raise SystemExit(f"fits differ in {k}: {vals}")
    params, report = {}, {}
    for d in dirs:
        p = json.loads((d / "params.json").read_text())
        r = json.loads((d / "fit_report.json").read_text())
        for g in p:
            if g in params:
                raise SystemExit(f"type {g} appears in more than one fit")
            params[g] = p[g]
            report[g] = r[g]
        for k, v in r.items():
            if k not in p and k not in report:
                report[k] = v
    out.mkdir(parents=True)
    (out / "params.json").write_text(json.dumps(params, indent=1))
    (out / "fit_report.json").write_text(json.dumps(report, indent=1, default=float))
    (out / "meta.json").write_text(json.dumps(dict(metas[0], merged_from=[str(d) for d in dirs])))
    print(f"merged {sorted(params)} into {out}")


if __name__ == "__main__":
    main()
