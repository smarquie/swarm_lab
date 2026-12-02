"""Remove failed calls from a run so that resuming it (--resume RUN) redoes only those (30 Nov 2026).

A trial row fails when its reply could not be read (a is None). A swarm fails as a whole when any of its messages
was filled in after a failed API call (parse contains "error:..."), because its other agents then talked to a
placeholder. A genuine reply whose probabilities could not be used but whose answer and clue are valid does not
make a swarm fail.
The original file is first copied to _to_delete/<run>__<file>.orig (.orig2, .orig3, ... if that exists; nothing is deleted).

    python scripts/drop_failed.py RUN [RUN ...]        # e.g. runs/learning/20261130-082135-stage2cr-ls-4
    python scripts/drop_failed.py --types kimi RUN     # trial rows of these LLMs only
"""
import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--types", help="comma-separated LLM types (trial runs only); default all")
a = ap.parse_args()
types = set(a.types.split(",")) if a.types else None
(ROOT / "_to_delete").mkdir(exist_ok=True)
for run in a.runs:
    run = Path(run)
    f = run / "swarms.jsonl" if (run / "swarms.jsonl").exists() else run / "trials.jsonl"
    rows = [json.loads(l) for l in open(f) if l.strip()]
    if f.name == "swarms.jsonl":
        # only placeholders caused by a failed API call ("error:..."); a genuine reply with unusable probabilities
        # but a valid answer and clue is also filled in, and that swarm stays (fixed 30 Nov 2026)
        bad = lambda r: any(any(str(x).startswith("error:") for x in (m.get("parse") or []))
                            for row in r["msgs"] for m in row)
    else:
        bad = lambda r: r.get("a") is None and (types is None or r.get("type") in types)
    keep = [r for r in rows if not bad(r)]
    backup = ROOT / "_to_delete" / f"{run.name}__{f.name}.orig"
    k = 2
    while backup.exists():                       # never overwrite an earlier backup (30 Nov 2026)
        backup = ROOT / "_to_delete" / f"{run.name}__{f.name}.orig{k}"; k += 1
    shutil.copy2(f, backup)
    with open(f, "w") as out:
        for r in keep:
            out.write(json.dumps(r) + "\n")
    print(f"{run.name}: kept {len(keep)} of {len(rows)} rows, removed {len(rows) - len(keep)}; original in {backup}")
