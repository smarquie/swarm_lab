"""Put back swarms that an earlier drop_failed removed by mistake (30 Nov 2026).

The first drop_failed also removed swarms whose only flaw was a genuine reply with unusable probabilities. This
appends to RUN/swarms.jsonl every swarm of BACKUP that is not already in RUN and has no "error:" placeholder (the
fixed rule). RUN/swarms.jsonl is first copied to _to_delete/<run>__swarms.jsonl.pre-restore (nothing is deleted).

    python scripts/restore_swarms.py RUN BACKUP
"""
import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
run, backup = Path(sys.argv[1]), Path(sys.argv[2])
f = run / "swarms.jsonl"
have = {json.loads(l)["key"] for l in open(f) if l.strip()}
bad = lambda r: any(any(str(x).startswith("error:") for x in (m.get("parse") or [])) for row in r["msgs"] for m in row)
old = [json.loads(l) for l in open(backup) if l.strip()]
add = [r for r in old if r["key"] not in have and not bad(r)]
(ROOT / "_to_delete").mkdir(exist_ok=True)
keep = ROOT / "_to_delete" / f"{run.name}__swarms.jsonl.pre-restore"
k = 2
while keep.exists():
    keep = ROOT / "_to_delete" / f"{run.name}__swarms.jsonl.pre-restore{k}"; k += 1
shutil.copy2(f, keep)
with open(f, "a") as out:
    for r in add:
        out.write(json.dumps(r) + "\n")
print(f"{run.name}: {len(have)} swarms before, restored {len(add)}: {[r['key'] for r in add]}")
print(f"still missing (broken in the backup, re-run them with --resume): "
      f"{sorted(r['key'] for r in old if r['key'] not in have and bad(r))}")
