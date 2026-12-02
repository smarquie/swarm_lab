"""Shared setup: configuration, environment, run folder, clients, questions, meaning indexes."""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import yaml

from .clients import Ledger, make_clients
from .meaning import MeaningIndex
from . import prompts

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)   # .env wins over keys already set in the shell
    except ImportError:
        pass


def load_questions(cfg) -> list[dict]:
    path = ROOT / cfg["questions"]["file"]
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    for i, r in enumerate(rows):
        r.setdefault("id", str(i))
        r["id"] = str(r.get("id") or i)
    return rows


def split_questions(cfg, rows):
    rng = random.Random(cfg["questions"]["seed"])
    rows = rows[:]
    rng.shuffle(rows)
    n1, n3 = cfg["questions"]["stage1_n"], cfg["questions"]["swarm_n"]
    return rows[:n1], rows[n1:n1 + n3]


class Session:
    """One run: a timestamped folder, a budget ledger, clients and per-question meaning indexes."""

    def __init__(self, cfg: dict, name: str, simulate: bool = False, world=None):
        self.cfg = cfg
        self.simulate, self.world = simulate, world
        prompts.OPTIONS.update(cfg.get("prompt") or {})
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = ROOT / cfg["run_dir"] / f"{stamp}-{name}{'-sim' if simulate else ''}"
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "config.json", "w") as f:
            json.dump(cfg, f, indent=1)
        if not simulate:
            load_env()
        self.ledger = Ledger(self.dir, cfg["budget"]["max_usd"], cfg["budget"].get("warn_usd"))
        self.clients = make_clients(cfg, self.ledger, simulate=simulate, world=world)
        self.judge = self.clients[cfg["judge"]["model"]]
        self.indexes: dict[str, MeaningIndex] = {}

    def index(self, q: dict) -> MeaningIndex:
        if q["id"] not in self.indexes:
            self.indexes[q["id"]] = MeaningIndex(q["id"], q["question"], q["answer"], self.judge,
                                                 self.cfg["judge"].get("temperature", 0.0))
        return self.indexes[q["id"]]

    def write(self, name: str, rows):
        with open(self.dir / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def save_indexes(self):
        with open(self.dir / "meanings.json", "w") as f:
            json.dump({k: v.to_dict() for k, v in self.indexes.items()}, f, indent=1)

    def summary(self) -> str:
        return f"{self.ledger.calls} calls, {self.ledger.spent:.4f} USD, results in {self.dir}"
