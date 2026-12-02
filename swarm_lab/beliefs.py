"""Answers and belief readouts.

- `answer`: the message an agent sends, decoded at the configured answer temperature (default 0: its mode).
- `read_belief`: the agent's belief over meanings, estimated from n samples at temperature 1 and grouped
  by meaning. Counts are smoothed with a Jeffreys prior (0.5 per meaning seen anywhere on the question),
  so that pairwise log-odds against an unsupported meaning stay finite.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .clients import CallRejected
from .prompts import FORMAT_REMINDER, parse_reply, well_formed


def _generate(client, messages, temperature, max_tokens, context, tag):
    """One reply. If it is not in the ANSWER/CONFIDENCE format (models sometimes start explaining when they
    see disagreement), ask once more for the format, showing the model its own unformatted reply."""
    r = client.generate(messages, temperature=temperature, max_tokens=max_tokens, context=context, tag=tag)
    if well_formed(r.text):
        return r
    retry = messages + [{"role": "assistant", "content": r.text or "(no reply)"},
                        {"role": "user", "content": FORMAT_REMINDER}]
    return client.generate(retry, temperature=temperature, max_tokens=max_tokens, context=context,
                           tag=tag + ":format-retry")


def answer(client, messages, temperature, max_tokens, index, context=None, tag="", mode_samples=5):
    """The answer an agent sends. At temperature 0 this is the mode of its belief. For a model whose temperature
    cannot be set, the mode is estimated as the most frequent meaning among `mode_samples` samples."""
    if temperature <= 0 and not client.temperature_control:
        def one(_):
            try:
                r = _generate(client, messages, 1.0, max_tokens, context, tag)
            except CallRejected:
                return None
            return parse_reply(r.text), r.text
        with ThreadPoolExecutor(max_workers=client.max_workers) as ex:
            got = [g for g in ex.map(one, range(mode_samples)) if g is not None]
        if not got:
            raise CallRejected("every sample for the answer was rejected")
        clusters = [index.cluster_of(t) for (t, _), _ in got]
        best = Counter(clusters).most_common(1)[0][0]
        members = [(t, c, raw) for ((t, c), raw), k in zip(got, clusters) if k == best]
        confs = [c for _, c, _ in members if c is not None]
        text = Counter(t for t, _, _ in members).most_common(1)[0][0]
        return {"text": text, "confidence": int(round(np.mean(confs))) if confs else None, "cluster": best,
                "raw": members[0][2], "mode_of": len(got), "mode_share": len(members) / len(got)}
    rep = _generate(client, messages, temperature, max_tokens, context, tag)
    text, conf = parse_reply(rep.text)
    return {"text": text, "confidence": conf, "cluster": index.cluster_of(text), "raw": rep.text}


def read_belief(client, messages, n, temperature, max_tokens, index, context=None, tag=""):
    def one(_):
        try:
            r = _generate(client, messages, temperature, max_tokens, context, tag)
        except CallRejected:
            return None
        return parse_reply(r.text)
    with ThreadPoolExecutor(max_workers=client.max_workers) as ex:
        samples = [x for x in ex.map(one, range(n)) if x is not None]
    if len(samples) < n / 2:
        raise CallRejected(f"{n - len(samples)} of {n} belief samples rejected")
    clusters = [index.cluster_of(t) for t, _ in samples]
    confs = [c for _, c in samples if c is not None]
    return {"counts": dict(Counter(clusters)), "n": len(samples), "rejected": n - len(samples),
            "mean_confidence": float(np.mean(confs)) if confs else None, "samples": [t for t, _ in samples]}


def belief_vector(counts: dict, n_clusters: int, prior: float = 0.5) -> np.ndarray:
    v = np.full(n_clusters, prior)
    for k, c in counts.items():
        v[int(k)] += c
    return v / v.sum()


def pairwise_logodds(counts: dict, a: int, b: int, n_clusters: int, prior: float = 0.5) -> float:
    p = belief_vector(counts, n_clusters, prior)
    return float(np.log(p[a]) - np.log(p[b]))
