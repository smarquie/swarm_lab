"""Model clients with one interface, a shared budget guard and a call log.

Every call goes through `Client.generate(messages, temperature, max_tokens, logprobs, context)` and returns a
`Reply(text, logprobs, cost, usage)`. `context` is ignored by real models; the simulated client uses it to
reproduce the bounded update of the paper, so the whole pipeline can be tested without spending money.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class CallRejected(RuntimeError):
    """The provider refused this particular request (HTTP 400/422, e.g. a content filter). Not retried; the
    caller drops the sample, or the question if the request was essential."""


@dataclass
class Reply:
    text: str
    logprobs: list | None = None          # [(token, logprob, [(alt_token, alt_logprob), ...]), ...]
    cost: float = 0.0
    usage: dict = field(default_factory=dict)


class Ledger:
    """Thread-safe spending tracker and JSONL call log."""

    def __init__(self, run_dir: Path, max_usd: float, warn_usd: float | None = None):
        self.path = Path(run_dir) / "calls.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_usd, self.warn_usd = max_usd, warn_usd if warn_usd is not None else 0.8 * max_usd
        self.spent = 0.0
        self.calls = 0
        self._lock = threading.Lock()
        self._warned = False

    def reserve(self, estimate: float):
        with self._lock:
            if self.spent + estimate > self.max_usd:
                raise BudgetExceeded(f"budget {self.max_usd:.2f} USD would be exceeded (spent {self.spent:.4f})")

    def record(self, entry: dict):
        with self._lock:
            self.spent += entry.get("cost", 0.0)
            self.calls += 1
            if not self._warned and self.spent >= self.warn_usd:
                self._warned = True
                print(f"[budget] warning: {self.spent:.2f} USD spent of {self.max_usd:.2f}")
            with open(self.path, "a") as f:
                f.write(json.dumps(entry) + "\n")


class Client:
    def __init__(self, name: str, cfg: dict, ledger: Ledger):
        self.name, self.cfg, self.ledger = name, cfg, ledger
        self.label = cfg.get("label", name)
        self.max_workers = cfg.get("max_workers", 4)
        self.supports_logprobs = bool(cfg.get("logprobs", False))
        # Some models (current Claude models on API version 2026-10-21) accept no sampling parameters:
        # they always sample at the default temperature 1.0.
        self.temperature_control = bool(cfg.get("temperature_control", True))
        rpm = cfg.get("rpm")                              # requests per minute allowed by the provider (None: no limit)
        share = float(os.environ.get("SWARM_RPM_SHARE", "1"))   # processes running in parallel share the quota
        self._min_interval = 60.0 * share / rpm if rpm else 0.0
        self._next_slot = 0.0
        self._rate_lock = threading.Lock()

    def _wait_turn(self):
        if not self._min_interval:
            return
        with self._rate_lock:
            now = time.time()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._min_interval
        if slot > now:
            time.sleep(slot - now)

    def _cost(self, tin: int, tout: int) -> float:
        return tin / 1e6 * self.cfg.get("price_in", 0.0) + tout / 1e6 * self.cfg.get("price_out", 0.0)

    def _estimate(self, messages, max_tokens) -> float:
        chars = sum(len(m["content"]) for m in messages)
        return self._cost(chars // 3 + 50, max_tokens)

    def generate(self, messages, temperature=0.0, max_tokens=40, logprobs=False, context=None, tag="") -> Reply:
        self.ledger.reserve(self._estimate(messages, max_tokens))
        if not self.temperature_control:              # fixed by the provider (Claude: 1.0; Kimi K3 without thinking: 0.6)
            temperature = float(self.cfg.get("fixed_temperature", 1.0))
        t0 = time.time()
        for attempt in range(6):
            try:
                self._wait_turn()
                reply = self._call(messages, temperature, max_tokens, logprobs and self.supports_logprobs, context)
                break
            except (BudgetExceeded, TypeError, ValueError, KeyError):
                raise                                    # programming or configuration errors: do not retry
            except Exception as e:                      # retry transient errors with backoff
                status = getattr(e, "status_code", None)
                if status in (400, 422):
                    msg = f"{type(e).__name__} {status}: {str(e)[:400]}"
                    print(f"[{self.name}] request rejected, sample dropped: {msg[:200]}")
                    self.ledger.record({"model": self.name, "tag": tag, "messages": messages, "error": msg,
                                        "text": "", "usage": {}, "cost": 0.0, "time": time.time()})
                    raise CallRejected(msg) from e
                if attempt == 5 or status in (401, 403, 404):
                    raise
                wait = min(60, (5 if status == 429 else 1) * 2 ** attempt + random.random())
                print(f"[{self.name}] {type(e).__name__}: {str(e)[:160]} - retrying in {wait:.1f}s")
                time.sleep(wait)
        if not reply.text:
            print(f"[{self.name}] warning: empty reply ({reply.usage.get('stop')}, blocks {reply.usage.get('blocks')})")
        self.ledger.record({"model": self.name, "tag": tag, "messages": messages,
                            "temperature": temperature if self.temperature_control else f"fixed ({temperature})",
                            "text": reply.text, "usage": reply.usage, "cost": reply.cost,
                            "seconds": round(time.time() - t0, 3), "time": time.time()})
        return reply

    def _call(self, messages, temperature, max_tokens, logprobs, context) -> Reply:
        raise NotImplementedError


class AnthropicClient(Client):
    def __init__(self, name, cfg, ledger):
        super().__init__(name, cfg, ledger)
        import anthropic
        self.api = anthropic.Anthropic(api_key=os.environ[cfg["api_key_env"]])

    def _call(self, messages, temperature, max_tokens, logprobs, context):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [m for m in messages if m["role"] != "system"]
        kw = dict(model=self.cfg["model"], system=system, messages=msgs, max_tokens=max_tokens)
        extra = dict(self.cfg.get("extra_body") or {})   # e.g. thinking: {type: disabled}
        if self.temperature_control:                     # only for models/API versions that still accept it
            extra["temperature"] = temperature
        if extra:
            kw["extra_body"] = extra
        r = self.api.messages.create(**kw)
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        tin, tout = r.usage.input_tokens, r.usage.output_tokens
        return Reply(text, None, self._cost(tin, tout), {"in": tin, "out": tout, "stop": r.stop_reason,
                                                          "blocks": [getattr(b, "type", "?") for b in r.content]})


class OpenAICompatibleClient(Client):
    def __init__(self, name, cfg, ledger):
        super().__init__(name, cfg, ledger)
        from openai import OpenAI
        self.api = OpenAI(api_key=os.environ[cfg["api_key_env"]], base_url=cfg["base_url"])

    def _call(self, messages, temperature, max_tokens, logprobs, context):
        kw = dict(model=self.cfg["model"], messages=messages, temperature=temperature)
        kw[self.cfg.get("max_tokens_param", "max_tokens")] = max_tokens + int(self.cfg.get("reasoning_budget", 0))
        # reasoning_budget: extra output tokens for a model that always reasons before answering (Mistral Large 4)
        if logprobs:
            kw.update(logprobs=True, top_logprobs=20)
        if self.cfg.get("extra_body"):
            kw["extra_body"] = self.cfg["extra_body"]
        if self.cfg.get("top_p") is not None:            # Mistral: top_p must be 1 at temperature 0
            kw["top_p"] = self.cfg["top_p"]
        if self.cfg.get("random_seed"):                  # DashScope fixes seed=1234 unless told otherwise,
            kw["seed"] = random.randint(1, 2 ** 31 - 1)  # which makes repeated samples identical
        r = self.api.chat.completions.create(**kw)
        ch = r.choices[0]
        lp = None
        if logprobs and getattr(ch, "logprobs", None) and ch.logprobs.content:
            lp = [(t.token, t.logprob, [(a.token, a.logprob) for a in (t.top_logprobs or [])]) for t in ch.logprobs.content]
        tin = getattr(r.usage, "prompt_tokens", 0) or 0
        tout = getattr(r.usage, "completion_tokens", 0) or 0
        det = getattr(r.usage, "completion_tokens_details", None)
        text, blocks = message_text(ch.message.content)
        return Reply(text, lp, self._cost(tin, tout),
                     {"in": tin, "out": tout, "served": getattr(r, "model", None),
                      "reasoning": getattr(det, "reasoning_tokens", None) if det else None,
                      **({"blocks": blocks} if blocks else {})})


def message_text(content):
    """Reply text from a chat message. Some providers (Mistral Large 4) return a list of typed parts, e.g. a
    thinking part and a text part; only text parts are kept, and the part types are reported."""
    if content is None:
        return "", None
    if isinstance(content, str):
        return content, None
    parts, types = [], []
    for c in content:
        t = c.get("type") if isinstance(c, dict) else getattr(c, "type", None)
        types.append(t)
        if t == "text":
            parts.append(c.get("text", "") if isinstance(c, dict) else getattr(c, "text", ""))
    return "".join(parts), types


def make_clients(cfg: dict, ledger: Ledger, simulate: bool = False, world=None) -> dict:
    out = {}
    for name, mc in cfg["models"].items():
        if simulate:
            from .simulated import SimulatedClient
            out[name] = SimulatedClient(name, mc, ledger, world)
        elif mc["provider"] == "anthropic":
            out[name] = AnthropicClient(name, mc, ledger)
        else:
            out[name] = OpenAICompatibleClient(name, mc, ledger)
    return out
