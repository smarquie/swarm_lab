"""Check every provider needed by the mediated protocol before any paid run.

For each provider it (1) lists the available models that match the candidate names, (2) sends one short
question at temperature 1.0 and at 0.0, with and without the provider's switch for turning reasoning off,
and (3) reports what was accepted, the reply, the token counts and the reasoning tokens if any.
Each call costs a fraction of a cent. Keys are read from .env and never printed.

    python scripts/provider_check.py                 # all providers
    python scripts/provider_check.py --only glm kimi # some of them
    python scripts/provider_check.py --model kimi=kimi-k3   # override a candidate model id

Needed in .env: ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, ZAI_API_KEY, MOONSHOT_API_KEY,
DEEPSEEK_API_KEY, DASHSCOPE_API_KEY, MISTRAL_API_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab.core import load_env  # noqa: E402
from swarm_lab.clients import message_text  # noqa: E402

QUESTION = [{"role": "user", "content": "In what year did the Berlin Wall fall? Reply with the year only."}]

# role, key, base_url (None = SDK default), name keywords for the model list, candidate model ids,
# and request variants that switch reasoning off (empty dict = provider default)
PROVIDERS = {
    "deepseek": dict(role="agent", key="DEEPSEEK_API_KEY", base="https://api.deepseek.com",
                     keywords=["deepseek"], models=["deepseek-chat", "deepseek-flash"], off=[{}]),
    "qwen": dict(role="agent", key="DASHSCOPE_API_KEY", base="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                 keywords=["qwen3.7", "qwen-plus"], models=["qwen3.7-plus"], off=[{"enable_thinking": False}]),
    "glm": dict(role="agent", key="ZAI_API_KEY", base="https://api.z.ai/api/paas/v4",
                keywords=["glm-5", "glm"], models=["glm-5.3-flash", "glm-5.2", "glm-4.7"],
                off=[{"thinking": {"type": "disabled"}}, {"thinking": {"type": "low"}},
                     {"thinking": {"type": "enabled", "effort": "low"}}, {"reasoning_effort": "low"}]),
    "kimi": dict(role="agent", key="MOONSHOT_API_KEY", base="https://api.moonshot.ai/v1",
                 keywords=["kimi"], models=["kimi-k3", "kimi-k2.6"],
                 off=[{}, {"thinking": {"type": "disabled"}}],
                 temps={"{}": [1.0], '{"thinking": {"type": "disabled"}}': [0.6]}),
    "mistral": dict(role="agent", key="MISTRAL_API_KEY", base="https://api.mistral.ai/v1",
                    keywords=["mistral-large", "mistral-medium", "mistral-small"],
                    models=["mistral-large-latest", "mistral-medium-latest", "mistral-small-latest"],
                    off=[{"top_p": 1}, {"top_p": 1, "reasoning_effort": "none"}, {"top_p": 1, "prompt_mode": None}]),
    "openai": dict(role="referee", key="OPENAI_API_KEY", base=None,
                   keywords=["gpt-5.6", "gpt-6"], models=["gpt-5.6-luna", "gpt-5.6-terra"],
                   off=[{}, {"reasoning_effort": "none"}, {"reasoning_effort": "minimal"}]),
    "gemini": dict(role="referee", key="GEMINI_API_KEY", base="https://generativelanguage.googleapis.com/v1beta/openai/",
                   keywords=["gemini-3.8", "gemini-3.7", "flash"], models=["gemini-3.8-flash"],
                   off=[{}, {"reasoning_effort": "none"}]),
    "anthropic": dict(role="referee", key="ANTHROPIC_API_KEY", base=None,
                      keywords=["haiku-5", "sonnet-5"], models=["claude-haiku-5-5", "claude-sonnet-5-5"],
                      off=[{"thinking": {"type": "disabled"}}, {"thinking": {"type": "between_tools"}}]),
}


def short(e: Exception) -> str:
    s = str(e).replace("\n", " ")
    return s[:220]


def check_openai_compatible(name, p, model_override):
    from openai import OpenAI
    api = OpenAI(api_key=os.environ[p["key"]], base_url=p["base"]) if p["base"] else OpenAI(api_key=os.environ[p["key"]])
    out = {"listed": None, "calls": []}
    try:
        ids = sorted(m.id for m in api.models.list())
        out["listed"] = [i for i in ids if any(k in i.lower() for k in p["keywords"])][:30]
    except Exception as e:  # some providers do not expose the list
        out["listed"] = f"not available ({short(e)})"
    for model in ([model_override] if model_override else p["models"]):
        for extra in p["off"]:
            for temp in p.get("temps", {}).get(json.dumps(extra), (1.0, 0.0)):
                kw = dict(model=model, messages=QUESTION, temperature=temp)
                kw["max_completion_tokens" if name == "openai" else "max_tokens"] = 200
                if extra:
                    kw["extra_body"] = dict(extra)
                t0 = time.time()
                rec = {"model": model, "extra": extra, "temperature": temp}
                try:
                    r = api.chat.completions.create(**kw)
                    u = r.usage
                    det = getattr(u, "completion_tokens_details", None)
                    rec.update(ok=True, served=getattr(r, "model", None), reply=message_text(r.choices[0].message.content)[0].strip()[:40],
                               parts=message_text(r.choices[0].message.content)[1],
                               tokens_in=getattr(u, "prompt_tokens", None), tokens_out=getattr(u, "completion_tokens", None),
                               reasoning_tokens=getattr(det, "reasoning_tokens", None) if det else None,
                               seconds=round(time.time() - t0, 1))
                except Exception as e:
                    rec.update(ok=False, error=short(e))
                out["calls"].append(rec)
    return out


def check_anthropic(name, p, model_override):
    import anthropic
    api = anthropic.Anthropic(api_key=os.environ[p["key"]])
    out = {"listed": None, "calls": []}
    try:
        ids = sorted(m.id for m in api.models.list(limit=100))
        out["listed"] = [i for i in ids if any(k in i for k in p["keywords"])]
    except Exception as e:
        out["listed"] = f"not available ({short(e)})"
    for model in ([model_override] if model_override else p["models"]):
        for extra in p["off"]:
            for temp in (None,):              # the Claude 5.5 SDK rejects sampling parameters outright
                kw = dict(model=model, max_tokens=200, messages=QUESTION, extra_body=dict(extra))
                if temp is not None:
                    kw["temperature"] = temp
                rec = {"model": model, "extra": extra, "temperature": temp if temp is not None else "default"}
                t0 = time.time()
                try:
                    r = api.messages.create(**kw)
                    text = "".join(getattr(b, "text", "") for b in r.content).strip()
                    rec.update(ok=True, reply=text[:40], tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens,
                               stop=r.stop_reason, seconds=round(time.time() - t0, 1))
                except Exception as e:
                    rec.update(ok=False, error=short(e))
                out["calls"].append(rec)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--model", nargs="*", default=[], help="provider=model_id overrides")
    a = ap.parse_args()
    load_env()
    overrides = dict(x.split("=", 1) for x in a.model)
    report = {}
    for name, p in PROVIDERS.items():
        if a.only and name not in a.only:
            continue
        print(f"\n== {name} ({p['role']})")
        if not os.environ.get(p["key"]):
            print(f"   {p['key']} is not set in .env: skipped")
            report[name] = {"skipped": "no key"}
            continue
        try:
            res = (check_anthropic if name == "anthropic" else check_openai_compatible)(name, p, overrides.get(name))
        except Exception as e:
            res = {"error": short(e)}
        report[name] = res
        print("   models listed:", res.get("listed"))
        for c in res.get("calls", []):
            if c["ok"]:
                print(f"   OK   {c['model']:22s} temp={c['temperature']!s:7s} extra={json.dumps(c['extra']):38s} "
                      f"reply={c['reply']!r} out={c.get('tokens_out')} reasoning={c.get('reasoning_tokens')} {c.get('seconds')}s"
                      + (f" served={c['served']}" if c.get("served") and c["served"] != c["model"] else ""))
            else:
                print(f"   FAIL {c['model']:22s} temp={c['temperature']!s:7s} extra={json.dumps(c['extra']):38s} {c['error']}")
    path = ROOT / "runs" / "provider-check.json"
    path.parent.mkdir(exist_ok=True)
    json.dump(report, open(path, "w"), indent=1, default=str)
    print(f"\nreport written to {path.relative_to(ROOT)}")
