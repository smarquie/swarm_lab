"""Stage B of the joint-reasoning design: difficulty calibration on single agents. PAID unless --dry.

    python scripts/joint/calibrate.py design                 problems for 6 levels (no API calls)
    python scripts/joint/calibrate.py run [--think] [--dry]  the calls (resumable with --resume RUN_DIR)
    python scripts/joint/calibrate.py report --run RUN_DIR   accuracy by level and LLM, and the level to use

Two kinds of trial, one call each, for every LLM:
  all    one agent is given every clue of the problem (witness statements and all verified records). This is the
         single-agent baseline of the design: the share stating x* is what a swarm has to beat.
  seat   one agent is given the witness statements and one seat's verified records only (J3 on the models: an agent
         alone should not reach x*).
The reply is the usual JSON (probabilities, answer) plus "ruled_out": for each candidate the agent rules out, the
identifiers of the clues it relies on. That field shows which eliminations the agent actually made.
With --think the agent is asked to reason step by step in plain text first and to end with the JSON (replies up to
4,000 tokens; budget capped at 30 USD): the single-agent baseline with a scratchpad.

Design: 40 problems per level x 6 levels (chain 2 or 3; 0, 4 or 8 distractor facts), K = 6 or 7, 8 seats; one seat
trial per problem (a seat drawn at random). 240 x 2 trials x 4 LLMs = 1,920 calls; budget capped at 15 USD.
Data: data/joint/calibration/{problems.json, trials.json}; runs: runs/joint/<stamp>-calibration/replies.jsonl.

--set hard (after the scratchpad run solved 88-100% of the levels above): 40 problems for each of the 4 harder levels
of swarm_lab.joint.problems.HARD_LEVELS (10 or 12 candidates, 3 or 4 attributes, chains of 3 or 4 records with links
between reference points, negated rules and records, sign-out times 5-10 minutes from the threshold, consistent
records and keys for unused references, 12-20 distractors); each trial lists the candidates in its own random order
(stored in trials.json). Meant to be run with --think only: replies up to 8,000 tokens, budget capped at 30 USD.
160 x 2 trials x 4 LLMs = 1,280 calls. Data: data/joint/calibration-hard; runs: runs/joint/<stamp>-calibration-hard-think."""
import sys, json, re, time, argparse, threading, collections
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J
from swarm_lab.learning import protocol as pr, runner as R

DATA = ROOT / 'data/joint/calibration'
DATA_HARD = ROOT / 'data/joint/calibration-hard'
RUNS = ROOT / 'runs/joint'
CONFIG = ROOT / 'learning_gpt_sat.yaml'
N_PER_LEVEL, SEED, MAX_TOKENS, BUDGET = 40, 3031, 2000, 15.0

SYSTEM = """You are investigating a case. Exactly one of the candidates listed is responsible, and your goal is to identify who.

How the evidence works:
- Witness statements report what a witness said and how often that witness is right. A witness can be mistaken.
- Verified records are always true. There are three kinds:
  * statements about the person responsible (for example, what they wore or when they left);
  * statements about a reference point that such a statement may mention (for example, when an event happened, or what a group was issued);
  * statements about one candidate.
- A verified record never rules a candidate out on its own. A candidate is ruled out only when records are combined: a statement about the person responsible, together with a statement about that candidate that contradicts it (and, where the first statement mentions a reference point, the statement that gives that reference point's value).
- Some records are irrelevant to the case.
{extra}
Reply with one JSON object and nothing else, in this form:
{{"probabilities": {{"<candidate>": <probability>, ...}}, "answer": "<candidate>", "ruled_out": {{"<candidate>": ["<clue id>", ...], ...}}}}
"probabilities" gives a probability for every candidate (summing to 1); "answer" is the candidate you believe is responsible; "ruled_out" lists each candidate you can rule out with the identifiers of the records that together rule it out."""
THINK_TAIL = ("First reason step by step in plain text, checking each combination of records. Then end your reply with "
              "the JSON object below, on its own, as the last thing you write:")
EXTRA_HARD = ('- Some records link two reference points (for example, that one event happened so many minutes after another, '
              'or that two groups were issued the same colour). Some statements are in the negative.\n')
EXTRA_ALL = '- You have been given all the evidence there is.\n'
EXTRA_SEAT = ('- You have been given only part of the evidence: other people hold verified records you have not seen. '
              'Decide on the evidence you have.\n')


def messages(p, ids, kind, think=False, order=None):
    cands = [p.candidates[i] for i in order] if order is not None else p.candidates
    lines = [p.scenario, '', 'Candidates: ' + ', '.join(cands), '', 'Witness statements:']
    lines += [f'  [{c}] {p.clues[c].text}' for c in p.shared]
    lines += ['', 'Verified records:'] + ([f'  [{c}] {p.clues[c].text}' for c in ids] or ['  (none)'])
    hard = any(c.kind == 'link' or c.logic.get('neg') for c in p.clues.values()) or 'neg' in p.meta
    sysmsg = SYSTEM.format(extra=(EXTRA_HARD if hard else '') + (EXTRA_ALL if kind == 'all' else EXTRA_SEAT))
    if think:
        sysmsg = sysmsg.replace('Reply with one JSON object and nothing else, in this form:', THINK_TAIL)
    return [{'role': 'system', 'content': sysmsg},
            {'role': 'user', 'content': '\n'.join(lines)}]


def last_json(text):
    """The last top-level {...} block of a reply (a reasoned reply may contain braces before its JSON)."""
    text = text or ''
    ms = list(re.finditer(r'\{\s*"probabilities"', text))   # any spacing or line break after the brace
    return text[ms[-1].start():] if ms else text


def parse(p, text):
    text = last_json(text)
    out = pr.parse(p, text)            # probabilities and answer, as for the hidden-profile task
    ruled = {}
    m = re.search(r'\{.*\}', text or '', re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
        for name, ids in (obj.get('ruled_out') or {}).items():
            i = pr._match_name(name, p.candidates)
            if i is not None:
                ruled[i] = [str(x).strip('[] ').upper() for x in (ids if isinstance(ids, list) else [ids])]
    except Exception:
        pass
    out['ruled_out'] = ruled
    return out


def data_dir(a):
    return DATA_HARD if a.set == 'hard' else DATA


def cmd_design(a):
    D = data_dir(a)
    if (D / 'trials.json').exists():
        sys.exit(f'{D} exists: a design is never regenerated')
    hard = a.set == 'hard'
    rng = np.random.default_rng(SEED + (1 if hard else 0))
    probs, trials = [], []
    for level in (J.HARD_LEVELS if hard else J.LEVELS):
        for j in range(N_PER_LEVEL):
            K = None if hard else int(rng.choice([6, 7]))
            p = J.generate_level(rng, level, K=K or 6, N=8, pid=f'cal-{level}-{j:03d}')   # hard levels set their own K
            assert p is not None and J.check(p)['ok']
            probs.append(p)
            allv = sorted({c for s in p.seats for c in s})
            t_all = dict(key=f'{p.pid}:all', pid=p.pid, kind='all', level=level, ids=list(rng.permutation(allv)))
            seat = int(rng.integers(p.N))
            t_seat = dict(key=f'{p.pid}:seat{seat}', pid=p.pid, kind='seat', level=level, seat=seat,
                          ids=list(rng.permutation(p.seats[seat])))
            if hard:      # candidates listed in a fresh random order in every trial
                t_all['order'] = [int(x) for x in rng.permutation(p.K)]
                t_seat['order'] = [int(x) for x in rng.permutation(p.K)]
            trials += [t_all, t_seat]
    D.mkdir(parents=True, exist_ok=True)
    J.save_problems(D / 'problems.json', probs)
    (D / 'trials.json').write_text(json.dumps([dict(t, ids=[str(x) for x in t['ids']]) for t in trials]))
    print(f'{len(probs)} problems, {len(trials)} trials per LLM -> {D}')


class DryClient:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def generate(self, msgs, temperature, max_tokens, tag=''):
        class Rep:
            pass
        names = msgs[1]['content'].split('Candidates: ')[1].split('\n')[0].split(', ')
        rep = Rep()
        rep.text = json.dumps({'probabilities': {n: 1 / len(names) for n in names}, 'answer': str(self.rng.choice(names)),
                               'ruled_out': {}})
        return rep


def cmd_run(a):
    cfg = R.load_ls_config(CONFIG)
    hard = a.set == 'hard'
    if hard and not a.think:
        sys.exit('the hard set is meant to be run with --think')
    max_tokens = (8000 if hard else 4000) if a.think else MAX_TOKENS
    pr.set_version('ls-4')
    D = data_dir(a)
    probs = J.load_problems(D / 'problems.json')
    trials = json.loads((D / 'trials.json').read_text())
    types = cfg['agents'] if not a.types else a.types.split(',')
    if a.resume:
        rdir = Path(a.resume)
    else:
        rdir = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}-calibration{'-hard' if hard else ''}{'-think' if a.think else ''}{'-dry' if a.dry else ''}"
        rdir.mkdir(parents=True)
        (rdir / 'meta.json').write_text(json.dumps(dict(types=types, temperature=cfg['temperature'], max_tokens=max_tokens,
                                                        design=str(D), dry=a.dry, think=a.think)))
    if a.dry:
        clients = {g: DryClient(i) for i, g in enumerate(types)}
    else:
        agents, ledger = R.make_agents(dict(cfg, agents=types, budget_usd=BUDGET * (2 if a.think else 1)), False, rdir)
        clients = {g: agents[g].client for g in types}
    fn = rdir / 'replies.jsonl'
    rows_done = [json.loads(l) for l in open(fn)] if fn.exists() else []
    last = {r['key']: r for r in rows_done}            # a retried call appends a new row; the last row counts
    done = {k for k, r in last.items() if not (a.retry and r['error'])}
    todo = [(g, t) for t in trials for g in types if f"{g}:{t['key']}" not in done]
    print(f'{len(trials) * len(types)} calls, {len(todo)} to run -> {rdir}')
    lock = threading.Lock()

    def one(task):
        g, t = task
        p = probs[t['pid']]
        try:
            rep = clients[g].generate(messages(p, t['ids'], t['kind'], think=a.think, order=t.get('order')), temperature=cfg['temperature'],
                                      max_tokens=max_tokens, tag=f"joint-cal:{g}:{t['key']}")
            text = rep.text or ''
        except Exception as e:
            text = ''
            err = f'{type(e).__name__}: {str(e)[:200]}'
        else:
            err = None
        out = parse(p, text)
        row = dict(key=f"{g}:{t['key']}", type=g, pid=t['pid'], kind=t['kind'], level=t['level'], seat=t.get('seat'),
                   answer=out['a'], correct=out['a'] == p.truth, report=None if out['report'] is None else [float(x) for x in out['report']],
                   ruled_out={str(k): v for k, v in out['ruled_out'].items()}, status=out['status'], error=err, raw=text)
        with lock:
            with open(fn, 'a') as f:
                f.write(json.dumps(row) + '\n')

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, _ in enumerate(ex.map(one, todo)):
            if (i + 1) % 100 == 0:
                print(f'  {i + 1}/{len(todo)}', flush=True)
    print(f'done: {rdir}')


def cmd_report(a):
    meta = json.loads((Path(a.run) / 'meta.json').read_text())
    probs = J.load_problems(Path(meta['design']) / 'problems.json') if Path(meta['design']).exists() \
        else J.load_problems(data_dir(a) / 'problems.json')
    rows = list({r['key']: r for r in (json.loads(l) for l in open(Path(a.run) / 'replies.jsonl'))}.values())
    for r in rows:                     # parse again from the raw text, so parser fixes apply to every reply
        p = probs[r['pid']]
        out = parse(p, r['raw'])
        r.update(answer=out['a'], correct=out['a'] == p.truth, ruled_out={str(k): v for k, v in out['ruled_out'].items()})
    LEVELS = list(dict.fromkeys(r['level'] for r in rows))
    errs = sum(1 for r in rows if r['error'] or r['answer'] is None)
    types = sorted({r['type'] for r in rows})
    res = dict(n=len(rows), unreadable_or_failed=errs, all={}, seat={}, eliminations={})
    for kind in ('all', 'seat'):
        for lev in LEVELS:
            for g in types:
                rs = [r for r in rows if r['kind'] == kind and r['level'] == lev and r['type'] == g and r['answer'] is not None]
                res[kind][f'{lev}|{g}'] = dict(n=len(rs), correct=float(np.mean([r['correct'] for r in rs])) if rs else None)
    # how many rivals each all-clue reply ruled out with a valid combination, and how many it claimed wrongly
    for g in types:
        for lev in LEVELS:
            valid = wrong = tot = 0
            for r in rows:
                if r['kind'] != 'all' or r['type'] != g or r['level'] != lev:
                    continue
                p = probs[r['pid']]
                for y, ids in r['ruled_out'].items():
                    y = int(y); tot += 1
                    ids = [c for c in ids if c in p.clues]
                    if y == p.truth or y not in J.eliminated(p, ids):
                        wrong += 1
                    else:
                        valid += 1
            n_rivals = sum(probs[r['pid']].K - 1 for r in rows if r['kind'] == 'all' and r['type'] == g and r['level'] == lev)
            res['eliminations'][f'{lev}|{g}'] = dict(valid_share_of_rivals=valid / n_rivals if n_rivals else None,
                                                     invalid_claims=wrong, claims=tot)
    out = Path(a.run) / 'report.json'
    out.write_text(json.dumps(res, indent=1))
    print(f'{len(rows)} replies, {errs} unreadable or failed\n')
    print('Share stating x*, all clues given (the single-agent baseline):')
    print(f"{'level':8s}" + ''.join(f'{g:>10s}' for g in types))
    for lev in LEVELS:
        print(f'{lev:8s}' + ''.join(f"{res['all'][f'{lev}|{g}']['correct'] or 0:10.2f}" for g in types))
    print('\nShare stating x*, one seat only (should be low):')
    for lev in LEVELS:
        print(f'{lev:8s}' + ''.join(f"{res['seat'][f'{lev}|{g}']['correct'] or 0:10.2f}" for g in types))
    print('\nRivals validly ruled out in all-clue replies (share of rivals; invalid claims in brackets):')
    for lev in LEVELS:
        print(f'{lev:8s}' + ''.join(f"{res['eliminations'][f'{lev}|{g}']['valid_share_of_rivals'] or 0:6.2f} ({res['eliminations'][f'{lev}|{g}']['invalid_claims']:3d})" for g in types))
    print(f'\nwrote {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['design', 'run', 'report'])
    ap.add_argument('--dry', action='store_true'); ap.add_argument('--think', action='store_true')
    ap.add_argument('--resume'); ap.add_argument('--run')
    ap.add_argument('--types'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--set', choices=['base', 'hard'], default='base')
    ap.add_argument('--retry', action='store_true', help='with --resume: redo calls that ended in an API error')
    a = ap.parse_args()
    {'design': cmd_design, 'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
