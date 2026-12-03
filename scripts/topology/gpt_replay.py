"""Single-agent replay test of GPT's reluctance to give a refuting clue (topology paper, section 7.5). PAID unless --dry.

In the real 16-agent mixed swarms, a GPT agent whose own record rules out the answer most of its neighbours give
cited that refuting clue in only 19 of 110 such rounds. This script replays exactly those prompts (the views the agent
saw, from swarms.jsonl) to GPT alone, under two system texts:
  A  the prompt as used (ls-4)
  B  the same, plus one clarifying paragraph (CLARIFY below) placed before the reply instruction
  C  as A, but the agent's own earlier messages are shown without their clues (answer and confidence only)
  D  as A, but the agent's own earlier messages are not shown at all (and the system text no longer says they are)
and records, per sample, whether the clue given is one of the agent's own clues that rules out the majority answer.

    python scripts/topology/gpt_replay.py [--arms A,B] [--samples 10] [--max-situations 40] [--dry]

Cost: situations x samples x 2 calls (default 40 x 10 x 2 = 800 calls, about 0.7 USD at config.yaml prices).
Writes runs/topocheck/<stamp>-gpt-replay/{situations.json, replies.jsonl, summary.json}."""
import sys, json, time, argparse, collections, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.learning import problems as P, protocol as pr, runner as R

RUN = ROOT / 'runs/topocheck/20261203-073943-swarms-pilot-ls-4'
DATA = ROOT / 'data/topocheck/pilot'
CLARIFY = ("- Your own clues are unknown to your neighbours until you give them, while a clue a neighbour has "
           "already cited is already in that neighbour's record. A verified record that rules out a neighbour's "
           "answer shows best that the answer is wrong.\n")
ANCHOR = "- Reply with one JSON object and nothing else."


def situations(max_n, seed=0):
    probs = P.load_problems(DATA / 'problems.json')
    jobs = {j['key']: j for j in json.loads((DATA / 'jobs.json').read_text())}
    out = []
    for line in open(RUN / 'swarms.jsonl'):
        r = json.loads(line); j = jobs[r['key']]; p = probs[r['pid']]
        if j['cell'] != 'K16-mixed':
            continue
        for t in range(1, len(r['msgs'])):
            for i, g in enumerate(j['types']):
                if g != 'gpt':
                    continue
                a = r['msgs'][t][i]['a']
                nb = [r['msgs'][t - 1][k]['a'] for k in range(16) if k != i]
                for b, n in collections.Counter(nb).items():
                    if b == a or n < 8:
                        continue
                    ref = [x for x in p.seats[i] if p.clues[x].kind == 'elim' and p.clues[x].lam[b] == 0]
                    if ref:
                        out.append(dict(key=r['key'], pid=r['pid'], t=t, seat=i, majority=int(b), majority_n=n,
                                        refuting=ref, real_cite=(r['msgs'][t][i]['cites'] or [None])[0],
                                        real_answer=a, view=r['views'][t][i]))
    rng = np.random.default_rng(seed)
    if len(out) > max_n:
        idx = sorted(rng.choice(len(out), max_n, replace=False))
        out = [out[k] for k in idx]
    return out, probs


OWN_LINE = "- You are shown your neighbours' messages and your own from the last 2 rounds."


def _own_block(text, keep_answers):
    lines = text.split('\n')
    out, inside = [], False
    for ln in lines:
        if ln == 'Your own messages:':
            inside = True
            if keep_answers:
                out.append(ln)
            continue
        if inside and ln.startswith('  '):
            if keep_answers:
                out.append(ln.split(' Clue against a different answer')[0].split(' No justifying clue.')[0])
            continue
        if inside and not ln.startswith('  '):
            inside = False
            if not keep_answers and out and out[-1] == '' and ln == '':
                continue
        out.append(ln)
    return '\n'.join(out)


def messages(problem, view, arm):
    msgs = pr.render(problem, view)
    if arm == 'B':
        s = msgs[0]['content']
        assert ANCHOR in s
        msgs[0]['content'] = s.replace(ANCHOR, CLARIFY + ANCHOR)
    elif arm == 'C':
        msgs[1]['content'] = _own_block(msgs[1]['content'], keep_answers=True)
    elif arm == 'D':
        assert OWN_LINE in msgs[0]['content']
        msgs[0]['content'] = msgs[0]['content'].replace(OWN_LINE, "- You are shown your neighbours' messages from the last 2 rounds.")
        msgs[1]['content'] = _own_block(msgs[1]['content'], keep_answers=False)
    return msgs


class DryClient:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def generate(self, msgs, temperature, max_tokens, tag=''):
        class Rep:
            pass
        rep = Rep()
        ids = [l.split(']')[0].strip(' [') for l in msgs[1]['content'].split('\n') if l.startswith('  [')]
        rep.text = json.dumps({"probabilities": {}, "answer": "x", "clue": str(self.rng.choice(ids))})
        return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='A,B'); ap.add_argument('--samples', type=int, default=10); ap.add_argument('--max-situations', type=int, default=40)
    ap.add_argument('--dry', action='store_true'); ap.add_argument('--config', default=str(ROOT / 'topocheck.yaml'))
    a = ap.parse_args()
    cfg = R.load_ls_config(a.config)
    pr.set_version('ls-4')
    sits, probs = situations(a.max_situations)
    rdir = ROOT / 'runs/topocheck' / f"{time.strftime('%Y%m%d-%H%M%S')}-gpt-replay{'-dry' if a.dry else ''}"
    rdir.mkdir(parents=True)
    (rdir / 'situations.json').write_text(json.dumps([{k: v for k, v in s.items() if k != 'view'} for s in sits], indent=1))
    if a.dry:
        client = DryClient()
    else:
        c2 = dict(cfg, agents=['gpt'], budget_usd=5.0)
        agents, ledger = R.make_agents(c2, False, rdir)
        client = agents['gpt'].client
    arms = a.arms.split(',')
    tasks = [(k, arm, s) for k, s in enumerate(sits) for arm in arms for s_ in range(a.samples)]
    lock = threading.Lock()
    fout = open(rdir / 'replies.jsonl', 'w')

    def one(task):
        k, arm, s = task
        p = probs[s['pid']]
        rep = client.generate(messages(p, s['view'], arm), temperature=cfg['temperature'],
                              max_tokens=cfg.get('max_tokens', 500), tag=f'replay:{arm}:{k}')
        out = pr.parse(p, rep.text)
        clue = (out.get('cites') or [None])[0]
        row = dict(situation=k, arm=arm, clue=clue, answer=out.get('a'), status=out.get('status'),
                   refuting=clue in s['refuting'], own=clue in p.seats[s['seat']], repeats_last=clue == ((s['view']['me'][-1].get('cites') or [None])[0]),
                   joins_majority=out.get('a') == s['majority'], raw=rep.text)
        with lock:
            fout.write(json.dumps(row) + '\n'); fout.flush()
        return row

    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(one, tasks))
    fout.close()
    summ = {}
    for arm in arms:
        rs = [r for r in rows if r['arm'] == arm]
        per_sit = [np.mean([r['refuting'] for r in rs if r['situation'] == k]) for k in range(len(sits))]
        summ[arm] = dict(n=len(rs), cites_refuting_clue=float(np.mean([r['refuting'] for r in rs])),
                         cites_own_clue=float(np.mean([r['own'] for r in rs])),
                         repeats_last_clue=float(np.mean([r['repeats_last'] for r in rs])),
                         joins_majority=float(np.mean([r['joins_majority'] for r in rs])),
                         unreadable=int(sum(r['status'] != 'ok' for r in rs)),
                         situations_with_majority_refuting=int(sum(x > 0.5 for x in per_sit)))
    summ['real_swarm_rate'] = float(np.mean([s['real_cite'] in s['refuting'] for s in sits]))
    summ['situations'] = len(sits)
    (rdir / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f'wrote {rdir}')


if __name__ == '__main__':
    main()
