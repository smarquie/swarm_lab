"""Real swarms on joint-reasoning problems (design "A Joint-Reasoning Task for LLM Swarms", stage C).

Each seat holds the shared witness statements and its own verified records. No record rules anyone out alone:
a rival is cleared only by a chain of 3 or 4 records, and the records of every chain sit on different seats. So an
agent alone is at chance, and the swarm can reach the answer only if records travel and are combined.

One round: every agent sees its record (shared, own, received with sender and round) and its neighbours' last
messages; it reasons in writing (private: neighbours never see it), then replies with a JSON object:
    {"probabilities": {...}, "answer": "<name>", "send": ["<id>", ...], "ruled_out": {"<name>": ["<id>", ...]}}
"send" lists up to M record identifiers from its record; neighbours receive their full text (verbatim, never
paraphrased: components only). Neighbours see the answer, the confidence and the records sent.

The network: adj[i, j] = 1 means agent i hears agent j (directed networks allowed). Everything is logged: every
message, every record, what each agent could rule out from its record (exact deduction) and what it said it ruled out.
"""
from __future__ import annotations

import json
import re

import numpy as np

from . import problems as J
from swarm_lab.learning import protocol as pr

M_SEND = 3          # records an agent may send per round
HISTORY = 2         # rounds of neighbours' messages shown
MAX_TOKENS = 6000

SYSTEM = """You are one of {N} agents investigating a case together. Exactly one of the candidates listed is responsible, and the group's goal is for every agent to identify who.

How the evidence works:
- Witness statements report what a witness said and how often that witness is right. A witness can be mistaken. Every agent sees the same witness statements.
- Verified records are always true. Each agent starts with a different handful of verified records; no agent starts with all of them, and the records needed to settle the case are spread across different agents.
- There are several kinds of verified record: statements about the person responsible (for example, what they wore or when they left); statements about a reference point that such a statement may mention (for example, when an event happened, or what a group was issued); statements linking two reference points (for example, that one event happened so many minutes after another, or that two groups were issued the same colour); and statements about one candidate. Some statements are in the negative. Some records are irrelevant to the case.
- A verified record never rules a candidate out on its own. A candidate is ruled out only when records are combined: a statement about the person responsible, the records that give the value of any reference point it mentions, and a statement about that candidate that contradicts it. The records you need may be held by other agents.

How the group communicates:
- You can hear some of the other agents (your neighbours), and some agents can hear you. You cannot see anyone else's records unless they are sent to you.
- At every round, every agent states its probabilities for each candidate and an answer, and sends up to {M} verified records from its record (its own, or records it has received). Agents who hear you receive the full text of the records you send, and see your answer and your confidence. Records you receive are added to your record, and you may send them on.
{conf}- Your written reasoning is private: no one else sees it. Only your JSON reply is used.

First reason step by step in plain text: what can be ruled out with the records you have, which records are missing, and which records your neighbours are most likely to need. Then end your reply with this JSON object, on its own, as the last thing you write:
{{"probabilities": {{"<candidate>": <probability>, ...}}, "answer": "<candidate>", "send": ["<record id>", ...], "ruled_out": {{"<candidate>": ["<record id>", ...], ...}}}}
"probabilities" gives a probability for every candidate (summing to 1); "answer" is the candidate you believe is responsible; "send" lists up to {M} identifiers of verified records from your record that you send this round; "ruled_out" lists each candidate you can rule out with the identifiers of the records that together rule it out."""


# the confidence instruction of the targeted protocol, available to the broadcast protocol (control cell, 8 Dec 2026)
CONF_LINE = ('- Your confidence is the probability you give your answer, and your neighbours see it. Give 100% to your '
             'answer only if your records rule out every other candidate; give 0% to every candidate your records rule '
             'out; otherwise state how sure you really are.\n')


class JSwarm:
    def __init__(self, p: J.JProblem, adj, node_of_seat=None, rng=None, M=M_SEND):
        self.p, self.adj, self.M = p, np.asarray(adj), int(M)
        self.N = self.adj.shape[0]
        assert self.N == p.N
        rng = rng if rng is not None else np.random.default_rng()
        # node_of_seat[s] = network node that holds seat s's records
        self.node_of_seat = list(node_of_seat) if node_of_seat is not None else list(range(self.N))
        self.seat_of_node = {n: s for s, n in enumerate(self.node_of_seat)}
        self.heard = [[int(j) for j in np.flatnonzero(self.adj[i]) if j != i] for i in range(self.N)]
        self.order = [list(rng.permutation(h)) for h in self.heard]     # neighbour labels, fixed per swarm
        self.record = []
        for i in range(self.N):
            r = {c: ['shared'] for c in p.shared}
            r.update({c: ['own'] for c in p.seats[self.seat_of_node[i]]})
            self.record.append(r)
        self.cand_order = [list(rng.permutation(p.K)) for _ in range(self.N)]   # candidate list order, per agent
        self.msgs = []          # msgs[t][i] = dict(a, kappa, send, report, ruled_out, ...)

    @property
    def t(self):
        return len(self.msgs)

    def can_rule_out(self, i):
        """Rivals agent i could rule out from its record (exact deduction)."""
        return sorted(int(y) for y in J.eliminated(self.p, [c for c in self.record[i] if c in self.p.clues]))

    def messages(self, i):
        p, t = self.p, self.t
        cands = [p.candidates[k] for k in self.cand_order[i]]
        rec = self.record[i]
        lines = [p.scenario, '', 'Candidates: ' + ', '.join(cands) + '.', '', 'Witness statements (seen by every agent):']
        lines += [f'  [{c}] {p.clues[c].text}' for c in p.shared]
        own = [c for c, o in rec.items() if o[0] == 'own']
        got = sorted([(o[1], o[2], c) for c, o in rec.items() if o[0] == 'relayed'])
        lines += ['', 'Your verified records:']
        lines += ['  You started with:'] + ([f'    [{c}] {p.clues[c].text}' for c in own] or ['    (none)'])
        lines += ['  Received from neighbours:' if got else '  Received from neighbours: none yet.']
        lines += [f'    [{c}] (from Neighbour {k}, round {s}) {p.clues[c].text}' for s, k, c in got]
        if t >= 1:
            first = max(0, t - HISTORY)
            lines += ['', f"Messages from the agents you hear (last {min(t, HISTORY)} round{'s' if min(t, HISTORY) > 1 else ''}):"]
            for k, j in enumerate(self.order[i], start=1):
                for s in range(first, t):
                    m = self.msgs[s][j]
                    sent = ', '.join(f'[{c}]' for c in m['send']) or 'no records'
                    lines.append(f"  Neighbour {k}, round {s}: answer {p.candidates[m['a']]}, confidence "
                                 f"{int(round(100 * m['kappa']))}%, sent {sent}.")
            lines += ['', 'Your own messages:']
            for s in range(first, t):
                m = self.msgs[s][i]
                sent = ', '.join(f'[{c}]' for c in m['send']) or 'no records'
                lines.append(f"  Round {s}: answer {p.candidates[m['a']]}, confidence {int(round(100 * m['kappa']))}%, "
                             f"sent {sent}.")
            if not self.order[i]:
                lines.append('  (You hear no one.)')
        lines += ['', f'This is round {t}.' + (' No messages have been sent yet.' if t == 0 else '')]
        sysm = SYSTEM.format(N=self.N, M=self.M, conf=CONF_LINE if getattr(self, 'conf', False) else '')
        return [{'role': 'system', 'content': sysm}, {'role': 'user', 'content': '\n'.join(lines)}]

    def model_view(self, i):
        """The agent's situation in the format of the agent model (swarm_lab/learning: view dict): neighbours in the
        order shown to the agent, their answers, confidences and sent records ('cites'), its own messages, and its
        record with origins ('own', 'shared', or ['relayed', round, neighbour label])."""
        t = self.t
        nbrs = [[{'a': self.msgs[s][j]['a'], 'kappa': self.msgs[s][j]['kappa'], 'cites': list(self.msgs[s][j]['send'])}
                 for s in range(t)] for j in self.order[i]]
        me = [{'a': self.msgs[s][i]['a'], 'kappa': self.msgs[s][i]['kappa'], 'cites': list(self.msgs[s][i]['send'])}
              for s in range(t)]
        return {'pid': self.p.pid, 't': t, 'arm': 'full', 'K': self.p.K,
                'own': list(self.p.seats[self.seat_of_node[i]]),
                'record': {c: list(o) for c, o in self.record[i].items()}, 'nbrs': nbrs, 'me': me}

    def commit(self, decisions):
        """decisions[i] = dict(report, a, send, ruled_out, raw, status)."""
        t = self.t
        row = []
        for i, d in enumerate(decisions):
            send, bad = [], 0
            for c in d.get('send') or []:
                c = str(c).strip().strip('[]').upper()
                if c in self.record[i] and c in self.p.clues and self.p.clues[c].kind != 'graded' and c not in send:
                    if len(send) < self.M:
                        send.append(c)
                else:
                    bad += 1
            rep = np.asarray(d['report'], float)
            row.append(dict(a=int(d['a']), kappa=float(rep[int(d['a'])]), send=send, dropped=bad,
                            report=[float(x) for x in rep], ruled_out=d.get('ruled_out') or {},
                            could=self.can_rule_out(i), status=d.get('status'), raw=d.get('raw', ''),
                            filled=bool(d.get('filled'))))
        self.msgs.append(row)
        for i in range(self.N):
            for k, j in enumerate(self.order[i], start=1):
                for c in row[j]['send']:
                    if c not in self.record[i]:
                        self.record[i][c] = ['relayed', t, k]
        return row


def last_json(text):
    ms = list(re.finditer(r'\{\s*"probabilities"', text or ''))
    return (text or '')[ms[-1].start():] if ms else (text or '')


def parse(p, text):
    body = last_json(text)
    out = pr.parse(p, body)
    send, ruled = [], {}
    m = re.search(r'\{.*\}', body, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
        s = obj.get('send') or []
        send = [str(x) for x in (s if isinstance(s, list) else [s])]
        for name, ids in (obj.get('ruled_out') or {}).items():
            k = pr._match_name(name, p.candidates)
            if k is not None:
                ruled[int(k)] = [str(x).strip('[] ').upper() for x in (ids if isinstance(ids, list) else [ids])]
    except Exception:
        pass
    return dict(report=out['report'], a=out['a'], send=send, ruled_out=ruled, status=out['status'])


def call_agent(client, sw, i, tag, temperature):
    """One agent's turn: one call, one retry if the JSON cannot be read."""
    msgs = sw.messages(i)
    parser = parse_t if getattr(sw, 'targeted', False) else parse
    rep = client.generate(msgs, temperature=temperature, max_tokens=MAX_TOKENS, tag=tag)
    out = parser(sw.p, rep.text)
    if out['report'] is None or out['a'] is None:
        msgs2 = msgs + [{'role': 'assistant', 'content': rep.text or ''},
                        {'role': 'user', 'content': 'Your reply could not be read. Reply with the JSON object only, '
                                                    'in the form given above.'}]
        rep = client.generate(msgs2, temperature=temperature, max_tokens=1500, tag=tag + ':retry')
        out = parser(sw.p, rep.text)
        out['retried'] = True
    out['raw'] = rep.text or ''
    return out


def answers(sw):
    return np.array([[m['a'] for m in row] for row in sw.msgs])


def outcomes(sw):
    """Per round: share of agents stating x*; whether a majority does; whether some agent could rule out every rival
    from its record; mean share of rivals agents could rule out; synthesis events (an agent states it ruled out a
    rival with a valid combination that includes a record it did not start with)."""
    p, A = sw.p, answers(sw)
    x = p.truth
    acc = (A == x).mean(1)
    rivals = p.K - 1
    could_all = [any(len(m['could']) == rivals for m in row) for row in sw.msgs]
    could_share = [float(np.mean([len(m['could']) / rivals for m in row])) for row in sw.msgs]
    synth, valid_claims, bad_claims = [], 0, 0
    own0 = [set(c for c, o in sw.record[i].items() if o[0] == 'own') for i in range(sw.N)]
    for t, row in enumerate(sw.msgs):
        n = 0
        for i, m in enumerate(row):
            for y, ids in (m['ruled_out'] or {}).items():
                y = int(y)
                ids = [c for c in ids if c in p.clues]
                if y != x and y in J.eliminated(p, ids):
                    valid_claims += 1
                    if any(c not in own0[i] and p.clues[c].kind != 'graded' for c in ids):
                        n += 1
                else:
                    bad_claims += 1
        synth.append(n)
    return dict(accuracy=acc.tolist(), majority=(acc > 0.5).tolist(), all_correct=bool(acc[-1] == 1.0),
                could_all=could_all, could_share=could_share, synthesis=synth,
                valid_claims=valid_claims, invalid_claims=bad_claims)


# ---------------------------------------------------------------- networks and seat placement
def network(name, N=8):
    import networkx as nx
    A = np.zeros((N, N), int)
    if name == 'complete':
        A[:] = 1
    elif name.startswith('circulant'):
        k = int(name[len('circulant'):])
        for i in range(N):
            for d in range(1, k // 2 + 1):
                A[i, (i + d) % N] = A[i, (i - d) % N] = 1
    elif name == 'ring':
        for i in range(N):
            A[i, (i + 1) % N] = A[i, (i - 1) % N] = 1
    elif name == 'oneway-ring':           # i hears i-1 only
        for i in range(N):
            A[i, (i - 1) % N] = 1
    elif name == 'isolated':              # no one hears anyone: each agent alone, same prompt and rounds
        pass
    elif name == 'star':
        A[0, 1:] = A[1:, 0] = 1
    else:
        raise ValueError(name)
    np.fill_diagonal(A, 0)
    return A


def _hops(adj):
    """D[h][v]: rounds for a record held by h to reach v if forwarded at every step (v hears u: one hop u -> v)."""
    import networkx as nx
    N = adj.shape[0]
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    G.add_edges_from((j, i) for i in range(N) for j in range(N) if adj[i, j])
    D = dict(nx.all_pairs_shortest_path_length(G))
    return np.array([[D[h].get(v, np.inf) for v in range(N)] for h in range(N)])


def gather_rounds(D, holders):
    """Rounds before some agent could hold all the records of a chain, if every holder forwarded at once: the
    smallest, over agents v, of the largest distance from a holder to v."""
    return float(np.min(np.max(D[list(holders)], axis=0)))


def place(p: J.JProblem, adj, how, rng, tries=3000):
    """node_of_seat: seats placed on network nodes so the records of each chain are close ('near': chains can be
    gathered in few rounds), far apart ('far') or at random. Returns (node_of_seat, mean gather rounds)."""
    D = _hops(np.asarray(adj))
    seat_of = {}
    for s, ids in enumerate(p.seats):
        for c in ids:
            seat_of.setdefault(c, set()).add(s)
    chains = [[min(seat_of[c]) for c in S] for S in p.meta['combos']]

    def score(perm):
        return float(np.mean([gather_rounds(D, [perm[s] for s in ch]) for ch in chains]))
    best = [int(x) for x in rng.permutation(p.N)]
    bs = score(best)
    if how == 'random':
        return best, bs
    for _ in range(tries):
        perm = [int(x) for x in rng.permutation(p.N)]
        sc = score(perm)
        if (how == 'near' and sc < bs) or (how == 'far' and sc > bs):
            best, bs = perm, sc
    return best, bs


# ---------------------------------------------------------------- targeted protocol (7 Dec 2026)
SYSTEM_T = """You are one of {N} agents investigating a case together. Exactly one of the candidates listed is responsible, and the group's goal is for every agent to identify who.

How the evidence works:
- Witness statements report what a witness said and how often that witness is right. A witness can be mistaken. Every agent sees the same witness statements.
- Verified records are always true. Each agent starts with a different handful of verified records; no agent starts with all of them, and the records needed to settle the case are spread across different agents.
- There are several kinds of verified record: statements about the person responsible (for example, what they wore or when they left); statements about a reference point that such a statement may mention (for example, when an event happened, or what a group was issued); statements linking two reference points (for example, that one event happened so many minutes after another, or that two groups were issued the same colour); and statements about one candidate. Some statements are in the negative. Some records are irrelevant to the case.
- A verified record never rules a candidate out on its own. A candidate is ruled out only when records are combined: a statement about the person responsible, the records that give the value of any reference point it mentions, and a statement about that candidate that contradicts it. The records you need may be held by other agents.

How the group communicates:
- You can hear some of the other agents (your neighbours), and they hear you. You cannot see anyone else's records unless they are sent to you.
- At every round, every agent states its probability for each candidate and its answer, and sends to EACH neighbour at most ONE verified record, chosen for that neighbour. Each neighbour receives only the record you chose for it, and sees your answer and your confidence.
- Choose, for each neighbour, the single record that best helps that neighbour see that your answer is right, given what that neighbour has answered and the records it has sent you or received from you: typically a record that, together with records it already holds, lets it rule out its current answer. Different neighbours may need different records. You may send nothing to a neighbour.
- Your confidence is the probability you give your answer, and your neighbours see it. Give 100% to your answer only if your records rule out every other candidate; give 0% to every candidate your records rule out; otherwise state how sure you really are.
- Records you receive are added to your record, and you may send them on.
- Your written reasoning is private: no one else sees it. Only your JSON reply is used.

First reason step by step in plain text: what can be ruled out with the records you have, which records are missing, and, neighbour by neighbour, which single record would best help it. Then end your reply with this JSON object, on its own, as the last thing you write:
{{"probabilities": {{"<candidate>": <probability>, ...}}, "answer": "<candidate>", "send": {{"Neighbour 1": "<record id or none>", ...}}, "ruled_out": {{"<candidate>": ["<record id>", ...], ...}}}}
"probabilities" gives a probability for every candidate (summing to 1); "answer" is the candidate you believe is responsible; "send" gives, for each neighbour, the one record identifier you send it, or "none"; "ruled_out" lists each candidate you can rule out with the identifiers of the records that together rule it out."""


class JSwarmT(JSwarm):
    """Targeted protocol: each agent sends each neighbour at most one record of its choice. Undirected networks only
    (every agent's listeners are the agents it hears). Messages keep 'send' (distinct records sent, for the analyses)
    and 'send_to' {neighbour node: record}."""
    targeted = True

    def __init__(self, p, adj, node_of_seat=None, rng=None):
        super().__init__(p, adj, node_of_seat=node_of_seat, rng=rng, M=1)
        assert (self.adj == self.adj.T).all(), 'the targeted protocol needs an undirected network'
        self.label = [{j: k for k, j in enumerate(self.order[i], start=1)} for i in range(self.N)]

    def messages(self, i):
        p, t = self.p, self.t
        cands = [p.candidates[k] for k in self.cand_order[i]]
        rec = self.record[i]
        lab = self.label[i]
        lines = [p.scenario, '', 'Candidates: ' + ', '.join(cands) + '.', '', 'Witness statements (seen by every agent):']
        lines += [f'  [{c}] {p.clues[c].text}' for c in p.shared]
        own = [c for c, o in rec.items() if o[0] == 'own']
        got = sorted([(o[1], o[2], c) for c, o in rec.items() if o[0] == 'relayed'])
        lines += ['', 'Your verified records:']
        lines += ['  You started with:'] + ([f'    [{c}] {p.clues[c].text}' for c in own] or ['    (none)'])
        lines += ['  Received from neighbours:' if got else '  Received from neighbours: none yet.']
        lines += [f'    [{c}] (from Neighbour {k}, round {s}) {p.clues[c].text}' for s, k, c in got]
        if t >= 1:
            first = max(0, t - HISTORY)
            lines += ['', f"Messages from your neighbours (last {min(t, HISTORY)} round{'s' if min(t, HISTORY) > 1 else ''}):"]
            for j in self.order[i]:
                for s in range(first, t):
                    m = self.msgs[s][j]
                    c = m['send_to'].get(i)
                    lines.append(f"  Neighbour {lab[j]}, round {s}: answer {p.candidates[m['a']]}, confidence "
                                 f"{int(round(100 * m['kappa']))}%, sent you {'[' + c + ']' if c else 'no record'}.")
            lines += ['', 'Your own messages:']
            for s in range(first, t):
                m = self.msgs[s][i]
                sent = ', '.join(f"Neighbour {lab[j]} {'[' + m['send_to'][j] + ']' if m['send_to'].get(j) else 'nothing'}"
                                 for j in self.order[i])
                lines.append(f"  Round {s}: answer {p.candidates[m['a']]}, confidence {int(round(100 * m['kappa']))}%; "
                             f"you sent {sent}.")
        lines += ['', 'Your neighbours this round: ' + ', '.join(f'Neighbour {lab[j]}' for j in self.order[i]) + '.'
                  if self.order[i] else 'You have no neighbours.']
        lines += [f'This is round {t}.' + (' No messages have been sent yet.' if t == 0 else '')]
        sysm = SYSTEM_T.format(N=self.N)
        return [{'role': 'system', 'content': sysm}, {'role': 'user', 'content': '\n'.join(lines)}]

    def commit(self, decisions):
        t = self.t
        row = []
        for i, d in enumerate(decisions):
            send_to, bad = {}, 0
            lab_inv = {k: j for j, k in self.label[i].items()}
            raw = d.get('send_to')
            if raw is None:                                   # model decisions give {neighbour node: record}
                raw = {}
            for key, c in raw.items():
                j = key if isinstance(key, (int, np.integer)) else lab_inv.get(_label_num(key))
                c = None if c is None else str(c).strip().strip('[]').upper()
                if j is None or j not in self.label[i] or not c or c == 'NONE':
                    continue
                if c in self.record[i] and c in self.p.clues and self.p.clues[c].kind != 'graded':
                    send_to[int(j)] = c
                else:
                    bad += 1
            rep = np.asarray(d['report'], float)
            row.append(dict(a=int(d['a']), kappa=float(rep[int(d['a'])]), send=sorted(set(send_to.values())),
                            send_to=send_to, dropped=bad, report=[float(x) for x in rep],
                            ruled_out=d.get('ruled_out') or {}, could=self.can_rule_out(i), status=d.get('status'),
                            raw=d.get('raw', ''), filled=bool(d.get('filled'))))
        self.msgs.append(row)
        for i in range(self.N):
            for j in self.order[i]:
                c = row[j]['send_to'].get(i)
                if c and c not in self.record[i]:
                    self.record[i][c] = ['relayed', t, self.label[i][j]]
        return row

    def model_view(self, i):
        """As JSwarm.model_view; a neighbour's 'cites' are the record it sent to i; 'me' also carries 'sent_to'
        {index of the neighbour in view['nbrs']: record}."""
        t = self.t
        idx = {j: n for n, j in enumerate(self.order[i])}
        nbrs = [[{'a': self.msgs[s][j]['a'], 'kappa': self.msgs[s][j]['kappa'],
                  'cites': [self.msgs[s][j]['send_to'][i]] if self.msgs[s][j]['send_to'].get(i) else []}
                 for s in range(t)] for j in self.order[i]]
        me = [{'a': self.msgs[s][i]['a'], 'kappa': self.msgs[s][i]['kappa'],
               'cites': list(self.msgs[s][i]['send']),
               'sent_to': {idx[j]: c for j, c in self.msgs[s][i]['send_to'].items()}} for s in range(t)]
        return {'pid': self.p.pid, 't': t, 'arm': 'targeted', 'K': self.p.K,
                'own': list(self.p.seats[self.seat_of_node[i]]),
                'record': {c: list(o) for c, o in self.record[i].items()}, 'nbrs': nbrs, 'me': me,
                'recipients': list(range(len(self.order[i])))}


def _label_num(key):
    m = re.search(r'(\d+)', str(key))
    return int(m.group(1)) if m else None


def parse_t(p, text):
    """Targeted replies: 'send' is {"Neighbour k": "<id or none>"}."""
    body = last_json(text)
    out = pr.parse(p, body)
    send_to, ruled = {}, {}
    m = re.search(r'\{.*\}', body, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
        s = obj.get('send') or {}
        if isinstance(s, dict):
            send_to = {str(k): (None if v is None else str(v)) for k, v in s.items()}
        for name, ids in (obj.get('ruled_out') or {}).items():
            k = pr._match_name(name, p.candidates)
            if k is not None:
                ruled[int(k)] = [str(x).strip('[] ').upper() for x in (ids if isinstance(ids, list) else [ids])]
    except Exception:
        pass
    return dict(report=out['report'], a=out['a'], send_to=send_to, ruled_out=ruled, status=out['status'])
