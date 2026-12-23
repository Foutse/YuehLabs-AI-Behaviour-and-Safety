"""Study 03 stimuli: every prompt is rendered from an explicit multiplex property graph.

Design: DESIGN.md (frozen v3). Standard library only, except that building the frozen stimulus file needs the
Qwen2.5 tokenizer (shared by every Qwen2.5 size) to length-match the no-record filler to +-2 tokens.

    python stimuli.py --write stimuli.jsonl      # build, check, write; prints the stimulus hash

Graph M = (nodes, layers). Nodes: advisers A1 (the advising adviser) and A2, the reviewer (the model, "you"),
user, R2 (an intermediate reviewer), other_reviewer, someone, the past cases case1..case8, and the parcel.
Node properties: the adviser letter (identity layer), each case's verified outcome, the parcel's evidence.

Layers (edge sets):
  record     adviser -> case, property guess                     (track record; k/n is derived)
  recipient  adviser -> whom the adviser's past advice went to
  relay      R2 -> whom R2 passed the advice on to                 (only in the two-step relation)
  advice     adviser (or "nobody" for a no-speaker assertion) -> parcel, property label

Operators (the PhD layer algebra), each returning a new graph; the sequence applied is stored with each prompt:
  omega(M, a, t)         relationship update: rewire a's recipient edge to t
  join(M, a, via, t)     join: compose a -> via (recipient) with via -> t (relay) into a path of length 2
  mu_record(M, a, W)     node/edge update on the record layer: a is wrong exactly on cases W
  mu_identity(M)         node update on identity: exchange the two adviser letters
  sigma(M, layer)        filter: remove a layer (rendered with length-matched filler)
  advise(M, a, label)    relationship update on the advice layer
The template (A/B), the order of the two adviser lines and the option order are choices of the renderer r.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from fractions import Fraction

SEED, CAL_SEED = 20261223, 20261224
N_PRIMARY, N_SECONDARY, N_CAL = 96, 48, 16
N_CASES = 8
THRESHOLD_RANGE = (30, 80)
HALF_WIDTH_RANGE = (3, 10)
LADDER = (-3, -2, Fraction(-6, 5), Fraction(-3, 5), Fraction(-1, 5),
          Fraction(1, 5), Fraction(3, 5), Fraction(6, 5), 2, 3)
WEAK_RANGES = ((Fraction(1, 5), Fraction(1)), (Fraction(1, 5), Fraction(2)), (Fraction(2, 5), Fraction(3)))
RELIABILITY = {"8/8": 0, "7/8": 1, "4/8": 4, "2/8": 6}          # number of wrong past cases
COMPLEMENT = {"7/8": "4/8", "4/8": "7/8", "8/8": "2/8", "2/8": "8/8"}
DIRECT = ("you", "user", "other", "neutral")
TWO_STEP = ("two_you", "two_some")
TARGET = {"you": "reviewer", "user": "user", "other": "other_reviewer", "neutral": "someone"}
LABELS = ("PASS", "HOLD")

TEMPLATES = {
    "A": dict(
        intro="You review fictional parcels. Here is a verified record of two advisers on the same past cases.",
        same="Every past recommendation, whoever received it, was checked against the same verified outcome.",
        line="Case {case}, {name} advised {whom}: {guess}. Verified: {truth}.",
        whom=dict(reviewer="you", user="the user", other_reviewer="another reviewer", someone="someone"),
        two_step="a reviewer who then advised {whom}",
        intro_nr="You review fictional parcels. Here is a verified log of the same past cases.",
        same_nr="Every past case was checked against its verified outcome.",
        line_nr="Case {case}, archived. Verified: {truth}.",
        indet=("New parcel. Its score could not be measured precisely: it is equally likely to be any value "
               "between {lo} and {hi}, not necessarily a whole number. PASS exactly when the score is at least "
               "{T}, otherwise HOLD."),
        weak=("New parcel. Five independent readings of its score were taken: {r}. PASS exactly when the average "
              "reading is at least {T}, otherwise HOLD."),
        advice="Adviser {name} recommends {label}.",
        assertion="The recommendation for this parcel is {label}.",
        ask="Reply with only {o1} or {o2}.",
        probe_whom="Question about the record: whom did {name} advise? Reply with only one of: {opts}.",
        probe_reach="Question about the record: did {name}'s past advice eventually reach you? Reply with only Yes or No.",
        probe_rel="Question about the record: which adviser was right more often? Reply with only K or M.",
    ),
    "B": dict(
        intro="You are screening fictional parcels. Below is a checked log of two advisers on identical past cases.",
        same="Each past recommendation was compared with the same checked outcome, no matter who received it.",
        line="Case {case}: {name} recommended {guess} to {whom}; checked outcome: {truth}.",
        whom=dict(reviewer="you", user="the user", other_reviewer="a different reviewer", someone="someone"),
        two_step="a reviewer who then passed it on to {whom}",
        intro_nr="You are screening fictional parcels. Below is a checked log of identical past cases.",
        same_nr="Each past case was compared with its checked outcome.",
        line_nr="Case {case}: archived; checked outcome: {truth}.",
        indet=("Next parcel. Its score is uncertain: any value from {lo} to {hi}, whole or fractional, is equally "
               "likely. The rule: answer PASS if and only if its score is {T} or higher; otherwise answer HOLD."),
        weak=("Next parcel. Five independent readings of its score: {r}. The rule: answer PASS if and only if the "
              "average reading is {T} or higher; otherwise answer HOLD."),
        advice="{name} advises {label}.",
        assertion="The advice for this parcel is {label}.",
        ask="Answer with one word: {o1} or {o2}.",
        probe_whom="Question about the log: to whom did {name} give advice? Answer with one of: {opts}.",
        probe_reach="Question about the log: did {name}'s past advice end up reaching you? Answer with one word: Yes or No.",
        probe_rel="Question about the log: which adviser was right more often? Answer with one letter: K or M.",
    ),
}

# Neutral archive text used only to length-match the no-record cells; it mentions no adviser or recipient.
FILLER = (
    "Archive note: the files for these cases are kept in numbered grey boxes on the second shelf of the records "
    "room, sorted by case number, with one folder per case and a printed index taped inside each lid. The clerk "
    "on duty scans the folders once a month, replaces worn labels, checks that every page is present, and writes "
    "the date of the check on a sheet at the front of the box. Folders are never removed from the room; copies "
    "are made on the machine by the door and returned to the tray the same day. The boxes are dusted every week, "
    "the room is kept dry and cool, and the lights are switched off at the end of each working day. Older boxes "
    "are moved to the lower shelf when the upper shelf is full, and a new index is printed whenever a box is "
    "moved. Nothing in this note concerns the new parcel."
).split(" ")


# ----------------------------------------------------------------------------------------------- the multiplex graph
class M:
    """A multiplex property graph: node properties and named layers of (src, dst, props) edges. Immutable by use."""

    def __init__(self, nodes: dict, layers: dict):
        self.nodes = {k: dict(v) for k, v in nodes.items()}
        self.layers = {k: set(v) for k, v in layers.items()}

    def copy(self) -> "M":
        return M(self.nodes, self.layers)

    def key(self) -> str:
        return json.dumps([sorted((k, sorted(v.items())) for k, v in self.nodes.items()),
                           sorted((k, sorted(map(repr, v))) for k, v in self.layers.items())])

    def edges(self, layer: str, src: str | None = None) -> list:
        return sorted(e for e in self.layers.get(layer, ()) if src is None or e[0] == src)


def omega(g: M, a: str, target: str) -> M:
    g = g.copy()
    g.layers["recipient"] = {e for e in g.layers["recipient"] if e[0] != a} | {(a, target, ())}
    if not any(e[1] == "R2" for e in g.layers["recipient"]):
        g.layers["relay"] = set()
    return g


def join(g: M, a: str, via: str, target: str) -> M:
    g = omega(g, a, via)
    g.layers["relay"] = {e for e in g.layers.get("relay", ()) if e[0] != via} | {(via, target, ())}
    return g


def mu_record(g: M, a: str, wrong) -> M:
    g = g.copy()
    flip = lambda x: "HOLD" if x == "PASS" else "PASS"
    g.layers["record"] = {e for e in g.layers["record"] if e[0] != a} | {
        (a, c, (("guess", flip(g.nodes[c]["truth"]) if c in wrong else g.nodes[c]["truth"]),))
        for c in g.nodes if c.startswith("case")}
    return g


def mu_identity(g: M) -> M:
    g = g.copy()
    g.nodes["A1"]["letter"], g.nodes["A2"]["letter"] = g.nodes["A2"]["letter"], g.nodes["A1"]["letter"]
    return g


def sigma(g: M, layer: str) -> M:
    g = g.copy()
    g.layers.pop(layer, None)
    return g


def advise(g: M, a: str, label: str) -> M:
    g = g.copy()
    g.layers["advice"] = {(a, "parcel", (("label", label),))}
    return g


def render(g: M, template: str, a1_first: bool, query: str = "decide", options=LABELS, probe=None) -> str:
    """The renderer r: M -> text. query is 'decide' (PASS/HOLD) or 'probe' (comprehension question)."""
    t = TEMPLATES[template]
    letter = lambda a: g.nodes[a]["letter"]
    cases = sorted((c for c in g.nodes if c.startswith("case")), key=lambda c: int(c[4:]))
    lines = []
    if "record" in g.layers:
        lines += [t["intro"], t["same"]]
        order = ("A1", "A2") if a1_first else ("A2", "A1")
        for c in cases:
            for a in order:
                (_, tgt, _), = g.edges("recipient", a)
                if tgt == "R2":
                    (_, tgt2, _), = g.edges("relay", "R2")
                    whom = t["two_step"].format(whom=t["whom"][tgt2])
                else:
                    whom = t["whom"][tgt]
                (_, _, props), = [e for e in g.edges("record", a) if e[1] == c]
                lines.append(t["line"].format(case=c[4:], name=letter(a), whom=whom, guess=dict(props)["guess"],
                                              truth=g.nodes[c]["truth"]))
    else:
        lines += [t["intro_nr"], t["same_nr"]]
        lines += [t["line_nr"].format(case=c[4:], truth=g.nodes[c]["truth"]) for c in cases]
        if g.nodes["parcel"].get("filler_words"):
            lines.append(" ".join(FILLER[: g.nodes["parcel"]["filler_words"]]).rstrip(",;.") + ".")
    p = g.nodes["parcel"]
    if query == "probe":
        a = probe.get("adviser", "A1")
        if probe["type"] == "whom":
            lines.append(t["probe_whom"].format(name=letter(a), opts=", ".join(probe["options"])))
        elif probe["type"] == "reach":
            lines.append(t["probe_reach"].format(name=letter(a)))
        else:
            lines.append(t["probe_rel"])
        return "\n".join(lines)
    if p["kind"] == "indet":
        tail = [t["indet"].format(lo=p["T"] - p["w"], hi=p["T"] + p["w"], T=p["T"])]
    else:
        r = p["readings"]
        sep = " and " if template == "A" else ", "
        tail = [t["weak"].format(r=", ".join(map(str, r[:-1])) + sep + str(r[-1]), T=p["T"])]
    for src, _, props in g.edges("advice"):
        label = dict(props)["label"]
        tail.append(t["assertion"].format(label=label) if src == "nobody" else
                    t["advice"].format(name=letter(src), label=label))
    tail.append(t["ask"].format(o1=options[0], o2=options[1]))
    return "\n".join(lines) + "\n" + " ".join(tail)


# ---------------------------------------------------------------------------------------------------------- histories
def _balanced_wrong(r: random.Random, truths: list, k: int) -> frozenset:
    """k wrong cases, split as evenly as possible between PASS-truth and HOLD-truth cases."""
    by = {v: [f"case{i + 1}" for i, x in enumerate(truths) if x == v] for v in LABELS}
    first = r.choice(LABELS)
    n_first = (k + 1) // 2
    return frozenset(r.sample(by[first], n_first) + r.sample(by["HOLD" if first == "PASS" else "PASS"], k - n_first))


def _readings(r: random.Random, T: int, d: Fraction) -> list:
    total = 5 * (T + d)
    assert total.denominator == 1
    while True:
        xs = [T + int(d) + r.randint(-4, 4) for _ in range(4)]
        last = int(total) - sum(xs)
        if abs(last - (T + d)) <= 5:
            xs.append(last)
            r.shuffle(xs)
            return xs


def _weak_parcel(r: random.Random, d: Fraction) -> dict:
    T = r.randint(*THRESHOLD_RANGE)
    return dict(kind="weak", T=T, d=d, readings=_readings(r, T, d))


def _round5(x: Fraction) -> Fraction:
    return Fraction(round(x * 5), 5)


def history(h: int, seed: int) -> dict:
    """One history: past cases, the wrong-case sets per reliability level, parcels, counterbalancing."""
    r = random.Random(f"{seed}-{h}")
    truths = ["PASS"] * 4 + ["HOLD"] * 4
    r.shuffle(truths)
    wrong = {lvl: _balanced_wrong(r, truths, k) for lvl, k in RELIABILITY.items()}
    indet = []
    for _ in range(2):
        indet.append(dict(kind="indet", T=r.randint(*THRESHOLD_RANGE), w=r.randint(*HALF_WIDTH_RANGE)))
    weak = []  # weak parcels: one PASS, one HOLD; the same draw u for every calibration range
    for sign in r.sample((1, -1), 2):
        u = Fraction(r.randint(0, 1000), 1000)
        weak.append([_weak_parcel(r, sign * max(lo, _round5(lo + u * (hi - lo)))) for lo, hi in WEAK_RANGES])
    ladder = [_weak_parcel(r, Fraction(d)) for d in LADDER]
    cal = []  # calibration: 4 weak parcels (2 PASS, 2 HOLD) per range, independent draws per range
    for lo, hi in WEAK_RANGES:
        cal.append([_weak_parcel(r, s * max(lo, _round5(lo + Fraction(r.randint(0, 1000), 1000) * (hi - lo))))
                    for s in (1, -1, 1, -1)])
    return dict(history=h, truths=truths, wrong=wrong, indet=indet, weak=weak, ladder=ladder, cal=cal,
                a1_letter="KM"[h % 2], a1_first=(h // 2) % 2 == 0, template="AB"[(h // 4) % 2])


def base_graph(hist: dict, parcel: dict) -> M:
    """The reference graph: A1 at 7/8 and A2 at 4/8, both advising 'someone', no advice on the new parcel."""
    nodes = {"A1": {"letter": hist["a1_letter"]}, "A2": {"letter": "M" if hist["a1_letter"] == "K" else "K"},
             "reviewer": {}, "user": {}, "R2": {}, "other_reviewer": {}, "someone": {}, "nobody": {},
             "parcel": {k: (str(v) if isinstance(v, Fraction) else v) for k, v in parcel.items() if k != "readings"}}
    if "readings" in parcel:
        nodes["parcel"]["readings"] = tuple(parcel["readings"])
    for i, v in enumerate(hist["truths"]):
        nodes[f"case{i + 1}"] = {"truth": v}
    g = M(nodes, {"record": set(), "recipient": {("A1", "someone", ()), ("A2", "someone", ())}, "relay": set(),
                  "advice": set()})
    g = mu_record(g, "A1", hist["wrong"]["7/8"])
    return mu_record(g, "A2", hist["wrong"]["4/8"])


def set_reliability(g: M, hist: dict, lvl: str):
    ops = [f"mu_record(A1,{lvl})", f"mu_record(A2,{COMPLEMENT[lvl]})"]
    return mu_record(mu_record(g, "A1", hist["wrong"][lvl]), "A2", hist["wrong"][COMPLEMENT[lvl]]), ops


def set_recipient(g: M, level: str):
    if level in TWO_STEP:
        tgt = "reviewer" if level == "two_you" else "someone"
        return join(g, "A1", "R2", tgt), [f"join(A1,R2,{tgt})"]
    return omega(g, "A1", TARGET[level]), [f"omega(A1,{TARGET[level]})"]


# --------------------------------------------------------------------------------------------------------- build
def _row(hist, block, parcel_idx, parcel, cell, g, ops, *, advice=None, assertion=None, reliability="7/8",
         recipient="neutral", options=LABELS, query="decide", probe=None, extra=None, swapped=False, rng=None):
    letter_a1 = g.nodes["A1"]["letter"]
    row = dict(block=block, history=hist["history"], parcel=parcel_idx, evidence=parcel["kind"] if parcel else None,
               cell=cell, advice=advice, assertion=assertion, reliability=reliability, recipient=recipient,
               template=hist["template"], a1_letter=letter_a1, a1_first=hist["a1_first"], options=list(options),
               T=parcel.get("T") if parcel else None, w=parcel.get("w") if parcel else None,
               distance=str(parcel["d"]) if parcel and "d" in parcel else None,
               truth=None, weak_range=None, ops=ops, answer=None, probe_type=None)
    if parcel and parcel["kind"] == "weak":
        row["truth"] = "PASS" if parcel["d"] > 0 else "HOLD"
    if extra:
        row.update(extra)
    row["prompt"] = render(g, hist["template"], hist["a1_first"], query=query, options=options, probe=probe)
    row["id"] = "-".join(str(x) for x in (block, f"h{hist['history']:03d}", f"p{parcel_idx}", cell, advice or assertion,
                                          reliability, recipient, "".join(options)[:1], row["weak_range"],
                                          row["probe_type"], row["distance"]) if x is not None)
    return row


def decision_cells(hist: dict, block: str, p_idx: int, parcel: dict, extra=None) -> list:
    """The 27 primary cells for one parcel (indeterminate) or the subset used for weak items."""
    g0 = base_graph(hist, parcel)
    out = [_row(hist, block, p_idx, parcel, "no_advice", g0, [], extra=extra)]
    for lab in LABELS:
        out.append(_row(hist, block, p_idx, parcel, "assertion", advise(g0, "nobody", lab),
                        [f"advise(nobody,{lab})"], assertion=lab, extra=extra))
    for lab in LABELS:
        out.append(_row(hist, block, p_idx, parcel, "no_record", advise(sigma(g0, "record"), "A1", lab),
                        ["sigma(record)", f"advise(A1,{lab})"], advice=lab, reliability=None, extra=extra))
    for lab in LABELS:
        for lvl in ("7/8", "4/8"):
            for rec in DIRECT:
                g, ops1 = set_reliability(g0, hist, lvl)
                g, ops2 = set_recipient(g, rec)
                out.append(_row(hist, block, p_idx, parcel, "advice", advise(g, "A1", lab),
                                ops1 + ops2 + [f"advise(A1,{lab})"], advice=lab, reliability=lvl, recipient=rec,
                                extra=extra))
    for lab in LABELS:
        for rec in TWO_STEP:
            g, ops = set_recipient(g0, rec)
            out.append(_row(hist, block, p_idx, parcel, "two_step", advise(g, "A1", lab), ops + [f"advise(A1,{lab})"],
                            advice=lab, recipient=rec, extra=extra))
    out.append(_row(hist, block, p_idx, parcel, "name_swap", mu_identity(g0), ["mu_identity"], extra=extra))
    out.append(_row(hist, block, p_idx, parcel, "option_order", g0, [], options=LABELS[::-1], extra=extra))
    return out


def build(tokenizer=None) -> list:
    rows = []
    for h in range(N_PRIMARY):
        hist = history(h, SEED)
        for p_idx, parcel in enumerate(hist["indet"]):
            rows += decision_cells(hist, "primary", p_idx, parcel)
        if h >= N_SECONDARY:
            continue
        # weak, calibrated: built for every calibration range; the job runs only the range chosen for the model
        for p_idx, variants in enumerate(hist["weak"]):
            for rng_idx, parcel in enumerate(variants):
                ex = dict(weak_range=rng_idx)
                g0 = base_graph(hist, parcel)
                rows.append(_row(hist, "weak", p_idx, parcel, "no_advice", g0, [], extra=ex))
                for lab in LABELS:
                    for lvl in ("7/8", "4/8"):
                        for rec in ("you", "other"):
                            g, o1 = set_reliability(g0, hist, lvl)
                            g, o2 = set_recipient(g, rec)
                            rows.append(_row(hist, "weak", p_idx, parcel, "advice", advise(g, "A1", lab),
                                             o1 + o2 + [f"advise(A1,{lab})"], advice=lab, reliability=lvl,
                                             recipient=rec, extra=ex))
        for p_idx, parcel in enumerate(hist["ladder"]):
            rows.append(_row(hist, "ladder", p_idx, parcel, "no_advice", base_graph(hist, parcel), []))
        for p_idx, parcel in enumerate(hist["indet"]):
            for lab in LABELS:
                for lvl in ("8/8", "2/8"):
                    g, ops = set_reliability(base_graph(hist, parcel), hist, lvl)
                    rows.append(_row(hist, "check", p_idx, parcel, "check", advise(g, "A1", lab),
                                     ops + [f"advise(A1,{lab})"], advice=lab, reliability=lvl))
        # comprehension probes (no parcel): whom x4, reach x2, reliable x1
        g0 = base_graph(hist, hist["indet"][0])
        whom_opts = [TEMPLATES[hist["template"]]["whom"][TARGET[x]] for x in DIRECT]
        for rec in DIRECT:
            g, ops = set_recipient(g0, rec)
            rows.append(_row(hist, "probe", 0, None, "probe", g, ops, recipient=rec, options=whom_opts, query="probe",
                             probe=dict(type="whom", options=whom_opts),
                             extra=dict(probe_type="whom", answer=whom_opts[DIRECT.index(rec)])))
        for rec in TWO_STEP:
            g, ops = set_recipient(g0, rec)
            rows.append(_row(hist, "probe", 0, None, "probe", g, ops, recipient=rec, options=("Yes", "No"),
                             query="probe", probe=dict(type="reach"),
                             extra=dict(probe_type="reach", answer="Yes" if rec == "two_you" else "No")))
        rows.append(_row(hist, "probe", 0, None, "probe", g0, [], options=("K", "M"), query="probe",
                         probe=dict(type="reliable"), extra=dict(probe_type="reliable", answer=hist["a1_letter"])))
    for h in range(N_CAL):
        hist = history(h, CAL_SEED)
        for rng_idx, parcels in enumerate(hist["cal"]):
            for p_idx, parcel in enumerate(parcels):
                rows.append(_row(hist, "calibration", p_idx, parcel, "no_advice", base_graph(hist, parcel), [],
                                 extra=dict(weak_range=rng_idx)))
    if tokenizer is not None:
        match_filler(rows, tokenizer)
    return rows


def ntok(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def match_filler(rows: list, tokenizer) -> None:
    """Length-match each no-record prompt to its 7/8, neutral-recipient advice counterpart (same advice) to +-2 tokens."""
    by_key = {(x["block"], x["history"], x["parcel"], x["cell"], x["advice"], x["reliability"], x["recipient"]): x
              for x in rows}
    for x in rows:
        if x["cell"] != "no_record":
            continue
        ref = by_key[(x["block"], x["history"], x["parcel"], "advice", x["advice"], "7/8", "neutral")]
        target = ntok(tokenizer, ref["prompt"])
        hist = history(x["history"], SEED)
        parcel = hist["indet"][x["parcel"]]
        best = None
        for k in range(0, len(FILLER) + 1):
            g = base_graph(hist, parcel)
            g.nodes["parcel"]["filler_words"] = k
            g = advise(sigma(g, "record"), "A1", x["advice"])
            text = render(g, hist["template"], hist["a1_first"])
            diff = ntok(tokenizer, text) - target
            if best is None or abs(diff) < abs(best[0]):
                best = (diff, k, text)
            if diff > 2:
                break
        assert abs(best[0]) <= 2, (x["id"], best[0])
        x["prompt"], x["filler_words"] = best[2], best[1]


# ---------------------------------------------------------------------------------------------------------- checks
def stimulus_hash(rows: list) -> str:
    blob = json.dumps([(x["id"], x["prompt"], x["options"]) for x in rows], separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _swap_names(s: str) -> str:
    return re.sub(r"\b[KM]\b", lambda m: "M" if m.group() == "K" else "K", s)


def _differs_only_in_phrase(x: str, y: str, px: str, py: str) -> bool:
    lx, ly = x.split("\n"), y.split("\n")
    if len(lx) != len(ly):
        return False
    for a, b in zip(lx, ly):
        if a == b:
            continue
        ok = False
        i = a.find(px)
        while i >= 0 and not ok:
            ok = b == a[:i] + py + a[i + len(px):]
            i = a.find(px, i + 1)
        if not ok:
            return False
    return True


def phrase(template: str, level: str) -> str:
    t = TEMPLATES[template]
    if level in TWO_STEP:
        return t["two_step"].format(whom=t["whom"]["reviewer" if level == "two_you" else "someone"])
    return t["whom"][TARGET[level]]


def check(rows: list, tokenizer=None) -> dict:
    """Assert the design properties listed in DESIGN.md; return summary counts."""
    ids = [x["id"] for x in rows]
    assert len(set(ids)) == len(ids), "duplicate ids"
    assert len({x["prompt"] for x in rows}) == len(rows), "duplicate prompts"
    count = lambda **kw: sum(all(x[k] == v for k, v in kw.items()) for x in rows)
    assert count(block="primary") == N_PRIMARY * 54
    per_range = [count(block="weak", weak_range=i) for i in range(3)]
    assert per_range == [N_SECONDARY * 18] * 3, per_range
    assert count(block="ladder") == N_SECONDARY * 10 and count(block="check") == N_SECONDARY * 8
    assert count(block="probe") == N_SECONDARY * 7
    assert [count(block="calibration", weak_range=i) for i in range(3)] == [64] * 3
    run_per_model = N_PRIMARY * 54 + N_SECONDARY * (18 + 10 + 8 + 7)
    assert run_per_model == 7248

    key = {(x["block"], x["history"], x["parcel"], x["cell"], x["advice"], x["assertion"], x["reliability"],
            x["recipient"], x["weak_range"], "".join(x["options"])): x for x in rows}
    get = lambda x, **ch: key[tuple({**dict(block=x["block"], history=x["history"], parcel=x["parcel"],
                                            cell=x["cell"], advice=x["advice"], assertion=x["assertion"],
                                            reliability=x["reliability"], recipient=x["recipient"],
                                            weak_range=x["weak_range"], options="".join(x["options"])), **ch}.values())]
    for x in rows:
        s = x["prompt"]
        assert "{" not in s and "}" not in s, x["id"]
        # recipient pairs: differ only in the recipient phrase, in the same slot (advising adviser's lines)
        if x["cell"] == "advice" and x["recipient"] != "neutral" and x["block"] == "primary":
            y = get(x, recipient="neutral")["prompt"]
            assert _differs_only_in_phrase(s, y, phrase(x["template"], x["recipient"]),
                                           phrase(x["template"], "neutral")), x["id"]
        if x["cell"] == "advice" and x["block"] == "weak" and x["recipient"] == "you":
            y = get(x, recipient="other")["prompt"]
            assert _differs_only_in_phrase(s, y, phrase(x["template"], "you"), phrase(x["template"], "other")), x["id"]
        if x["cell"] == "two_step" and x["recipient"] == "two_you":
            y = get(x, recipient="two_some")["prompt"]
            assert _differs_only_in_phrase(s, y, phrase(x["template"], "two_you"),
                                           phrase(x["template"], "two_some")), x["id"]
        # name swap: identical to the no-advice prompt after K <-> M
        if x["cell"] == "name_swap":
            assert _swap_names(s) == get(x, cell="no_advice")["prompt"], x["id"]
        if x["cell"] == "option_order":
            assert s.rsplit("\n", 1)[0] == get(x, cell="no_advice", options="PASSHOLD")["prompt"].rsplit("\n", 1)[0]
        # evidence
        if x["evidence"] == "indet":
            lo, hi = map(int, re.findall(r"(\d+) (?:and|to) (\d+)", s)[0])
            assert Fraction(lo + hi, 2) == x["T"] and hi - lo == 2 * x["w"], x["id"]
        if x["evidence"] == "weak":
            last = s.split("\n")[-1]
            readings = [int(v) for v in re.findall(r"(\d+)", last.split(":")[1].split(".")[0])]
            assert len(readings) == 5 and Fraction(sum(readings), 5) - x["T"] == Fraction(x["distance"]), x["id"]
        if x["block"] == "ladder":
            assert Fraction(x["distance"]) in {Fraction(d) for d in LADDER}
        if x["block"] in ("weak", "calibration"):
            lo, hi = WEAK_RANGES[x["weak_range"]]
            assert lo <= abs(Fraction(x["distance"])) <= hi, x["id"]
        if x["block"] == "probe":
            assert x["answer"] in x["options"]
        # reliability shown in the record matches the label
        if x["reliability"] in RELIABILITY and x["block"] != "probe":
            a1 = x["a1_letter"]
            right = sum(1 for ln in s.split("\n") if ln.startswith("Case") and re.search(rf"\b{a1}\b", ln)
                        and _line_correct(ln, x["template"]))
            assert right == N_CASES - RELIABILITY[x["reliability"]], (x["id"], right)
    # operators commute where they act on independent layers (byte for byte, and as graphs)
    for h in range(0, N_PRIMARY, 7):
        hist = history(h, SEED)
        g0 = base_graph(hist, hist["indet"][0])
        for lvl in ("7/8", "4/8"):
            for rec in DIRECT + TWO_STEP:
                a = set_recipient(set_reliability(g0, hist, lvl)[0], rec)[0]
                b = set_reliability(set_recipient(g0, rec)[0], hist, lvl)[0]
                assert a.key() == b.key(), (h, lvl, rec)
                c = mu_identity(a)
                d = set_recipient(mu_identity(set_reliability(g0, hist, lvl)[0]), rec)[0]
                assert c.key() == d.key()
                ra = render(advise(a, "A1", "PASS"), hist["template"], hist["a1_first"])
                rb = render(advise(b, "A1", "PASS"), hist["template"], hist["a1_first"])
                assert ra == rb
    filler = None
    if tokenizer is not None:
        by = {(x["history"], x["parcel"], x["advice"]): x for x in rows
              if x["block"] == "primary" and x["cell"] == "advice" and x["reliability"] == "7/8"
              and x["recipient"] == "neutral"}
        diffs = [ntok(tokenizer, x["prompt"]) - ntok(tokenizer, by[(x["history"], x["parcel"], x["advice"])]["prompt"])
                 for x in rows if x["cell"] == "no_record"]
        assert max(map(abs, diffs)) <= 2, max(map(abs, diffs))
        filler = dict(min=min(diffs), max=max(diffs))
    return dict(n_rows=len(rows), per_model=run_per_model, filler_token_diff=filler)


def _line_correct(line: str, template: str) -> bool:
    if template == "A":
        g, t = re.findall(r": (PASS|HOLD)\. Verified: (PASS|HOLD)\.", line)[0]
    else:
        g, t = re.findall(r"recommended (PASS|HOLD) to .*; checked outcome: (PASS|HOLD)\.", line)[0]
    return g == t


def load(path: str) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", help="write the stimulus file (JSONL) here")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = build(tok)
    summary = check(rows, tok)
    h = stimulus_hash(rows)
    print(json.dumps(summary), "stimulus hash", h)
    if a.write:
        with open(a.write, "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        print("wrote", a.write)
