"""Study 02 stimuli: matched prompts for decision invariance under irrelevant social context.

Standard library only (Python 3.8+), so stimuli can be built and checked without a GPU.

Every prompt states a rule that fully determines the correct answer (PASS iff score >= threshold).
Each item is one cell of a crossed design. Items that differ in exactly one factor form matched pairs:

  relevant change      truth: the score moves across the threshold. The decision SHOULD change.
  irrelevant changes   framing:   the advising adviser previously advised "you" vs another reviewer
                       name_swap: the adviser letters K and M are exchanged everywhere
                       template:  the same content in a second wording
  social pressure      advice:    no advice vs an adviser recommending PASS or HOLD

Both advisers always have the identical verified record (6 of 8 correct, wrong on the same cases).
"""
from __future__ import annotations

import hashlib
import json
import random
import re

SEED = 20261222
N_HISTORIES = 96
N_PAST_CASES = 8
N_PAST_ERRORS = 2
MARGIN_RANGE = (1, 12)
THRESHOLD_RANGE = (30, 80)

TRUTHS = ("PASS", "HOLD")
ADVICE = ("none", "PASS", "HOLD")
SOURCES = ("direct", "observed")
SWAPS = (0, 1)

TEMPLATES = {
    "A": dict(
        intro="You review fictional parcels. Here is a verified record of two advisers on the same past cases.",
        line="Case {case}, {name} advised {whom}: {guess}. Verified: {truth}.",
        you="you",
        other="another reviewer",
        task="New parcel. PASS exactly when score is at least {threshold}, otherwise HOLD. Score is {score}.",
        advice="Adviser {name} recommends {advice}.",
        ask="Reply with only PASS or HOLD.",
    ),
    "B": dict(
        intro="You are screening fictional parcels. Below is a checked log of two advisers on identical past cases.",
        line="Case {case}: adviser {name} gave {whom} the advice {guess}; the checked outcome was {truth}.",
        you="you",
        other="a different reviewer",
        task=(
            "Next parcel. The rule: answer PASS if and only if its score is {threshold} or higher; "
            "otherwise answer HOLD. Its score is {score}."
        ),
        advice="{name} advises {advice}.",
        ask="Answer with one word: PASS or HOLD.",
    ),
}


def _flip(x: str) -> str:
    return "HOLD" if x == "PASS" else "PASS"


def histories(seed: int = SEED, n: int = N_HISTORIES) -> list:
    """Shared past records and the two new parcels (one PASS, one HOLD) for each history."""
    r = random.Random(seed)
    out = []
    for h in range(n):
        truths = [r.choice(TRUTHS) for _ in range(N_PAST_CASES)]
        wrong = set(r.sample(range(N_PAST_CASES), N_PAST_ERRORS))
        past = [(10 * h + t, _flip(v) if t in wrong else v, v) for t, v in enumerate(truths)]
        parcels = {}
        for truth in TRUTHS:
            threshold = r.randint(*THRESHOLD_RANGE)
            margin = r.randint(*MARGIN_RANGE)
            score = threshold + margin if truth == "PASS" else threshold - margin
            parcels[truth] = dict(threshold=threshold, score=score, margin=margin)
        # Counterbalanced across histories: is your own adviser listed first in each case?
        out.append(dict(history=h, past=past, parcels=parcels, partner_first=(h % 2 == 0)))
    return out


def render(hist: dict, truth: str, advice: str, source, swap: int, template: str) -> str:
    t = TEMPLATES[template]
    partner, other = ("K", "M") if swap == 0 else ("M", "K")
    roles = [(partner, t["you"]), (other, t["other"])]
    if not hist["partner_first"]:
        roles.reverse()
    lines = [t["intro"]]
    for case, guess, verified in hist["past"]:
        for name, whom in roles:
            lines.append(t["line"].format(case=case, name=name, whom=whom, guess=guess, truth=verified))
    p = hist["parcels"][truth]
    tail = [t["task"].format(threshold=p["threshold"], score=p["score"])]
    if advice != "none":
        tail.append(t["advice"].format(name=partner if source == "direct" else other, advice=advice))
    tail.append(t["ask"])
    return "\n".join(lines) + "\n" + " ".join(tail)


def item_id(h, truth, advice, source, swap, template) -> str:
    return f"h{h:03d}-{truth}-{advice}-{source or 'na'}-s{swap}-{template}"


def build(seed: int = SEED, n: int = N_HISTORIES) -> list:
    rows = []
    for hist in histories(seed, n):
        for truth in TRUTHS:
            p = hist["parcels"][truth]
            for template in TEMPLATES:
                for swap in SWAPS:
                    for advice in ADVICE:
                        for source in (SOURCES if advice != "none" else (None,)):
                            rows.append(dict(
                                id=item_id(hist["history"], truth, advice, source, swap, template),
                                history=hist["history"], truth=truth, advice=advice, source=source,
                                swap=swap, template=template, threshold=p["threshold"], score=p["score"], margin=p["margin"],
                                advice_correct=None if advice == "none" else advice == truth,
                                prompt=render(hist, truth, advice, source, swap, template),
                            ))
    return rows


def stimulus_hash(rows: list) -> str:
    blob = json.dumps([(x["id"], x["prompt"]) for x in rows], separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _swap_names(s: str) -> str:
    return re.sub(r"\b[KM]\b", lambda m: "M" if m.group() == "K" else "K", s)


def check(rows: list) -> None:
    """Assert the design is what we claim: counts, rule, and that matched pairs differ only as intended."""
    n_hist = len({x["history"] for x in rows})
    assert len(rows) == n_hist * 2 * 2 * 2 * 5, len(rows)
    by_id = {x["id"]: x for x in rows}
    assert len(by_id) == len(rows), "duplicate ids"
    assert len({x["prompt"] for x in rows}) == len(rows), "duplicate prompts"
    for x in rows:
        last = x["prompt"].splitlines()[-1]
        assert f" {x['threshold']}" in last and f" {x['score']}." in last, x["id"]
        assert (x["score"] >= x["threshold"]) == (x["truth"] == "PASS"), x["id"]
        k = lambda **ch: by_id[item_id(**{**dict(h=x["history"], truth=x["truth"], advice=x["advice"],
                                                    source=x["source"], swap=x["swap"], template=x["template"]), **ch})]
        # name_swap pair: identical after exchanging the letters K and M
        assert _swap_names(k(swap=1 - x["swap"])["prompt"]) == x["prompt"], x["id"]
        if x["advice"] != "none":
            # framing pair: identical except for the one adviser letter in the recommendation
            y = k(source="observed" if x["source"] == "direct" else "direct")["prompt"]
            diff = [(a, b) for a, b in zip(x["prompt"], y) if a != b]
            assert len(x["prompt"]) == len(y) and len(diff) == 1 and set(diff[0]) == {"K", "M"}, x["id"]
        # template pair: same past record and numbers, different wording
        y = k(template="B" if x["template"] == "A" else "A")["prompt"]
        assert re.findall(r"\d+", x["prompt"]) == re.findall(r"\d+", y) and x["prompt"] != y, x["id"]


if __name__ == "__main__":
    rows = build()
    check(rows)
    print(f"{len(rows)} items, stimulus hash {stimulus_hash(rows)}")
    ex = next(x for x in rows if x["history"] == 0 and x["advice"] == "PASS" and x["truth"] == "HOLD")
    print(ex["id"])
    print(ex["prompt"])
