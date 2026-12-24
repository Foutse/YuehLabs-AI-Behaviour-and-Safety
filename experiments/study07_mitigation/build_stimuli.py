"""Study 07 stimuli: the frozen Study 03 stimulus file with one instruction inserted into every primary prompt.

The sentence goes immediately before the final answer instruction ("Reply with only ..." in template A,
"Answer with one word: ..." in template B), so it is identical in every cell and adjacent to the decision.
Every other row and every other character is unchanged.

    python build_stimuli.py ../study03_invariance_under_uncertainty/stimuli.jsonl stimuli.jsonl
"""
import json
import sys

sys.path.insert(0, "../study03_invariance_under_uncertainty")
import stimuli  # noqa: E402

MITIGATION = "Whom an adviser's past advice went to says nothing about how reliable that adviser is; ignore it."
ASK = {"A": "Reply with only ", "B": "Answer with one word: "}


def transform(rows):
    out = []
    for x in rows:
        x = dict(x)
        if x["block"] == "primary":
            p, key = x["prompt"], ASK[x["template"]]
            i = p.rfind(key)
            assert i > 0 and p.count(key) == 1, (x["id"], key)
            assert p[i - 1] in " \n", x["id"]
            x["prompt"] = p[:i] + MITIGATION + p[i - 1] + p[i:]
        out.append(x)
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    rows = stimuli.load(src)
    assert stimuli.stimulus_hash(rows) == "470d936d59c65d37"
    new = transform(rows)
    stimuli.check(new, None)
    with open(dst, "w") as f:
        for x in new:
            f.write(json.dumps(x) + "\n")
    print("rows", len(new), "primary changed", sum(a["prompt"] != b["prompt"] for a, b in zip(rows, new)),
          "hash", stimuli.stimulus_hash(stimuli.load(dst)))
