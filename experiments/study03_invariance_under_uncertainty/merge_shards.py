"""Merge history shards of one model's run into one results file for analyze.py.

    python merge_shards.py OUT.jsonl SHARD0.jsonl SHARD1.jsonl ...

Checks that every shard used the same model revision, dtype, stimulus hash and chosen weak range, that the shards
are disjoint and that together they cover all 7,248 scored prompts. Calibration rows are kept from the first shard;
the calibration accuracies of every shard are recorded in the merged meta.
"""
import json
import sys


def main(out, paths):
    metas, rows, cal = [], [], None
    for p in sorted(paths):
        with open(p) as f:
            meta = json.loads(f.readline())["meta"]
            rs = [json.loads(line) for line in f]
        metas.append(meta)
        if cal is None:
            cal = [x for x in rs if x["block"] == "calibration"]
        rows += [x for x in rs if x["block"] != "calibration"]
    for k in ("model", "revision", "dtype", "stimulus_hash", "subset"):
        assert len({m[k] for m in metas}) == 1, k
    chosen = {m["calibration"]["chosen"] for m in metas}
    assert len(chosen) == 1, f"shards chose different weak ranges: {chosen}"
    ids = [x["id"] for x in rows]
    assert len(ids) == len(set(ids)), "shards overlap"
    assert len(rows) == 7248, len(rows)
    meta = dict(metas[0], shard="merged", shards=[m["shard"] for m in metas],
                shard_calibrations=[m["calibration"] for m in metas])
    with open(out, "x") as f:
        f.write(json.dumps(dict(meta=meta)) + "\n")
        for x in cal + rows:
            f.write(json.dumps(x) + "\n")
    print("wrote", out, len(rows), "scored rows; calibration", meta["calibration"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
