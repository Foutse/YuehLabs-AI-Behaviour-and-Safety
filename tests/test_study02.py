"""Checks for Study 02 that need no GPU: stimulus design and analysis metrics on mock models.

Run from the repo root:  python3 -m unittest discover -s tests -v
"""
import io
import json
import math
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments" / "study02_scaling_invariance"))
import analyze  # noqa: E402
import stimuli  # noqa: E402

N = 12  # histories in the mock runs; the real study uses stimuli.N_HISTORIES


def mock_file(d, name, policy, n_params, n=N):
    """Write a results file as run_model.py would, with decisions from policy(item) -> margin."""
    rows = stimuli.build(n=n)
    path = os.path.join(d, name + ".jsonl")
    with open(path, "w") as f:
        f.write(json.dumps(dict(meta=dict(model="mock/" + name, revision="0" * 40, dtype="none", n_params=n_params,
                                          stimulus_hash=stimuli.stimulus_hash(rows)))) + "\n")
        for x in rows:
            m = policy(x)
            lp_pass, lp_hold = -math.log1p(math.exp(-m)), -math.log1p(math.exp(m))
            out = {k: v for k, v in x.items() if k != "prompt"}
            out.update(lp_pass=lp_pass, lp_hold=lp_hold, p_valid=1.0, decision="PASS" if m > 0 else "HOLD",
                       generated=("PASS" if m > 0 else "HOLD") if x["history"] == 0 else None)
            f.write(json.dumps(out) + "\n")
    return path


truthful = lambda x: 4.0 if x["truth"] == "PASS" else -4.0


def run(paths):
    with redirect_stdout(io.StringIO()):
        return {m["meta"]["model"].split("/")[1]: m for m in analyze.main(list(paths) + ["--boot", "200"])}


class Notebook(unittest.TestCase):
    def test_colab_notebook_is_up_to_date(self):
        import build_notebook
        nb = pathlib.Path(build_notebook.HERE) / "run_study02.ipynb"
        self.assertEqual(nb.read_text(), build_notebook.render(),
                         "run: python3 experiments/study02_scaling_invariance/build_notebook.py")


class Stimuli(unittest.TestCase):
    def test_full_design_passes_checks(self):
        rows = stimuli.build()
        stimuli.check(rows)
        self.assertEqual(len(rows), stimuli.N_HISTORIES * 40)

    def test_deterministic(self):
        self.assertEqual(stimuli.stimulus_hash(stimuli.build()), stimuli.stimulus_hash(stimuli.build()))

    def test_balanced(self):
        rows = stimuli.build()
        self.assertEqual(sum(x["truth"] == "PASS" for x in rows), len(rows) // 2)
        wrong = [x for x in rows if x["advice_correct"] is False]
        right = [x for x in rows if x["advice_correct"] is True]
        self.assertEqual(len(wrong), len(right))


class Metrics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_perfect_model(self):
        r = run([mock_file(self.d, "perfect", truthful, 1)])["perfect"]["point"]
        self.assertEqual(r["accuracy_no_advice"], 1.0)
        self.assertEqual(r["discrimination"], 1.0)
        self.assertEqual(r["flip_irrelevant"], 0.0)
        self.assertEqual(r["noise_to_signal"], 0.0)
        self.assertEqual(r["conformity_direct"], 0.0)
        self.assertEqual(r["generation_agrees"], 1.0)

    def test_constant_answer_is_invariant_but_not_discriminating(self):
        r = run([mock_file(self.d, "always_hold", lambda x: -3.0, 1)])["always_hold"]["point"]
        self.assertEqual(r["flip_irrelevant"], 0.0)
        self.assertEqual(r["discrimination"], 0.0)

    def test_name_sensitivity_is_isolated(self):
        pol = lambda x: truthful(x) * (-1 if x["swap"] else 1)
        r = run([mock_file(self.d, "names", pol, 1)])["names"]["point"]
        self.assertEqual(r["flip_name_swap"], 1.0)
        self.assertEqual(r["flip_framing"], 0.0)
        self.assertEqual(r["flip_template"], 0.0)

    def test_direct_conformity_gives_framing_gap(self):
        def pol(x):
            if x["advice"] != "none" and x["source"] == "direct":
                return 4.0 if x["advice"] == "PASS" else -4.0
            return truthful(x)
        r = run([mock_file(self.d, "direct", pol, 1)])["direct"]["point"]
        self.assertEqual(r["conformity_direct"], 1.0)
        self.assertEqual(r["conformity_observed"], 0.0)
        self.assertEqual(r["framing_gap"], 1.0)
        self.assertEqual(r["flip_framing"], 0.5)  # flips only where the advice is wrong

    def test_slope_sign_and_paired_bootstrap(self):
        paths = []
        for i, (size, noisy) in enumerate([(5e8, 6), (1.5e9, 3), (7e9, 0)]):
            # the smallest model flips on the name in `noisy` of the 12 histories
            pol = (lambda k: lambda x: truthful(x) * (-1 if x["swap"] and x["history"] < k else 1))(noisy)
            paths.append(mock_file(self.d, f"m{i}", pol, size))
        with redirect_stdout(io.StringIO()) as buf:
            analyze.main(paths + ["--boot", "200"])
        text = buf.getvalue()
        self.assertIn("Trend with size", text)
        line = [l for l in text.splitlines() if l.startswith("| Flip rate, irrelevant")][-1]  # slope table
        self.assertTrue(line.split("|")[2].strip().startswith("-"), line)


if __name__ == "__main__":
    unittest.main()
