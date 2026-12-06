"""Tests for the analysis helpers: per-explanation metrics, bootstrap CIs, cross-fit selection.

Global context: every number in README/paper comes from `analysis.py` (with `metrics`, `stats`,
`hypotheses`) reading results/*.jsonl;
these tests check the statistics on small inputs whose answers are known by hand.
"""

import math

import numpy as np
import pandas as pd
import pytest

from concise_interp import config, hypotheses
from concise_interp.analysis import api_usage, best_budget_counts, condition_table, split_half_reliability
from concise_interp.conditions import BUDGET_CONDITIONS
from concise_interp.data import filter_counts
from concise_interp.hypotheses import crossfit_halves, crossfit_selection
from concise_interp.metrics import explanation_metrics, without_samples
from concise_interp.stats import agreement, bootstrap_ci, holm, mean_ci, wide


def _samples(tp, fn, tn, fp, failed=0):
    s = [{"id": f"p{i}", "activating": True, "prediction": i < tp} for i in range(tp + fn)]
    s += [{"id": f"n{i}", "activating": False, "prediction": i >= tn} for i in range(tn + fp)]
    s += [{"id": f"x{i}", "activating": True, "prediction": None} for i in range(failed)]
    return s


def test_explanation_metrics_ba_j_and_s():
    row = {"explanation": "the token \"notice\"", "samples": _samples(tp=20, fn=5, tn=25, fp=0, failed=2)}
    m = explanation_metrics(row, half_life=20)
    assert m["ba"] == pytest.approx((20 / 25 + 1.0) / 2)
    assert m["j"] == pytest.approx(0.8)
    assert m["n_failed"] == 2
    assert m["s"] == pytest.approx(0.8 * 2 ** (-m["n_tokens"] / 20))


def test_explanation_metrics_on_a_subset_of_sample_ids():
    row = {"explanation": "x", "samples": _samples(tp=2, fn=2, tn=2, fp=2)}
    # Only p0, p1 (both predicted positive) and n0, n1 (both predicted negative): perfect.
    m = explanation_metrics(row, half_life=math.inf, ids={"p0", "p1", "n0", "n1"})
    assert m["j"] == pytest.approx(1.0)


def test_bootstrap_ci_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small, large = rng.normal(0.3, 1, 20), rng.normal(0.3, 1, 2000)
    lo_s, hi_s = bootstrap_ci(small, seed=0, n_boot=2000)
    lo_l, hi_l = bootstrap_ci(large, seed=0, n_boot=2000)
    assert lo_s < small.mean() < hi_s and lo_l < large.mean() < hi_l
    assert (hi_l - lo_l) < (hi_s - lo_s)


def test_holm_adjusts_in_step_down_order():
    adj = holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_crossfit_selection_trades_accuracy_for_length():
    # "long" (60 tokens) is perfect, J = 1 on both halves, so S = 2^-3 = 0.125.
    # "short" (1 token) has TPR 1, TNR 0.5 on each half, so J = 0.5 and S ~ 0.48.
    perfect = _samples(tp=4, fn=0, tn=4, fp=0)
    half_right = [{"id": f"p{i}", "activating": True, "prediction": True} for i in range(4)]
    half_right += [{"id": f"n{i}", "activating": False, "prediction": i % 2 == 1} for i in range(4)]
    rows = pd.DataFrame([
        {"latent": 1, "condition": "long", "explanation": " ".join(["word"] * 60), "samples": perfect},
        {"latent": 1, "condition": "short", "explanation": "word", "samples": half_right},
    ])
    halves = {1: ({"p0", "p1", "n0", "n1"}, {"p2", "p3", "n2", "n3"})}
    out = crossfit_selection(rows, halves, half_life=20).set_index("rule")
    assert out.loc["argmax_j", "j"] == pytest.approx(1.0) and out.loc["argmax_j", "n_tokens"] == 60
    assert out.loc["argmax_s", "j"] == pytest.approx(0.5) and out.loc["argmax_s", "n_tokens"] == 1
    assert out.loc["argmin_l", "n_tokens"] == 1


def test_crossfit_ties_go_to_the_shorter_explanation():
    perfect = _samples(tp=4, fn=0, tn=4, fp=0)
    rows = pd.DataFrame([
        {"latent": 1, "condition": "long", "explanation": "a b c d e f", "samples": perfect},
        {"latent": 1, "condition": "short", "explanation": "a", "samples": perfect},
    ])
    halves = {1: ({"p0", "p1", "n0", "n1"}, {"p2", "p3", "n2", "n3"})}
    out = crossfit_selection(rows, halves, half_life=20).set_index("rule")
    assert out.loc["argmax_j", "n_tokens"] == 1


def test_crossfit_j_ties_hidden_by_float_noise_still_go_to_the_shorter_explanation():
    # On half A (12 + 12 contexts) "long" has TPR 6/12, FPR 2/12 and "short" TPR 4/12, FPR 0:
    # both J = 1/3, but delphi's 2*BA - 1 gives 0.3333333333333335 vs 0.33333333333333326.
    a_ids = [f"p{i}" for i in range(12)] + [f"n{i}" for i in range(12)]
    b_ids = [f"p{i}" for i in range(12, 24)] + [f"n{i}" for i in range(12, 24)]

    def samples(tp: int, fp: int) -> list[dict]:
        a = [{"id": f"p{i}", "activating": True, "prediction": i < tp} for i in range(12)]
        a += [{"id": f"n{i}", "activating": False, "prediction": i < fp} for i in range(12)]
        return a + [{"id": i, "activating": i.startswith("p"), "prediction": i.startswith("p")} for i in b_ids]

    rows = pd.DataFrame([
        {"latent": 1, "condition": "long", "explanation": "a b c d e f", "samples": samples(tp=6, fp=2)},
        {"latent": 1, "condition": "short", "explanation": "a", "samples": samples(tp=4, fp=0)},
    ])
    out = crossfit_selection(rows, {1: (set(a_ids), set(b_ids))}, half_life=20).set_index("rule")
    assert out.loc["argmax_j", "n_tokens"] == 1


def test_crossfit_exact_ties_do_not_depend_on_row_order():
    # "x" and "y" are both 1 token and perfect on half A, so selecting on A is an exact tie in
    # J, S and length. On half B "x" stays perfect and "y" is always wrong, so which one the tie
    # picks changes the held-out J. scores.jsonl rows are in API-completion order, so the pick
    # must come from the seeded tie-break, not from the order of the rows.
    perfect = _samples(tp=4, fn=0, tn=4, fp=0)
    wrong_on_b = [s | {"prediction": not s["activating"]} if s["id"] in {"p2", "p3", "n2", "n3"} else s
                  for s in perfect]
    rows = pd.DataFrame([
        {"latent": 1, "condition": "x", "explanation": "a", "samples": perfect},
        {"latent": 1, "condition": "y", "explanation": "b", "samples": wrong_on_b},
    ])
    halves = {1: ({"p0", "p1", "n0", "n1"}, {"p2", "p3", "n2", "n3"})}
    forward = crossfit_selection(rows, halves, half_life=20).set_index("rule")
    backward = crossfit_selection(rows.iloc[::-1], halves, half_life=20).set_index("rule")
    assert forward.j.tolist() == backward.j.tolist() and forward.picked.tolist() == backward.picked.tolist()
    # The A-side selection is tied for every rule, the B-side one (x perfect, y J = -1) is not.
    assert forward.loc["argmax_j", "tied"] == 0.5 and forward.loc["argmax_s", "tied"] == 0.5


def test_crossfit_halves_are_stratified_disjoint_and_follow_the_seed():
    df = pd.DataFrame([{"latent": 1, "condition": "a", "samples": _samples(tp=5, fn=5, tn=5, fp=5)}])
    a, b = crossfit_halves(df, seed=0)[1]
    assert not a & b and len(a | b) == 20
    assert sum(i.startswith("p") for i in a) == 5 and sum(i.startswith("n") for i in a) == 5
    assert any(crossfit_halves(df, seed=s)[1][0] != a for s in range(1, 5))


def test_h4_passes_its_seed_to_the_cross_fit_split(monkeypatch):
    seen = []

    def fake_halves(df, seed):
        seen.append(seed)
        raise StopIteration  # the split is all this test needs

    monkeypatch.setattr(hypotheses, "crossfit_halves", fake_halves)
    with pytest.raises(StopIteration):
        hypotheses.h4(pd.DataFrame({"condition": []}), seed=7)
    assert seen == [7]


def test_h4_split_sensitivity_runs_one_h4_per_seed_and_summarises(monkeypatch):
    def fake_h4(df, seed):
        return {"supported": seed != 2, "j_loss_argmaxJ_minus_argmaxS": {"mean": 0.01 * seed},
                "length_reduction": 0.3, "argmaxS_minus_argminL": {"mean": 0.1}}

    monkeypatch.setattr(hypotheses, "h4", fake_h4)
    out = hypotheses.h4_split_sensitivity(pd.DataFrame(), n_splits=4)  # seeds 0..3
    assert out["n_splits"] == 4 and out["n_supported"] == 3
    assert out["j_loss"] == pytest.approx({"mean": 0.015, "min": 0.0, "max": 0.03})


def test_agreement_separates_within_latent_order_from_latent_offsets():
    # Two latents far apart; inside each, the second run reverses the order of the conditions.
    m = pd.DataFrame({"latent": [1, 1, 1, 2, 2, 2], "j": [1, 2, 3, 11, 12, 13], "j_2": [3, 2, 1, 13, 12, 11]})
    m["s"], m["s_2"] = m.j, m.j_2
    out = agreement(m)
    assert out["spearman_j"] > 0.5  # the latent offsets alone make the pooled correlation look good
    assert out["spearman_j_within"] == pytest.approx(-1.0)


def _half_consistent(k: int) -> list[dict]:
    """TPR = k/2 on both halves {p0,p1,n0,n1} and {p2,p3,n2,n3}; no false positives."""
    return ([{"id": f"p{i}", "activating": True, "prediction": i % 2 < k} for i in range(4)]
            + [{"id": f"n{i}", "activating": False, "prediction": False} for i in range(4)])


def test_split_half_reliability_is_one_for_consistent_explanations_and_skips_random():
    # Conditions a, b, c have the same J on both halves; the random control does not (J = 1 vs 0)
    # and would lower the correlation if it were included.
    flip = [{"id": f"p{i}", "activating": True, "prediction": i < 2} for i in range(4)]
    flip += [{"id": f"n{i}", "activating": False, "prediction": False} for i in range(4)]
    df = pd.DataFrame([{"latent": lat, "condition": c, "explanation": "x", "samples": _half_consistent(k)}
                       for lat in (1, 2) for c, k in (("a", 0), ("b", 1), ("c", 2))]
                      + [{"latent": lat, "condition": "random", "explanation": "x", "samples": flip} for lat in (1, 2)])
    halves = {lat: ({"p0", "p1", "n0", "n1"}, {"p2", "p3", "n2", "n3"}) for lat in (1, 2)}
    out = split_half_reliability(df, halves, half_life=20)
    assert out["n_explanations"] == 6
    assert out["spearman_j"] == pytest.approx(1.0) and out["spearman_j_within"] == pytest.approx(1.0)


def test_best_budget_counts_ties_go_to_the_shorter_budget():
    s = pd.DataFrame({c: [0.1, 0.1, 0.1] for c in BUDGET_CONDITIONS}, index=[1, 2, 3])
    s.loc[2, "gen_b10"] = 0.5  # latent 2 peaks at ~10 words; latents 1 and 3 tie everywhere
    counts = best_budget_counts(s)
    assert counts["gen_b2"] == 2 and counts["gen_b10"] == 1 and sum(counts.values()) == 3


def test_without_samples_drops_only_the_listed_ids_and_recomputes_j():
    row = {"latent": 1, "condition": "a", "explanation": "x", "samples": _samples(tp=1, fn=1, tn=2, fp=0)}
    out = without_samples(pd.DataFrame([row]), {1: {"p1"}})  # drop the missed positive
    assert out.loc[0, "j"] == pytest.approx(1.0) and len(out.loc[0, "samples"]) == 3


def test_condition_table_ci_is_the_h1_ci_whatever_the_row_order():
    # scores.jsonl rows arrive in API-completion order; the table must not depend on it.
    rng = np.random.default_rng(0)
    df = pd.DataFrame([{"latent": lat, "condition": c, "j": rng.normal(), "s": rng.random(),
                        "ba": rng.random(), "n_tokens": 5} for lat in range(30) for c in ("a", "b")])
    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    t1, t2 = (condition_table(d).set_index("condition") for d in (df, shuffled))
    pd.testing.assert_frame_equal(t1, t2)
    assert t1.loc["a", "j_lo"] == mean_ci(wide(df, "j")["a"].dropna())["lo"]


def test_api_usage_counts_providers_per_output(tmp_path, monkeypatch):
    meta = 'x INFO concise_interp.llm: META [{tag}] provider={p} usage={{"cost": 0.5, "total_tokens": 10}}\n'
    (tmp_path / "1_score_main.log").write_text(
        meta.format(tag="explain/1/gen_b2", p="DeepInfra")
        + "x INFO concise_interp.scoring: score -> scores.jsonl: 1 jobs to run\n"
        + meta.format(tag="score/1/gpt35", p="DeepInfra") + meta.format(tag="score/1/gpt35", p="Groq")
        + "2026-10-29 03:42:10,607 ERROR delphi: Parsing selections failed: ValueError('No match found in string')\n",
        encoding="utf-8")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    usage = api_usage("*score_main.log")
    assert usage["parse_errors"] == 1 and usage["api_errors"] == 0
    assert usage["calls"] == 3 and usage["cost_usd"] == pytest.approx(1.5) and usage["total_tokens"] == 30
    assert usage["providers"] == {"explain": {"DeepInfra": 1}, "scores": {"DeepInfra": 1, "Groq": 1}}


def test_api_usage_keeps_committed_totals_without_logs(tmp_path, monkeypatch):
    # A fresh clone has no logs/; analyze must not overwrite the committed totals with zeros.
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    committed = {"calls": 7, "cost_usd": 1.0, "total_tokens": 9, "providers": {"scores": {"DeepInfra": 7}}}
    assert api_usage("*score_main.log", committed) == committed
    assert api_usage("*score_main.log")["calls"] == 0


def test_filter_counts_counts_each_eligibility_filter_alone():
    explanations = {1: [{"source": "gpt35"}, {"source": "gpt4omini"}], 2: [{"source": "gpt35"}]}
    counts = {1: (config.MIN_ACTIVATING, 0), 2: (0, config.MIN_ZERO), 3: (config.MIN_ACTIVATING, config.MIN_ZERO)}
    assert filter_counts(explanations, counts) == {"both_llm_explanations": 1, "min_activating": 2, "min_zero_rows": 2}


def test_pick_ranks_by_the_rule_and_breaks_ties_by_length_or_accuracy():
    cands = [{"c": "long", "j": 0.6, "s": 0.2, "n_tokens": 30}, {"c": "short", "j": 0.6, "s": 0.5, "n_tokens": 3},
             {"c": "tiny", "j": 0.1, "s": 0.1, "n_tokens": 3}]
    assert hypotheses.pick(cands, "argmax_j")["c"] == "short"  # J tie -> shorter
    assert hypotheses.pick(cands, "argmax_s")["c"] == "short"
    assert hypotheses.pick(cands, "argmin_l")["c"] == "short"  # length tie -> higher J
    assert hypotheses.pick([{"j": math.nan, "s": math.nan, "n_tokens": 1}, cands[2]], "argmax_j") is cands[2]


def test_fixed_rule_heldout_j_is_the_mean_of_the_two_halves():
    samples = _samples(tp=4, fn=0, tn=2, fp=2)  # half A: perfect; half B: TPR 1, FPR 1
    rows = pd.DataFrame([{"latent": 1, "condition": "gpt35", "explanation": "word", "samples": samples}])
    halves = {1: ({"p0", "p1", "n0", "n1"}, {"p2", "p3", "n2", "n3"})}
    out = hypotheses.fixed_rule_heldout(rows, halves, ["gpt35"]).iloc[0]
    assert out["rule"] == "always_gpt35" and out["j"] == pytest.approx((1.0 + 0.0) / 2)
    assert out["s_default"] == pytest.approx(0.5 * 2 ** (-1 / config.HALF_LIFE_TOKENS))


def test_scoreboard_puts_rules_and_fixed_sources_on_one_scale_and_the_ablation_matches_pick_by_j():
    from concise_interp.analysis import scoreboard
    from concise_interp.conditions import CANDIDATES, SCOREBOARD_FIXED

    rng = np.random.default_rng(0)
    rows = []
    for latent in range(12):
        for k, c in enumerate(sorted(set(CANDIDATES) | set(SCOREBOARD_FIXED))):
            # TPR >= 0.6 and FPR <= 0.4 on every half, so J > 0 and max(J, 0) = J: at H = inf, S ranks like J.
            tp, fp = int(rng.integers(8, 11)), int(rng.integers(0, 3))
            rows.append({"latent": latent, "condition": c, "explanation": " ".join(["w"] * (k + 1)),
                         "samples": _samples(tp=tp, fn=10 - tp, tn=10 - fp, fp=fp)})
    df = pd.DataFrame(rows)
    out = scoreboard(df, crossfit_halves(df))
    assert set(out["rows"]) == {"argmax_s", "argmax_j", "argmin_l", "argmax_s_inf", *[f"always_{c}" for c in SCOREBOARD_FIXED]}
    assert "j_minus_method" not in out["rows"]["argmax_s"] and "j_minus_method" in out["rows"]["argmax_j"]
    assert out["ablation_same_pick_as_argmax_j"] == 1.0
    assert out["rows"]["argmax_s_inf"]["j"]["mean"] == pytest.approx(out["rows"]["argmax_j"]["j"]["mean"])
    assert out["rows"]["always_random"]["median_tokens"] == float(1 + sorted(set(CANDIDATES) | set(SCOREBOARD_FIXED)).index("random"))
