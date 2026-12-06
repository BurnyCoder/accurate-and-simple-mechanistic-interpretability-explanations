"""Tests for the concrete examples (examples.py): which latents are shown and what is shown for them.

Global context: README, paper and explorer show real inputs, outputs and ground truth. These tests
pin the rule that chooses the example latents (so it cannot drift into cherry-picking), the way a
context is split around its peak token, and that the answers shown line up with the stored ones.
"""

import math
from collections import namedtuple

import pandas as pd
import pytest

from concise_interp.conditions import CANDIDATES, ORDER
from concise_interp.examples import (build_examples, context_parts, explorer_contexts, highlighted,
                                     pick_example_latents, prediction_string, rates, sample_order)

Split = namedtuple("Split", "train test_pos test_neg")  # duck-typed stand-in for records.Split


def _row(tokens, values):
    return {"tokens": tokens, "values": values, "maxValue": max(values)}


def _split(n_pos=10, n_neg=5):
    train = [_row(["a", " big", " cat"], [0.0, 4.0 - k * 0.1, 1.0]) for k in range(6)]
    pos = [(k // 2, _row(["x", " y\n"], [1.0 + k, 0.0])) for k in range(n_pos)]
    neg = [_row(["n", str(k)], [0.0, 0.0]) for k in range(n_neg)]
    return Split(train, pos, neg)


def _samples(split, truth_pred):
    """Samples whose prediction is truth_pred(id, activating)."""
    return [{"id": i, "activating": i.startswith("p"), "prediction": truth_pred(i, i.startswith("p"))} for i in sample_order(split)]


def test_context_parts_split_around_the_peak_and_escape_newlines():
    part = context_parts(_row(["a", " big", " cat\n"], [0.0, 4.0, 1.0]), top_activation=8.0)
    assert part == {"pre": "a", "peak": " big", "post": " cat\\n", "act": 0.5}
    assert highlighted(part) == "a<< big>> cat\\n"
    zero = context_parts(_row(["n", "0"], [0.0, 0.0]), top_activation=8.0)
    assert zero["peak"] == "" and highlighted(zero) == "n0"


def test_prediction_string_follows_the_id_order_and_marks_missing_answers():
    samples = [{"id": "p1", "prediction": True}, {"id": "p0", "prediction": False}, {"id": "n0", "prediction": None}]
    assert prediction_string(samples, ["p0", "p1", "n0", "n1"]) == "01??"


def test_rates_ignore_unparsed_answers():
    samples = [{"activating": True, "prediction": True}, {"activating": True, "prediction": None},
               {"activating": False, "prediction": True}, {"activating": False, "prediction": False}]
    assert rates(samples) == {"tpr": 1.0, "fpr": 0.5}


def _frame(mean_j_by_latent, nan_latent=None):
    rows = []
    for latent, j in mean_j_by_latent.items():
        for c in ORDER:
            value = math.nan if latent == nan_latent and c == "gpt35" else (0.0 if c == "random" else j)
            rows.append({"latent": latent, "condition": c, "j": value})
    return pd.DataFrame(rows)


def test_example_latents_are_fixed_quantiles_with_ties_to_the_lower_id():
    # 11 latents, mean J = latent / 10; quantiles 0.1, 0.5, 0.9 -> indices 1, 5, 9.
    picks = pick_example_latents(_frame({lat: lat / 10 for lat in range(11)}))
    assert picks == {"hard": 1, "typical": 5, "easy": 9}
    # All tied: the order falls back to latent id.
    assert pick_example_latents(_frame({lat: 0.5 for lat in (30, 10, 20)})) == {"hard": 10, "typical": 20, "easy": 30}


def test_example_latents_skip_latents_with_a_missing_j():
    picks = pick_example_latents(_frame({lat: lat / 10 for lat in range(11)}, nan_latent=5))
    assert 5 not in picks.values()


def test_build_examples_marks_h4_picks_among_candidates_only():
    split = _split()
    rows = []
    for latent in range(3):
        for c in [*ORDER, "human0"]:
            # top_token is perfect and shortest, so it would win every rule if it were a candidate.
            perfect = c == "top_token" or (c == "gen_b10")
            samples = _samples(split, (lambda i, a: a) if perfect else (lambda i, a: i in ("p0", "n0")))
            j = 1.0 if perfect else 0.0
            rows.append({"latent": latent, "condition": c, "explanation": f" expl {c} ", "samples": samples,
                         "j": j + latent * 0.01, "n_tokens": 2 if c == "top_token" else 11, "s": j * 0.5})
    df = pd.DataFrame(rows)
    examples = build_examples(df, {k: split for k in range(3)})
    assert [e["name"] for e in examples] == ["hard", "typical", "easy"]
    ex = examples[1]
    assert set(ex["picks"].values()) <= set(CANDIDATES)
    assert ex["picks"]["argmax_j"] == "gen_b10" and ex["picks"]["argmax_s"] == "gen_b10"
    assert ex["shown"] == ["p0", "p5", "n0", "n1", "n2", "n3", "n4"]  # one positive per bin of 5 (here n_pos=10)
    by = {e["condition"]: e for e in ex["explanations"]}
    assert by["gen_b10"]["preds"] == "1" * 10 + "0" * 5 and by["gen_b10"]["tpr"] == 1.0
    assert by["human0"]["label"] == "human (Neuronpedia)" and by["gpt35"]["explanation"] == "expl gpt35"
    assert len(ex["train"]) == 5 and ex["train"][0]["peak"] == " big"


def test_explorer_contexts_have_every_context_and_one_answer_string_per_explanation():
    split = _split()
    df = pd.DataFrame([{"latent": 7, "condition": "gpt35", "samples": _samples(split, lambda i, a: a)}])
    out = explorer_contexts(df, {7: split})
    assert list(out) == ["7"] and len(out["7"]["test"]) == 15 and out["7"]["preds"]["gpt35"] == "1" * 10 + "0" * 5
    assert out["7"]["test"][0]["bin"] == 0 and out["7"]["test"][-1]["activating"] is False


@pytest.mark.parametrize("n_pos,n_neg", [(25, 25)])
def test_test_ids_match_records_sample_ids(n_pos, n_neg):
    ids = sample_order(_split(n_pos, n_neg))
    assert ids[0] == "p0" and ids[n_pos - 1] == f"p{n_pos - 1}" and ids[n_pos] == "n0" and len(ids) == n_pos + n_neg
