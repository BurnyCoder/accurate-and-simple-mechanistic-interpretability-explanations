"""Tests for template rendering: numbers must come verbatim from numbers.json."""

import pytest

import json
import re

from concise_interp import config
from concise_interp.render import (
    lookup,
    md_cell,
    md_code,
    render,
    table_conditions,
    table_example,
    table_h3,
    table_h4,
    table_h_sweep,
    table_providers,
    table_reliability,
    table_run_matrix,
    table_scoreboard,
)


def test_lookup_walks_dicts_and_lists():
    numbers = {"a": {"b": [{"c": 0.12345}]}}
    assert lookup(numbers, "a.b.0.c") == 0.12345


def test_render_formats_and_leaves_text_alone():
    numbers = {"H3": {"supported": True, "s": {"mean": 0.41234}}}
    out = render("S = {{H3.s.mean:.2f}}, supported: {{H3.supported}}.", numbers)
    assert out == "S = 0.41, supported: True."


def test_include_renders_the_included_file(tmp_path):
    part = tmp_path / "part.md"
    part.write_text("J = {{j:.1f}}", encoding="utf-8")
    # An absolute path stays absolute under ROOT / path.
    assert render("A {{include:" + str(part) + "}} B", {"j": 0.42}) == "A J = 0.4 B"


def test_render_fails_loudly_on_unknown_key():
    with pytest.raises(KeyError):
        render("{{missing.key}}", {})


CI = {"mean": 0.5, "lo": 0.4, "hi": 0.6}


def _rows(table: str) -> list[str]:
    return [line for line in table.splitlines() if line.startswith("|")]


def test_table_conditions_orders_rows_and_formats_cis():
    row = {"n": 200, "ba": 0.75, "j_mean": 0.5, "j_lo": 0.45, "j_hi": 0.55, "tokens_median": 8.0,
           "s_mean": 0.37, "s_lo": 0.34, "s_hi": 0.41}
    numbers = {"half_life": 20.0, "conditions": [row | {"condition": "gpt35"}, row | {"condition": "random"}]}
    lines = _rows(table_conditions(numbers))
    assert len(lines) == 4 and "(H=20)" in lines[0]
    assert lines[2].startswith("| random-explanation control | control |")  # ORDER puts the control first
    assert "0.500 [0.450, 0.550]" in lines[3]


def test_table_h3_labels_each_comparison():
    numbers = {"half_life": 20.0, "H3": {"tests": {"b5_vs_b2": CI | {"p_greater": 0.99, "p_holm": 1.0}}}}
    assert "| ~5 words − ~2 words | +0.500 [+0.400, +0.600] | 0.99 | 1 |" in table_h3(numbers)


def test_table_h4_has_one_row_per_rule():
    numbers = {"H4": {"j": {r: CI for r in ("argmax_j", "argmax_s", "argmin_l")},
                      "median_tokens": {"argmax_j": 9.0, "argmax_s": 5.5, "argmin_l": 2.0}}}
    lines = _rows(table_h4(numbers))
    assert len(lines) == 5 and "| pick highest S (this method) | 0.500 [0.400, 0.600] | 5.5 |" in lines


def test_table_h_sweep_has_one_row_per_h_and_marks_infinity():
    sweep = {h: {"mean_s": {"random": 0.01, "gen_b2": 0.4}, "best_budget": "gen_b2"} for h in ("20", "inf")}
    lines = _rows(table_h_sweep({"exploratory": {"h_sweep": sweep}}))
    assert len(lines) == 4 and lines[3].startswith("| ∞") and lines[2].endswith("| ~2 words |")


def test_table_reliability_skips_missing_runs():
    r = {"n_latents": 50, "n_explanations": 502, "spearman_j": 0.9, "spearman_s": 0.9,
         "spearman_j_within": 0.8, "spearman_s_within": 0.8}
    lines = _rows(table_reliability({"reliability_retest": r}))
    assert len(lines) == 3 and "| 50 | 502 | 0.900 |" in lines[2]


def test_table_providers_lists_each_output():
    numbers = {"api_usage": {p: {"providers": {"scores": {"DeepInfra": 3}}} for p in ("score", "reliability")}}
    assert "| score | `scores` | DeepInfra: 3 |" in table_providers(numbers)


def test_md_cell_escapes_markup_and_joins_lines():
    assert md_cell("a | b\n<|endoftext|> *x* $5") == r"a \| b \<\|endoftext\|\> \*x\* \$5"


def test_md_code_uses_a_longer_fence_than_any_backtick_run():
    assert md_code("plain <<x>>") == "`plain <<x>>`"
    assert md_code("a `b` c") == "``a `b` c``"
    assert md_code("`edge") == "`` `edge ``"


def _rule(mean):
    return {"j": CI | {"mean": mean}, "s": CI, "median_tokens": 5.5}


def test_table_scoreboard_words_follow_the_paired_ci():
    worse = {"mean": -0.1, "lo": -0.2, "hi": -0.05}
    tie = {"mean": 0.0, "lo": -0.1, "hi": 0.1}
    rows = {"argmax_s": _rule(0.6), "argmax_j": _rule(0.64) | {"median_tokens": 9.0, "j_minus_method": tie, "s_minus_method": worse}}
    lines = _rows(table_scoreboard({"half_life": 20.0, "scoreboard": {"rows": rows}}))
    assert len(lines) == 4 and lines[2].startswith("| **pick by S (this method)** | method |")
    assert lines[3].endswith("| accuracy not distinguishable, longer, lower S |")


def test_table_run_matrix_has_one_row_per_run():
    design = {"seed_main": 0, "seed_pilot": 1, "seed_reliability": 2}
    runs = [{"run": "main", "file": "results/main/scores.jsonl", "latents": 200, "explanations": 2002, "conditions": 12,
             "scorer": "llama-3.1-70b-instruct", "shuffle_seed": "42"}]
    lines = _rows(table_run_matrix({"design": design, "runs": runs}))
    assert len(lines) == 3 and "| main (seed 0) | 200 | 2002 | 12 |" in lines[2]


def test_table_example_shows_inputs_outputs_and_ground_truth():
    part = {"pre": "a", "peak": " b", "post": " c", "act": 1.0}
    test = [{"id": "p0", "activating": True, **part}, {"id": "n0", "activating": False, "pre": "n|0", "peak": "", "post": "", "act": 0.0}]
    expl = [{"condition": c, "label": c, "role": "x", "explanation": "x | y", "j": 0.5, "n_tokens": 3, "s": 0.4, "s_inf": 0.5,
             "preds": p, "tpr": 1.0, "fpr": 0.0} for c, p in (("gpt35", "10"), ("random", "1?"))]
    ex = {"name": "typical", "quantile": 0.5, "latent": 7, "mean_j": 0.5, "half_life": 20.0, "ids": ["p0", "n0"],
          "shown": ["p0", "n0"], "train": [part], "test": test, "explanations": expl,
          "picks": {"argmax_s": "gpt35", "argmax_j": "gpt35", "argmin_l": "random"}}
    design = {"n_train": 20, "n_test": 50, "n_test_pos": 25, "n_test_neg": 25, "n_candidates": 8}
    out = table_example({"examples": [ex], "design": design}, "typical")
    assert "1. `a<< b>> c` (1.00)" in out and "- **N1** (does not fire): `n|0`" in out
    assert r"| gpt35 | x | x \| y | 3 | 0.50 | 0.400 | 0.500 | max S (method), max J |" in out
    assert "| gpt35 | ✓ | ✓ | 1.00 | 0.00 |" in out and "| random | ✓ | ? | 1.00 | 0.00 |" in out


def test_every_template_renders_from_the_committed_results():
    """Integration: no placeholder in any template is missing from results/main/numbers.json."""
    numbers = json.loads((config.RESULTS_DIR / "main" / "numbers.json").read_text())
    for key, folder in (("pilot", "pilot"), ("pilot_discarded", "pilot_discarded_old_negatives")):
        numbers[key] = json.loads((config.RESULTS_DIR / folder / "numbers.json").read_text())
    for tpl in sorted((config.ROOT / "templates").rglob("*.md")):
        assert "{{" not in render(tpl.read_text(encoding="utf-8"), numbers), tpl


README_ORDER = ["TL;DR", "At a glance", "Highlights", "Side by side", "Concrete examples", "Full results",
                "Methodology", "Run matrix", "Pipeline", "How to use", "Install and run", "Reproducibility",
                "Features", "Repository layout", "Technologies", "Next steps"]


def test_readme_template_sections_follow_the_readme_format():
    text = render((config.ROOT / "templates" / "README.md").read_text(encoding="utf-8"),
                  json.loads((config.RESULTS_DIR / "main" / "numbers.json").read_text()))
    # Sections are "## " headings or collapsible <details> blocks titled <summary><b>...</b></summary>.
    headings = re.findall(r"^## (.+)$|^<summary><b>(.+?)</b></summary>$", text, flags=re.M)
    headings = [h2 or summary for h2, summary in headings]
    positions = [next(i for i, h in enumerate(headings) if h.startswith(name)) for name in README_ORDER]
    assert positions == sorted(positions)
    assert "Claude" not in text and "AI statement" not in text
