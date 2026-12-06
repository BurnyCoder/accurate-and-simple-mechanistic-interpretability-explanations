"""Smoke tests for the figures and summary graphics, and for the explorer's data files.

Global context: `run.py --phase analyze` draws every figure (figures.py, graphics.py) from the
committed results and writes docs/data.json and docs/contexts.json for the GitHub Pages explorer.
These tests redraw everything into a temporary folder from the committed results, so a figure that
breaks, an animation that grows too large or a poster that changes on every run shows up.
"""

import json

import pytest

from concise_interp import config
from concise_interp.figures import make_figures
from concise_interp.graphics import fig_poster
from concise_interp.metrics import load_scores

FIGURES = ["fig0_architecture.png", "fig1_conditions.png", "fig2_j_vs_length.png", "fig3_budget_curves.png",
           "fig4_h_sweep.png", "fig5_selection.png", "fig6_scoreboard.png", "fig7_example_grid.png",
           "summary_x.png", "poster.png", "poster.pdf", "h_sweep.gif"]


@pytest.fixture(scope="module")
def committed():
    numbers = json.loads((config.RESULTS_DIR / "main" / "numbers.json").read_text())
    return load_scores(config.RESULTS_DIR / "main" / "scores.jsonl"), numbers


def test_every_figure_is_drawn_from_the_committed_results(committed, tmp_path):
    df, numbers = committed
    make_figures(df, numbers, tmp_path, summary=True, assets=tmp_path / "assets")
    for name in FIGURES:
        assert (tmp_path / name).stat().st_size > 0, name
    assert (tmp_path / "h_sweep.gif").stat().st_size < 1_500_000  # small enough for a README
    assert sorted(p.name for p in (tmp_path / "assets").iterdir()) == ["fig0_architecture.png", "poster.png", "summary_x.png"]
    # The poster PDF carries no timestamp, so re-running analyze does not churn the file in git.
    fig_poster(numbers, tmp_path, tmp_path / "again.png", tmp_path / "again.pdf")
    assert (tmp_path / "again.pdf").read_bytes() == (tmp_path / "poster.pdf").read_bytes()


def test_explorer_contexts_cover_every_latent_and_stay_small():
    path = config.ROOT / "docs" / "contexts.json"
    data = json.loads((config.ROOT / "docs" / "data.json").read_text())
    contexts = json.loads(path.read_text(encoding="utf-8"))
    assert path.stat().st_size < 2_000_000
    assert set(contexts) == {str(lat["latent"]) for lat in data["latents"]}
    some = next(iter(contexts.values()))
    n_test = config.N_TEST_POS + config.N_TEST_NEG
    assert len(some["test"]) == n_test and all(len(p) == n_test for p in some["preds"].values())
