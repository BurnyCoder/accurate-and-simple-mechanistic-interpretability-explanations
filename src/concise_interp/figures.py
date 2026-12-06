"""All figures, drawn only from the analysed results (no hand-typed numbers).

Global context: called at the end of `analysis.run_analysis`. Writes PNGs to figures/, which
README.md and the paper embed. Colours follow a validated colorblind-safe categorical order
(blue, orange, aqua) and a single-hue blue ramp for the ordinal H sweep; one y-axis per panel.
"""

import math

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to files, never shown
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

from . import config
from .analysis import condition_ci
from .conditions import BUDGET_CONDITIONS, ORDER, RULE_ROLE, RULE_SHORT, SCOREBOARD_ORDER, SHORT_LABELS as LABELS
from .metrics import s_wide

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RAMP = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]  # H = 5..80, light -> dark


def _budget_tokens(df: pd.DataFrame) -> list[float]:
    """Median explanation length of each Exp 2 budget: the x positions of the budget curves."""
    return [df[df.condition == c].n_tokens.median() for c in BUDGET_CONDITIONS]


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _log_x(ax, ticks=(2, 5, 10, 20, 50, 100)):
    """Log x-axis with plain-number ticks (matplotlib's default 3x10^0 labels overlap)."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def _dot_ci(ax, labels, stats_list, color, xlabel):
    y = np.arange(len(labels))
    means = [s["mean"] for s in stats_list]
    err = [[m - s["lo"] for m, s in zip(means, stats_list)], [s["hi"] - m for m, s in zip(means, stats_list)]]
    ax.errorbar(means, y, xerr=err, fmt="o", color=color, ms=6, lw=1.5, capsize=0)
    ax.set_yticks(y, labels)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel(xlabel)
    _style(ax)


def fig_conditions(df, path):
    conds = [c for c in ORDER if c in set(df.condition)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.38 * len(conds) + 1.4), sharey=True)
    for ax, col, color, label in ((axes[0], "j", BLUE, "detection score J = 2·BA − 1 (mean, 95% CI)"),
                                  (axes[1], "s", ORANGE, f"length-penalized S, H = {config.HALF_LIFE_TOKENS:g} tokens")):
        _dot_ci(ax, [LABELS[c] for c in conds], [condition_ci(df, col, c) for c in conds], color, label)
    fig.suptitle("Accuracy alone vs accuracy × brevity, per explanation source", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_budget_curves(ax, df, fontsize=9):
    """Mean J and S (95% CI bands) against median length of the Exp 2 budgets (Fig. 3, X card)."""
    tok = _budget_tokens(df)
    for col, color, name in (("j", BLUE, "J (accuracy only)"), ("s", ORANGE, f"S (H = {config.HALF_LIFE_TOKENS:g})")):
        st = [condition_ci(df, col, c) for c in BUDGET_CONDITIONS]
        ax.fill_between(tok, [s["lo"] for s in st], [s["hi"] for s in st], color=color, alpha=0.15, lw=0)
        ax.plot(tok, [s["mean"] for s in st], "-o", color=color, lw=2, ms=6)
        ax.annotate(name, (tok[-1], st[-1]["mean"]), xytext=(6, 0), textcoords="offset points",
                    color=INK, fontsize=fontsize, va="center")
    for t, b in zip(tok, config.BUDGETS):
        ax.annotate(f"~{b}w", (t, 0), xytext=(0, 4), textcoords="offset points", ha="center", color=MUTED, fontsize=fontsize - 2)
    _log_x(ax)
    ax.set_xlabel("median explanation length (o200k tokens), log scale")
    ax.set_ylabel("mean score over latents (95% CI)")
    ax.set_ylim(bottom=0)
    _style(ax)


def fig_budget_curves(df, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    draw_budget_curves(ax, df)
    ax.set_title("Exp 2: same latent, explanations asked to be ~2 … ~40 words", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_h_sweep(df, path):
    tok = _budget_tokens(df)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    finite = [h for h in config.H_SWEEP if not math.isinf(h)]
    for h, color in [*zip(finite, RAMP), (math.inf, INK)]:
        s = s_wide(df, h)
        means = [s[c].mean() for c in BUDGET_CONDITIONS]
        ax.plot(tok, means, "-o", color=color, lw=2, ms=5)
        ax.annotate("H = ∞ (max(J,0), no length factor)" if math.isinf(h) else f"H = {h:g}", (tok[-1], means[-1]),
                    xytext=(6, 0), textcoords="offset points", color=INK, fontsize=8, va="center")
    _log_x(ax)
    ax.set_xlabel("median explanation length (o200k tokens), log scale")
    ax.set_ylabel("mean S over latents")
    ax.set_title("Where the optimum length sits depends on the half-life H", color=INK, fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_selection(numbers, path):
    h4 = numbers["H4"]
    rules = ["argmax_j", "argmax_s", "argmin_l"]
    names = {"argmax_j": "pick max J", "argmax_s": "pick max S", "argmin_l": "pick shortest"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
    _dot_ci(axes[0], [names[r] for r in rules], [h4["j"][r] for r in rules], BLUE, "held-out J of the picked explanation (95% CI)")
    axes[1].barh(np.arange(3), [h4["median_tokens"][r] for r in rules], color=AQUA, height=0.5)
    axes[1].set_xlabel("median length of the picked explanation (tokens)")
    _style(axes[1])
    fig.suptitle("H4: choosing among 8 candidate explanations per latent (cross-fit)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_j_vs_length(df, path):
    groups = {"Neuronpedia LLM explanations": ["gpt35", "gpt4omini"],
              "Llama-70B, length budgets": [*BUDGET_CONDITIONS, "gen_unconstrained"],
              "top-token baseline": ["top_token"], "random control": ["random"]}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharex=True, sharey=True)
    grid_l = np.linspace(1, 120, 200)
    for ax, (title, conds) in zip(axes, groups.items()):
        g = df[df.condition.isin(conds)]
        for level in (0.2, 0.4, 0.6):  # iso-S curves: J = S * 2^(L/H)
            j_iso = level * 2 ** (grid_l / config.HALF_LIFE_TOKENS)
            ax.plot(grid_l, j_iso, color=MUTED, lw=0.7, ls="--")
            # Label at the left end, where every iso-S curve is still inside the axes.
            ax.annotate(f"S={level}", (grid_l[0], j_iso[0]), xytext=(2, 3), textcoords="offset points",
                        fontsize=6, color=MUTED)
        ax.scatter(g.n_tokens, g.j, s=10, color=BLUE, alpha=0.5, lw=0)
        _log_x(ax, (1, 3, 10, 30, 100))
        ax.set_ylim(-0.5, 1.05)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("tokens")
        _style(ax)
    axes[0].set_ylabel("J")
    fig.suptitle(f"Every scored explanation; dashed lines = equal S at H = {config.HALF_LIFE_TOKENS:g} tokens", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


ROLE_COLOR = {"method": ORANGE, "baseline": BLUE, "ablation": AQUA, "control": MUTED}


def fig_scoreboard(numbers, path):
    """Side by side (exploratory): held-out J against median length for the method, baselines, the
    random control and the H = inf ablation, all on H4's cross-fit halves; dashed = equal S."""
    rows = numbers["scoreboard"]["rows"]
    rules = [r for r in SCOREBOARD_ORDER if r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    grid_l = np.geomspace(1, 80, 200)
    for level in (0.1, 0.2, 0.3, 0.4, 0.5):  # iso-S curves at the pre-registered H: J = S * 2^(L/H)
        ax.plot(grid_l, level * 2 ** (grid_l / config.HALF_LIFE_TOKENS), color=GRID, lw=0.9, ls="--", zorder=0)
        ax.annotate(f"S={level}", (grid_l[0], level * 2 ** (grid_l[0] / config.HALF_LIFE_TOKENS)), xytext=(2, 2),
                    textcoords="offset points", fontsize=6, color=MUTED)
    placed = []  # points already labelled; a rule on (almost) the same point gets its label stacked above
    for rule in rules:
        r, color = rows[rule], ROLE_COLOR[RULE_ROLE[rule]]
        x, j = max(r["median_tokens"], 1), r["j"]
        ax.errorbar([x], [j["mean"]], yerr=[[j["mean"] - j["lo"]], [j["hi"] - j["mean"]]], fmt="o", color=color,
                    ms=9 if rule == "argmax_s" else 6, lw=1.5, capsize=0, zorder=3)
        k = sum(abs(np.log(x / px)) < 0.08 and abs(j["mean"] - py) < 0.02 for px, py in placed)
        placed.append((x, j["mean"]))
        left = rule == "argmax_s"  # the method's label goes left, clear of the neighbouring pick-by-J error bar
        ax.annotate(RULE_SHORT[rule], (x, j["mean"]), xytext=(-8 if left else 7, -3 + 10 * k), textcoords="offset points",
                    fontsize=7.5, color=INK, ha="right" if left else "left")
    for role, color in ROLE_COLOR.items():
        ax.plot([], [], "o", color=color, label=role)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _log_x(ax, (1, 2, 5, 10, 20, 50))
    ax.set_xlim(1, 80)
    ax.set_ylim(-0.1, 0.8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("median length of the explanation used (o200k tokens), log scale")
    ax.set_ylabel("held-out J (mean, 95% CI)")
    ax.set_title(f"Side by side on H4's cross-fit halves (exploratory); dashed lines = equal S at H = {config.HALF_LIFE_TOKENS:g}",
                 color=INK, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_example_grid(numbers, path):
    """The scorer's answer on every test context of the three example latents, against the ground
    truth: one row per explanation source, one column per context (activating ones first)."""
    examples = numbers["examples"]
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 2.9 * len(examples)), squeeze=False)
    # Cell values: 0 = correct, 1 = wrong, 2 = no parsable answer; top row = ground truth.
    cmap = ListedColormap([AQUA, ORANGE, GRID, INK, "#ffffff"])
    for ax, ex in zip(axes[:, 0], examples):
        truth = [i.startswith("p") for i in ex["ids"]]
        grid = [[3 if t else 4 for t in truth]]
        for e in ex["explanations"]:
            grid.append([2 if p == "?" else int((p == "1") != t) for p, t in zip(e["preds"], truth)])
        ax.imshow(np.array(grid), cmap=cmap, vmin=-0.5, vmax=4.5, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(grid)), ["ground truth (black = fires)"] + [LABELS.get(e["condition"], e["label"])
                                                                          for e in ex["explanations"]], fontsize=7)
        n_pos = sum(truth)
        ax.set_xticks([n_pos / 2 - 0.5, n_pos + (len(truth) - n_pos) / 2 - 0.5],
                      [f"{n_pos} activating test contexts", f"{len(truth) - n_pos} non-activating"], fontsize=8)
        ax.axvline(n_pos - 0.5, color=INK, lw=1)
        ax.axhline(0.5, color=INK, lw=1)
        ax.set_title(f"latent {ex['latent']} ({ex['name']}: {ex['quantile']:.0%} quantile of mean J = {ex['mean_j']:.2f})",
                     fontsize=9, color=INK, loc="left")
        ax.tick_params(length=0)
    handles = [Patch(color=c, label=n) for c, n in ((AQUA, "scorer correct"), (ORANGE, "scorer wrong"),
                                                                       (GRID, "no parsable answer"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Inputs → outputs vs ground truth: the detection scorer's answer per test context", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_figures(df: pd.DataFrame, numbers: dict, fig_dir, summary: bool = False, assets=None) -> None:
    """Every figure; `summary` (main sample only) adds the architecture diagram, X card, poster and
    the H-sweep GIF (graphics.py), which quote reliability and pilot numbers the pilot run lacks."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_conditions(df, fig_dir / "fig1_conditions.png")
    fig_j_vs_length(df, fig_dir / "fig2_j_vs_length.png")
    if set(BUDGET_CONDITIONS) <= set(df.condition):
        fig_budget_curves(df, fig_dir / "fig3_budget_curves.png")
        fig_h_sweep(df, fig_dir / "fig4_h_sweep.png")
        fig_selection(numbers, fig_dir / "fig5_selection.png")
        fig_scoreboard(numbers, fig_dir / "fig6_scoreboard.png")
        fig_example_grid(numbers, fig_dir / "fig7_example_grid.png")
    if summary:
        from .graphics import make_summary_graphics
        make_summary_graphics(df, numbers, fig_dir, *([assets] if assets else []))
