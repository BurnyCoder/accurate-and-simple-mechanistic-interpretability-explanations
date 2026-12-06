"""Summary graphics: architecture diagram, X/Twitter card, poster and the H-sweep animation.

Global context: `figures.make_figures(..., summary=True)` calls `make_summary_graphics` for the
main sample after the analysis figures exist (the poster embeds them). Every number drawn here is
read from numbers.json (`numbers`) or recomputed from the scores frame (`df`), as in figures.py,
so `run.py --phase analyze` regenerates all of them. README, paper and the explorer embed them.
"""

import math
import shutil
import textwrap

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to files, never shown
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from . import config
from .conditions import BUDGET_CONDITIONS
from .figures import AQUA, BLUE, GRID, INK, MUTED, ORANGE, _budget_tokens, _log_x, _style, draw_budget_curves
from .metrics import s_wide

TITLE = "Accurate and simple: length-penalized detection scoring for SAE feature explanations"
AUTHOR = "Libor “Burny” Burian · Hypercurious Lab"
REPO = "github.com/BurnyCoder/accurate-and-simple-mechanistic-interpretability-explanations"
FILL = {"data": "#f1f0ec", "reused": "#e3eefb", "new": "#fde4d8"}  # light fills of MUTED, BLUE, ORANGE
EDGE = {"data": MUTED, "reused": BLUE, "new": ORANGE}
RED = "#c8331e"  # falsified verdicts


# ---------- architecture ----------

def _box(ax, xy, wh, text, kind, fontsize=8.5):
    """A rounded box with centred text; `kind` = data / reused (existing tool, unchanged) / new."""
    ax.add_patch(FancyBboxPatch(xy, *wh, boxstyle="round,pad=0.02,rounding_size=0.08", fc=FILL[kind], ec=EDGE[kind], lw=1.4))
    ax.text(xy[0] + wh[0] / 2, xy[1] + wh[1] / 2, text, ha="center", va="center", fontsize=fontsize, color=INK, linespacing=1.35)
    return {"l": (xy[0], xy[1] + wh[1] / 2), "r": (xy[0] + wh[0], xy[1] + wh[1] / 2),
            "t": (xy[0] + wh[0] / 2, xy[1] + wh[1]), "b": (xy[0] + wh[0] / 2, xy[1])}


def _arrow(ax, a, b, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.08, text, ha="center", va="bottom", fontsize=7, color=MUTED)


def draw_architecture(ax, numbers):
    """The pipeline in four columns, left to right: raw data, per-latent split and negatives,
    explanations and the test set, then scoring down to S. Arrows run between neighbouring
    columns only, so none crosses a box."""
    d, data = numbers["design"], numbers["data"]
    ax.set_xlim(0, 12.0)
    ax.set_ylim(-0.45, 5.25)
    ax.axis("off")
    np_box = _box(ax, (0.1, 3.85), (2.5, 1.3), f"Neuronpedia export\nGPT-2 small · SAE 6-res-jb\n"
                  f"{data['n_latents_total']:,} latents: explanations\n+ activating 17-token contexts", "data")
    owt = _box(ax, (0.1, 2.05), (2.5, 0.95), f"OpenWebText\n{data['negatives']['pool']:,} random\n17-token windows", "data")
    sae = _box(ax, (0.1, 0.3), (2.5, 1.15), "GPT-2 small + SAE (sae_lens)\nkeep windows where the\nlatent's activation is 0", "reused")
    split = _box(ax, (3.0, 3.85), (2.5, 1.3), f"{numbers['n_latents']} random latents;\nper latent: top {d['n_train']} contexts\n"
                 "→ explainers, the rest\n→ test positives", "data")
    negs = _box(ax, (3.0, 0.45), (2.5, 0.85), f"{d['n_test_neg']} verified negatives\nper latent", "data")
    exp1 = _box(ax, (5.9, 4.0), (2.75, 1.15), "Exp 1: existing explanations\nNeuronpedia gpt-3.5-turbo, gpt-4o-mini;\n"
                "top-token baseline;\nrandom-explanation control", "reused", fontsize=8)
    budgets = ", ".join(str(b) for b in d["budgets"])
    exp2 = _box(ax, (5.9, 2.55), (2.75, 1.15), f"Exp 2: Llama-3.1-70B explainer\ndelphi prompt + “about B words”,\n"
                f"B ∈ {{{budgets}}}\n+ unconstrained", "reused", fontsize=8)
    test = _box(ax, (5.9, 0.4), (2.75, 1.3), f"Test set per latent\n{d['n_test_pos']} positives ({d['n_bins']} activation bins)\n"
                f"+ {d['n_test_neg']} negatives", "data")
    scorer = _box(ax, (9.05, 3.85), (2.85, 1.3), f"delphi DetectionScorer\nLlama-3.1-70B, {d['per_prompt']} contexts / prompt\n"
                  f"yes/no per test context\n({d['n_test']} per explanation)", "reused")
    j = _box(ax, (9.05, 2.75), (2.85, 0.7), "balanced accuracy BA\nJ = 2·BA − 1 (0 = chance)", "reused")
    s = _box(ax, (9.05, 1.5), (2.85, 0.85), f"S = max(J, 0) · 2^(−L/H)\nL = tokens (o200k), H = {config.HALF_LIFE_TOKENS:g}",
             "new", fontsize=9.5)
    stats = _box(ax, (9.05, 0.2), (2.85, 0.85), f"H1–H4 tests, bootstrap CIs,\ncross-fit selection among\n"
                 f"{d['n_candidates']} candidates (H4)", "new", fontsize=8)
    _arrow(ax, np_box["r"], split["l"])
    _arrow(ax, owt["b"], sae["t"])
    _arrow(ax, sae["r"], negs["l"])
    _arrow(ax, split["r"], exp1["l"])
    _arrow(ax, split["r"], exp2["l"])
    _arrow(ax, split["b"], (5.9, 1.4))
    ax.text(5.05, 2.45, "positives", fontsize=7, color=MUTED, ha="right")  # just left of the split → test arrow
    _arrow(ax, negs["r"], (5.9, 0.75))
    _arrow(ax, exp1["r"], scorer["l"])
    _arrow(ax, exp2["r"], (9.05, 4.05))
    _arrow(ax, test["r"], (9.05, 3.9))
    _arrow(ax, scorer["b"], j["t"])
    _arrow(ax, j["b"], s["t"])
    _arrow(ax, s["b"], stats["t"])
    ax.legend(handles=[Patch(fc=FILL[k], ec=EDGE[k], label=n) for k, n in
                       (("data", "data"), ("reused", "existing tool, used unchanged"), ("new", "new in this work"))],
              loc="lower center", bbox_to_anchor=(0.38, 0.0), ncol=3, frameon=False, fontsize=8)


def fig_architecture(numbers, path):
    fig, ax = plt.subplots(figsize=(12.4, 5.6))
    draw_architecture(ax, numbers)
    ax.set_title("Pipeline: nothing is trained; one factor turns detection scoring into an accuracy × brevity score",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------- the pre-registered predictions against what was observed ----------

def scorecard(numbers) -> list[dict]:
    """One row per hypothesis: what PREREG predicted, what was observed, and the verdict."""
    d, h1, h2, h3, h4 = numbers["design"], numbers["H1"], numbers["H2"], numbers["H3"], numbers["H4"]
    sb, jb = h3["s_by_budget"], h2["j_by_budget"]
    return [
        {"name": "H1 validity", "supported": h1["supported"],
         "predicted": f"random explanations: |J| < {d['h1_random_tol']:g}; Neuronpedia's: J > 0",
         "observed": f"random J = {h1['random']['mean']:.3f}; Neuronpedia J = {h1['gpt35']['mean']:.2f}–{h1['gpt4omini']['mean']:.2f}"},
        {"name": "H2 accuracy vs length", "supported": h2["supported"],
         "predicted": "J rises from ~2 to ~40 words, with diminishing returns",
         "observed": f"J = {jb['gen_b2']['mean']:.2f} (~2 words) → {jb['gen_b40']['mean']:.2f} (~40 words)"},
        {"name": "H3 (primary) interior optimum", "supported": h3["supported"],
         "predicted": f"a ~5–20-word explanation has the highest S at H = {numbers['half_life']:g}",
         "observed": f"S falls with length: {sb['gen_b2']['mean']:.2f} (~2 words) → {sb['gen_b40']['mean']:.2f} (~40 words)"},
        {"name": "H4 selection by S", "supported": h4["supported"],
         "predicted": f"picks ≥ {d['h4_min_length_reduction']:.0%} shorter than by J, ≤ {d['h4_max_j_loss']:g} J lost",
         "observed": f"{h4['length_reduction']:.0%} shorter, {h4['j_loss_argmaxJ_minus_argmaxS']['mean']:.3f} J lost, "
                     f"+{h4['argmaxS_minus_argminL']['mean']:.2f} J over the shortest"},
    ]


def _verdict(row) -> tuple[str, str]:
    return ("✓ supported", AQUA) if row["supported"] else ("✗ falsified", RED)


def fig_summary_x(df, numbers, path):
    """One 16:9 image for an X/Twitter post: question, formula, the pre-registered scorecard
    (predicted vs observed) and the length curves."""
    fig = plt.figure(figsize=(16, 9))
    _fit(fig, fig.text(0.04, 0.93, TITLE, fontsize=24, weight="bold", color=INK, va="top"), right=0.96)
    fig.text(0.04, 0.855, "Detection scoring rewards accurate explanations of SAE latents, but not short ones. "
             "One factor fixes that:", fontsize=15, color=MUTED, va="top")
    fig.text(0.04, 0.80, r"$S = \max(J, 0)\cdot 2^{-L/H}$", fontsize=34, color=ORANGE, va="top")
    fig.text(0.37, 0.785, f"J = detection accuracy above chance (2·BA − 1)\nL = explanation length in tokens\n"
             f"H = half-life: S halves every H tokens (pre-registered H = {numbers['half_life']:g})",
             fontsize=13, color=INK, va="top", linespacing=1.5)
    fig.text(0.04, 0.635, "Pre-registered predictions vs what we observed", fontsize=16, weight="bold", color=INK)
    y = 0.585
    for row in scorecard(numbers):
        text, color = _verdict(row)
        fig.text(0.04, y, row["name"], fontsize=13.5, weight="bold", color=INK, va="top")
        fig.text(0.04, y - 0.04, "predicted: " + row["predicted"], fontsize=11.5, color=MUTED, va="top")
        fig.text(0.04, y - 0.075, "observed: " + row["observed"], fontsize=11.5, color=INK, va="top")
        fig.text(0.50, y, text, fontsize=14, weight="bold", color=color, va="top", ha="right")
        y -= 0.135
    ax = fig.add_axes([0.58, 0.15, 0.30, 0.48])  # right edge at 0.88 leaves room for the curve labels
    draw_budget_curves(ax, df, fontsize=11)
    ax.set_title(f"Same latents, explanations asked for ~2 … ~40 words ({numbers['n_latents']} latents)", fontsize=12, color=INK)
    fig.text(0.04, 0.05, f"GPT-2 small SAE (6-res-jb) · {numbers['n_latents']} random latents · {numbers['n_explanations']:,} "
             "explanations · delphi detection scorer, Llama-3.1-70B · pre-registered", fontsize=11, color=MUTED)
    fig.text(0.04, 0.02, REPO, fontsize=11, color=MUTED)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------- poster ----------

def _fit(fig, artist, right=0.98):
    """Shrink a text's font size until it ends left of `right` (a fraction of the figure width)."""
    renderer = fig.canvas.get_renderer()
    while artist.get_window_extent(renderer).x1 > right * fig.bbox.width and artist.get_fontsize() > 6:
        artist.set_fontsize(artist.get_fontsize() - 1)


class _Column:
    """Places headings, wrapped text and images top-down in one poster column (figure fractions)."""

    def __init__(self, fig, x, width, top):
        self.fig, self.x, self.w, self.y = fig, x, width, top
        self.fw, self.fh = fig.get_size_inches()
        self.line = 1.0 / self.fh / 72  # one point as a fraction of the figure height

    def _chars(self, size, em=0.6):
        """Characters per line: the column width over ~0.6 em per character (DejaVu Sans)."""
        return int(self.w * self.fw * 72 / (em * size))

    def heading(self, text, color=BLUE, size=34):
        lines = textwrap.wrap(text, self._chars(size, em=0.66))  # bold glyphs are wider
        self.fig.text(self.x, self.y, "\n".join(lines), fontsize=size, weight="bold", color=color, va="top", linespacing=1.15)
        self.y -= (len(lines) * size * 1.15 + 16) * self.line

    def text(self, text, size=21, color=INK, bullet=False, wrap=True):
        """Wrapped text; wrap=False for mathtext, which must stay on one line."""
        lines = textwrap.wrap(text, self._chars(size) - (3 if bullet else 0)) if wrap else [text]
        lines = [("• " if bullet and i == 0 else "   " if bullet else "") + ln for i, ln in enumerate(lines)]
        self.fig.text(self.x, self.y, "\n".join(lines), fontsize=size, color=color, va="top", linespacing=1.3)
        self.y -= (len(lines) * size * 1.3 + 14) * self.line

    def images(self, *paths, gap=0.01):
        """One image at full column width, or several side by side sharing it."""
        w = (self.w - gap * (len(paths) - 1)) / len(paths)
        bottom = self.y
        for k, path in enumerate(paths):
            img = plt.imread(path)
            h = w * img.shape[0] / img.shape[1] * self.fw / self.fh
            ax = self.fig.add_axes([self.x + k * (w + gap), self.y - h, w, h])
            ax.imshow(img, interpolation="lanczos")
            ax.axis("off")
            bottom = min(bottom, self.y - h)
        self.y = bottom - 16 * self.line


def fig_poster(numbers, fig_dir, png_path, pdf_path):
    """A landscape conference poster (A1 proportions) built from the generated figures."""
    d, h3, h4 = numbers["design"], numbers["H3"], numbers["H4"]
    sweep, ex = numbers["exploratory"]["h_sweep"], numbers["exploratory"]
    fig = plt.figure(figsize=(33.1, 23.4))
    _fit(fig, fig.text(0.02, 0.975, TITLE, fontsize=58, weight="bold", color=INK, va="top"))
    fig.text(0.02, 0.928, f"{AUTHOR}   ·   {REPO}", fontsize=30, color=MUTED, va="top")
    fig.add_artist(plt.Line2D([0.02, 0.98], [0.9, 0.9], color=GRID, lw=3))
    c1, c2, c3 = (_Column(fig, x, 0.3, 0.885) for x in (0.02, 0.35, 0.68))

    c1.heading("Motivation")
    c1.text("Sparse autoencoder (SAE) latents get natural-language explanations, graded by detection scoring: an LLM "
            "sees only the explanation and says which text snippets the latent fires on (Paulo et al. 2024). "
            "The score rewards accuracy only. Long explanations cost readers and tools, but are never penalized.")
    c1.heading("Method: one factor")
    c1.text(r"$S = \max(J, 0)\cdot 2^{-L/H}$", size=40, color=ORANGE, wrap=False)
    c1.text(f"J = 2·BA − 1: balanced accuracy above chance (0 = chance, 1 = perfect). L = length in tokens. "
            f"H = half-life: the score halves every H tokens (pre-registered H = {numbers['half_life']:g}).")
    c1.images(fig_dir / "fig0_architecture.png")
    c1.heading("Setup")
    for t in (f"GPT-2 small, SAE 6-res-jb; {numbers['n_latents']} latents sampled at random; nothing is trained.",
              f"Per latent: {d['n_test_pos']} activating + {d['n_test_neg']} verified non-activating test contexts.",
              f"Exp 1: Neuronpedia's explanations, a top-token baseline, a random control. Exp 2: Llama-3.1-70B "
              f"asked for ~{', ~'.join(str(b) for b in d['budgets'])} words.",
              f"delphi's detection scorer (Llama-3.1-70B), {d['per_prompt']} contexts per prompt; 95% bootstrap CIs.",
              "Hypotheses, metrics and tests pre-registered before any results."):
        c1.text(t, bullet=True)

    c2.heading("H1 ✓ the scorer is valid")
    c2.text(f"Random explanations score J = {numbers['H1']['random']['mean']:.3f} (chance); Neuronpedia's "
            f"{numbers['H1']['gpt35']['mean']:.2f}–{numbers['H1']['gpt4omini']['mean']:.2f}.")
    c2.images(fig_dir / "fig1_conditions.png")
    c2.heading("H2 ✓ longer is more accurate")
    c2.text(f"Asking Llama-3.1-70B for ~2 vs ~40 words raises J from {numbers['H2']['j_by_budget']['gen_b2']['mean']:.2f} "
            f"to {numbers['H2']['j_by_budget']['gen_b40']['mean']:.2f}, with diminishing returns (blue curve, below left).")
    c2.heading("H3 ✗ primary hypothesis falsified", color=RED)
    c2.text(f"At H = {numbers['half_life']:g} mean S falls steadily with length "
            f"({h3['s_by_budget']['gen_b2']['mean']:.2f} → {h3['s_by_budget']['gen_b40']['mean']:.2f}): "
            f"the accuracy gained per token is smaller than the length cost.")
    c2.images(fig_dir / "fig3_budget_curves.png", fig_dir / "fig4_h_sweep.png")
    c2.text(f"Exploratory (below right): ~10 words ties ~2 words at H = 40 and is ahead (not significantly, p = "
            f"{sweep['80']['tests']['best_minus_gen_b2']['p_greater']:.3f}) at H = 80. H is a value judgement.", size=19)

    c3.heading("H4 ✓ S works as a selection rule")
    c3.text(f"Choosing among {d['n_candidates']} explanations per latent (cross-fit): {h4['length_reduction']:.0%} shorter "
            f"than by J, {h4['j_loss_argmaxJ_minus_argmaxS']['mean']:.3f} held-out J lost, "
            f"{h4['argmaxS_minus_argminL']['mean']:.3f} J better than picking the shortest.")
    c3.images(fig_dir / "fig6_scoreboard.png")
    c3.heading("Negative results and limits", color=RED)
    for t in (f"No interior optimum at the pre-registered H = {numbers['half_life']:g}.",
              f"A top-token label (`the token \"X\"`) ties Neuronpedia's explanations under S (post hoc).",
              f"Single scores are noisy: split-half within-latent Spearman of J = "
              f"{numbers['reliability_split_half']['spearman_j_within']:.2f}; claims are about means.",
              "One SAE, one scorer family, 17-token contexts, strong activations only.",
              f"In {ex['per_latent_best_intermediate']} of {numbers['n_latents']} latents an intermediate budget wins "
              "(noisy single scores)."):
        c3.text(t, bullet=True, size=20)
    c3.heading("Takeaway")
    c3.text("Multiplying detection scores by 2^(−L/H) is a one-line, library-compatible way to reward brevity. "
            "Choose H deliberately: at H = 20, ~2-word labels win on average.")
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png_path, dpi=50)
    plt.close(fig)


# ---------- animation ----------

def gif_h_sweep(df, path):
    """Exploratory animation: mean S per Exp 2 budget as the half-life H grows (config.H_ANIMATION:
    a log grid from 5 to 160 tokens, then H = inf), with the budget of highest mean S marked. Means only, no CIs."""
    tok = _budget_tokens(df)
    grid = [float(h) for h in np.geomspace(*config.H_ANIMATION)]  # 5 * 2^(k/4): includes 5, 10, 20, 40, 80, 160
    frames = [grid[0]] * 3 + grid + [math.inf] * 6  # hold the first and the last frames
    means = {h: [s_wide(df, h)[c].mean() for c in BUDGET_CONDITIONS] for h in set(frames)}
    top = 1.1 * max(max(m) for m in means.values())
    fig, ax = plt.subplots(figsize=(6.5, 4))

    def draw(h):
        ax.clear()
        m = means[h]
        ax.plot(tok, means[math.inf], ":", color=MUTED, lw=1.2)
        ax.annotate("H = ∞: max(J, 0)", (tok[-1], means[math.inf][-1]), xytext=(-4, 6), textcoords="offset points",
                    ha="right", fontsize=8, color=MUTED)
        ax.plot(tok, m, "-o", color=ORANGE, lw=2.2, ms=6)
        best = int(np.argmax(m))
        ax.plot([tok[best]], [m[best]], "o", ms=16, mfc="none", mec=INK, mew=1.6)
        # Label to the right of the leftmost point and to the left of the rightmost, so it stays inside the axes.
        ha = "left" if best == 0 else "right" if best == len(tok) - 1 else "center"
        ax.annotate(f"highest mean S: ~{config.BUDGETS[best]} words", (tok[best], m[best]),
                    xytext={"left": (10, 12), "right": (-10, 12), "center": (0, 14)}[ha],
                    textcoords="offset points", ha=ha, fontsize=9, color=INK)
        _log_x(ax)
        ax.set_ylim(0, top)
        ax.set_xlabel("median explanation length (o200k tokens), log scale")
        ax.set_ylabel("mean S over latents")
        label = "H = ∞ (no length factor)" if math.isinf(h) else f"H = {h:.3g} tokens" + (
            " (pre-registered)" if math.isclose(h, config.HALF_LIFE_TOKENS) else "")
        ax.set_title(f"Half-life {label}\nexploratory sweep; means over {df.latent.nunique()} latents, no CIs",
                     color=INK, fontsize=10)
        _style(ax)
        fig.tight_layout()

    FuncAnimation(fig, draw, frames=frames).save(path, writer=PillowWriter(fps=4), dpi=80)
    plt.close(fig)


ASSETS = ["fig0_architecture.png", "summary_x.png", "poster.png"]  # copied to docs/assets for the explorer


def make_summary_graphics(df, numbers, fig_dir, assets=config.ROOT / "docs" / "assets") -> None:
    fig_architecture(numbers, fig_dir / "fig0_architecture.png")
    fig_summary_x(df, numbers, fig_dir / "summary_x.png")
    gif_h_sweep(df, fig_dir / "h_sweep.gif")
    fig_poster(numbers, fig_dir, fig_dir / "poster.png", fig_dir / "poster.pdf")
    # GitHub Pages serves docs/ only, so the explorer gets its own copies.
    assets.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        shutil.copyfile(fig_dir / name, assets / name)
