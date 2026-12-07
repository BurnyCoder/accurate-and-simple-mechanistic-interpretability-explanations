"""Render README, reports and paper from templates + results/main/numbers.json.

Global context: the user's rule is "every number comes from a script that reads results
files". Templates in templates/ contain placeholders that this module fills:

    {{H3.s_by_budget.gen_b10.mean:.3f}}   dotted path into numbers.json, Python format spec
    {{table:conditions}}                  a generated markdown table (see TABLES)
    {{include:templates_static/x.md}}     another file, rendered the same way (shared text)

`uv run python run.py --phase analyze` calls `render_all()` after the analysis.
"""

import json
import re
from collections import defaultdict
from functools import partial
from pathlib import Path

from . import config
from .conditions import LABELS, ORDER, ROLE, RULE_LABELS, RULE_ROLE, SCOREBOARD_ORDER
from .examples import EXAMPLE_QUANTILES, highlighted

PLACEHOLDER = re.compile(r"\{\{\s*([^}:]+?)\s*(?::([^}]*))?\}\}")


def lookup(numbers: dict, path: str):
    value = numbers
    for key in path.split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def table_conditions(numbers: dict) -> str:
    rows = {r["condition"]: r for r in numbers["conditions"]}
    lines = [f"| explanation source | role | n | mean BA | mean J [95% CI] | median tokens | mean S (H={numbers['half_life']:g}) [95% CI] |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for c in [c for c in ORDER if c in rows]:
        r = rows[c]
        lines.append(f"| {LABELS[c]} | {ROLE[c]} | {r['n']} | {r['ba']:.3f} | {r['j_mean']:.3f} [{r['j_lo']:.3f}, {r['j_hi']:.3f}] "
                     f"| {r['tokens_median']:.0f} | {r['s_mean']:.3f} [{r['s_lo']:.3f}, {r['s_hi']:.3f}] |")
    return "\n".join(lines)


def table_h3(numbers: dict) -> str:
    lines = [f"| comparison (S at H={numbers['half_life']:g}) | mean difference [95% CI] | Wilcoxon p (one-sided) | Holm p |",
             "|---|---:|---:|---:|"]
    for name, t in numbers["H3"]["tests"].items():
        a, b = name.split("_vs_")
        lines.append(f"| ~{a[1:]} words − ~{b[1:]} words | {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | {t['p_greater']:.2g} | {t['p_holm']:.2g} |")
    return "\n".join(lines)


def table_h4(numbers: dict) -> str:
    h4 = numbers["H4"]
    names = {"argmax_j": "pick highest J (plain detection)", "argmax_s": "pick highest S (this method)", "argmin_l": "pick shortest"}
    lines = ["| selection rule | held-out mean J [95% CI] | median tokens |", "|---|---:|---:|"]
    for r, name in names.items():
        j = h4["j"][r]
        lines.append(f"| {name} | {j['mean']:.3f} [{j['lo']:.3f}, {j['hi']:.3f}] | {h4['median_tokens'][r]:.1f} |")
    return "\n".join(lines)


def table_h_sweep(numbers: dict) -> str:
    sweep = numbers["exploratory"]["h_sweep"]
    conds = [c for c in ORDER if c in sweep["20"]["mean_s"]]
    lines = ["| H (tokens) | " + " | ".join(LABELS[c] for c in conds) + " | best budget |",
             "|---|" + "---:|" * len(conds) + "---|"]
    for h, v in sweep.items():
        lines.append(f"| {'∞ (no length factor: max(J, 0))' if h == 'inf' else h} | " + " | ".join(f"{v['mean_s'][c]:.3f}" for c in conds)
                     + f" | ~{v['best_budget'][5:]} words |")
    return "\n".join(lines)


def table_reliability(numbers: dict) -> str:
    # Short labels: long ones wrap into tall rows, and in the PDF a tall longtable pushed the next
    # figure and heading off the page.
    # pandoc sizes the PDF's columns by the dash counts of the separator row.
    lines = ["| second scoring (Spearman) | contexts | latents | expl. | J pooled | S pooled | J within | S within |",
             "|" + "-" * 24 + "|" + "-" * 14 + "|" + "|".join(["-" * 7 + ":"] * 6) + "|"]
    for key, name, contexts in (
            ("reliability_retest", "new shuffle seed (43)", "same 50"),
            ("reliability_altscorer", "Llama-3.3-70B scorer", "same 50"),
            ("reliability_split_half", "other half of contexts", "disjoint 25/25")):
        if key in numbers:
            r = numbers[key]
            lines.append(f"| {name} | {contexts} | {r['n_latents']} | {r['n_explanations']} | {r['spearman_j']:.3f} "
                         f"| {r['spearman_s']:.3f} | {r['spearman_j_within']:.3f} | {r['spearman_s_within']:.3f} |")
    return "\n".join(lines)


def table_providers(numbers: dict) -> str:
    """Which OpenRouter providers served each run's calls (counted from the logs' META lines)."""
    lines = ["| phase | output | provider: calls |", "|---|---|---|"]
    for phase in ("score", "reliability"):
        for output, counts in numbers["api_usage"][phase]["providers"].items():
            lines.append(f"| {phase} | `{output}` | " + ", ".join(f"{p}: {n}" for p, n in counts.items()) + " |")
    return "\n".join(lines)


def md_cell(text: str) -> str:
    """Plain text for a markdown table cell: one line, and characters that GitHub or pandoc would
    read as markup (table pipes, emphasis, HTML tags, math dollars, entities) backslash-escaped."""
    return re.sub(r"([\\`*_\[\]<>|~$&])", r"\\\1", " ".join(text.split()))


def md_code(text: str) -> str:
    """Inline code for arbitrary text: the backtick fence is longer than any backtick run inside,
    and padded when the text starts or ends with a backtick (CommonMark code-span rules)."""
    fence = "`" * (max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _ci(x: dict, sign: str = "") -> str:
    return f"{x['mean']:{sign}.3f} [{x['lo']:{sign}.3f}, {x['hi']:{sign}.3f}]"


def _direction(diff: dict, more: str, less: str, same: str) -> str:
    """Words for a paired difference from its 95% CI: above 0, below 0, or not distinguishable."""
    return more if diff["lo"] > 0 else less if diff["hi"] < 0 else same


def table_scoreboard(numbers: dict) -> str:
    """Exploratory side-by-side: the method, baselines, control and ablation on H4's cross-fit halves."""
    rows, h = numbers["scoreboard"]["rows"], numbers["half_life"]
    method_len = rows["argmax_s"]["median_tokens"]
    lines = [f"| rule | role | held-out J [95% CI] | held-out S (H={h:g}) [95% CI] | median tokens "
             "| J − method [95% CI] | compared with the method |",
             # Dash counts set pandoc's relative column widths in the PDF (pipe_tables); GitHub ignores them.
             "|" + "|".join("-" * n + ":" * right for n, right in ((20, 0), (11, 0), (15, 1), (15, 1), (7, 1), (15, 1), (20, 0))) + "|"]
    for rule in [r for r in SCOREBOARD_ORDER if r in rows]:
        r = rows[rule]
        if rule == "argmax_s":
            diff, words = "—", "—"
        else:
            length = "longer" if r["median_tokens"] > method_len else "shorter" if r["median_tokens"] < method_len else "same length"
            words = ", ".join((_direction(r["j_minus_method"], "more accurate", "less accurate", "accuracy not distinguishable"),
                               length, _direction(r["s_minus_method"], "higher S", "lower S", "S not distinguishable")))
            diff = _ci(r["j_minus_method"], "+")
        name = f"**{RULE_LABELS[rule]}**" if rule == "argmax_s" else RULE_LABELS[rule]
        lines.append(f"| {name} | {RULE_ROLE[rule]} | {_ci(r['j'])} | {_ci(r['s'])} | {r['median_tokens']:.1f} | {diff} | {words} |")
    return "\n".join(lines)


RUN_PURPOSE = {
    "pilot_discarded": "Debugging pilot with Neuronpedia's zero-activation rows as negatives; discarded once they turned out "
                       "to be near-duplicates (PREREG deviation 2).",
    "pilot": "Debugging pilot: the discarded pilot's explanations re-scored with the verified negatives; no claim uses it.",
    "main": "Every pre-registered hypothesis (H1–H4) and every exploratory analysis.",
    "retest": "Reliability: the same explanations and contexts, a new batch shuffle.",
    "altscorer": "Reliability: the same explanations and contexts, a different scorer model."}


def table_run_matrix(numbers: dict) -> str:
    """Every scoring run and how it differs (counts, scorer and seed read from its results file)."""
    d = numbers["design"]
    sample = {"pilot_discarded": f"pilot (seed {d['seed_pilot']})", "pilot": f"pilot (seed {d['seed_pilot']})",
              "main": f"main (seed {d['seed_main']})", "retest": f"reliability (seed {d['seed_reliability']}, inside main)",
              "altscorer": f"reliability (seed {d['seed_reliability']}, inside main)"}
    lines = ["| run | results file | latent sample | latents | explanations scored | sources | scorer | batch-shuffle seed | purpose |",
             "|---|---|---|---:|---:|---:|---|---:|---|"]
    for r in numbers["runs"]:
        lines.append(f"| {r['run']} | `{r['file']}` | {sample[r['run']]} | {r['latents']} | {r['explanations']} | {r['conditions']} "
                     f"| {r['scorer']} | {r['shuffle_seed']} | {RUN_PURPOSE[r['run']]} |")
    return "\n".join(lines)


def _mark(pred: str, activating: bool) -> str:
    return "?" if pred == "?" else "✓" if (pred == "1") == activating else "✗"


def table_example(numbers: dict, name: str) -> str:
    """One concrete example (examples.py): inputs, every source's output, and ground truth."""
    ex = next(e for e in numbers["examples"] if e["name"] == name)
    d, h = numbers["design"], ex["half_life"]
    test = {t["id"]: t for t in ex["test"]}
    picks = defaultdict(list)
    for rule, cond in ex["picks"].items():
        picks[cond].append({"argmax_s": "max S (method)", "argmax_j": "max J", "argmin_l": "shortest"}[rule])
    url = f"https://www.neuronpedia.org/{config.MODEL_ID}/{config.SOURCE_ID}/{ex['latent']}"
    out = [f"**Latent {ex['latent']}** ([Neuronpedia page]({url})): mean J over the nine non-random sources = "
           f"{ex['mean_j']:.2f}, the {ex['quantile']:.0%} quantile over latents.", "",
           f"*Input.* The Llama-3.1-70B explainer (Exp 2) saw the latent's {d['n_train']} strongest contexts (Neuronpedia's "
           f"explanations were written from Neuronpedia's own top activations). The {len(ex['train'])} strongest are "
           "shown, with the peak token in `<<…>>` and its activation as a share of the latent's top activation:", ""]
    out += [f"{k}. {md_code(highlighted(c))} ({c['act']:.2f})" for k, c in enumerate(ex["train"], 1)]
    out += ["", f"*Outputs.* Every source's explanation, scored on the same {d['n_test']} test contexts. "
            f"*Picked by* marks the candidate (of {d['n_candidates']}) each H4 rule would choose here, judged on all "
            f"{d['n_test']} contexts (not the cross-fit H4 numbers).", "",
            f"| source | role | explanation | L | J | S (H={h:g}) | S (H=∞) | picked by |",
            "|" + "|".join("-" * n + ":" * right for n, right in ((18, 0), (11, 0), (40, 0), (4, 1), (5, 1), (8, 1), (8, 1), (15, 0))) + "|"]
    out += [f"| {e['label']} | {e['role']} | {md_cell(e['explanation'])} | {e['n_tokens']} | {e['j']:.2f} | {e['s']:.3f} "
            f"| {e['s_inf']:.3f} | {', '.join(picks.get(e['condition'], []))} |" for e in ex["explanations"]]
    n_pos = sum(tid.startswith("p") for tid in ex["shown"])  # shown = positives first, then negatives
    names = [(f"P{k}" if k <= n_pos else f"N{k - n_pos}", tid) for k, tid in enumerate(ex["shown"], 1)]
    out += ["", f"*Ground truth vs the scorer.* {n_pos} activating test contexts (one per activation bin, strongest "
            f"first) and the first {len(names) - n_pos} non-activating ones:", ""]
    for label, tid in names:
        t = test[tid]
        state = f"fires, {t['act']:.2f} of top" if t["activating"] else "does not fire"
        out.append(f"- **{label}** ({state}): {md_code(highlighted(t))}")
    idx = {tid: k for k, tid in enumerate(ex["ids"])}
    out += ["", "| source | " + " | ".join(n for n, _ in names) + " | hit rate | false-alarm rate |",
            "|" + "-" * 30 + "|" + ":--:|" * len(names) + "-" * 9 + ":|" + "-" * 11 + ":|"]  # widths for pandoc, as above
    for e in ex["explanations"]:
        marks = [_mark(e["preds"][idx[tid]], test[tid]["activating"]) for _, tid in names]
        out.append(f"| {e['label']} | " + " | ".join(marks) + f" | {e['tpr']:.2f} | {e['fpr']:.2f} |")
    out += ["", f"✓ = the scorer answered correctly, ✗ = wrongly, ? = no parsable answer. Hit and false-alarm rates are over "
            f"all {d['n_test_pos']} activating and {d['n_test_neg']} non-activating test contexts (parsed answers); "
            "J = hit rate − false-alarm rate."]
    return "\n".join(out)


TABLES = {"conditions": table_conditions, "h3": table_h3, "h4": table_h4, "h_sweep": table_h_sweep,
          "reliability": table_reliability, "providers": table_providers, "scoreboard": table_scoreboard,
          "run_matrix": table_run_matrix,
          **{f"example_{name}": partial(table_example, name=name) for name in EXAMPLE_QUANTILES}}


def render(template: str, numbers: dict) -> str:
    def fill(match):
        path, spec = match.group(1), match.group(2)
        if path == "table":
            return TABLES[spec](numbers)
        if path == "include":
            return render((config.ROOT / spec).read_text(encoding="utf-8"), numbers)
        value = lookup(numbers, path)
        return format(value, spec) if spec else str(value)
    return PLACEHOLDER.sub(fill, template)


def load_numbers(sample: str = "main") -> dict:
    """The sample's numbers.json, plus the pilot runs' own numbers under "pilot" and "pilot_discarded"."""
    numbers = json.loads((config.RESULTS_DIR / sample / "numbers.json").read_text())
    # The pilot report, the paper's appendix and the README's run matrix cite the (debugging-only)
    # pilot runs' own numbers, including the discarded first run that was seen before PREREG deviation 2.
    for key, folder in (("pilot", "pilot"), ("pilot_discarded", "pilot_discarded_old_negatives")):
        path = config.RESULTS_DIR / folder / "numbers.json"
        if path.exists():
            numbers[key] = json.loads(path.read_text())
    return numbers


def render_all(sample: str = "main") -> list[Path]:
    """templates/<path> -> <path> for every template file (README.md, paper/, reports/)."""
    numbers = load_numbers(sample)
    written = []
    for tpl in sorted((config.ROOT / "templates").rglob("*.md")):
        target = config.ROOT / tpl.relative_to(config.ROOT / "templates")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render(tpl.read_text(encoding="utf-8"), numbers), encoding="utf-8")
        written.append(target)
    return written
