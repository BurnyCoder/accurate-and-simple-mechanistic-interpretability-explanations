"""Concrete examples: what the explainer saw, what each source wrote, and how the scorer did.

Global context: README, paper and the GitHub Pages explorer show real inputs and outputs next to
the ground truth. `analysis.run_analysis` calls `build_examples` (stored in numbers.json, rendered
by `render.table_example`) and `explorer_contexts` (docs/contexts.json). Everything is read from
the pre-registered split (`experiment.prepare_records`) and the stored predictions in scores.jsonl,
so nothing here calls an LLM. Splits are passed in duck-typed (train, test_pos, test_neg), so this
module does not import delphi or torch.
"""

import random

import pandas as pd

from . import config
from .conditions import CANDIDATES, LABELS, ORDER, ROLE
from .length_score import length_penalized_score

# Which latents are shown: fixed quantiles of per-latent difficulty (see pick_example_latents).
EXAMPLE_QUANTILES = {"hard": 0.1, "typical": 0.5, "easy": 0.9}
N_TRAIN_SHOWN = 5  # strongest train contexts shown as the explainer's input (it saw config.N_TRAIN)
SHOWN_POS_STEP = config.N_TEST_POS // config.N_QUANTILE_BINS  # p0, p5, ...: one per activation bin
N_NEG_SHOWN = config.N_QUANTILE_BINS  # n0..n4: as many negatives as positives shown


def label(condition: str) -> str:
    """Table label of a condition; Neuronpedia's few human explanations are human0, human1, ..."""
    return "human (Neuronpedia)" if condition.startswith("human") else LABELS[condition]


def _clean(text: str) -> str:
    """Make control characters visible as escapes, so one context stays on one line everywhere."""
    return text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def context_parts(row: dict, top_activation: float) -> dict:
    """A 17-token context split around its peak-activation token, plus that activation as a share
    of the latent's top train activation. Zero rows (negatives) have no peak: everything is `pre`."""
    tokens = [_clean(t) for t in row["tokens"]]
    if row["maxValue"] <= 0:
        return {"pre": "".join(tokens), "peak": "", "post": "", "act": 0.0}
    i = row["values"].index(max(row["values"]))
    return {"pre": "".join(tokens[:i]), "peak": tokens[i], "post": "".join(tokens[i + 1:]),
            "act": round(float(row["maxValue"]) / top_activation, 4)}


def highlighted(part: dict) -> str:
    """Context text with the peak token in `<<...>>`, the marker delphi's explainer prompt uses."""
    return part["pre"] + (f"<<{part['peak']}>>" if part["peak"] else "") + part["post"]


def sample_order(split) -> list[str]:
    """Sample ids in split order, as records.sample_ids_for assigns them: p0..p24, then n0..n24."""
    return [f"p{i}" for i in range(len(split.test_pos))] + [f"n{i}" for i in range(len(split.test_neg))]


def latent_contexts(split) -> dict:
    """The explainer's strongest train contexts and every test context with its ground truth."""
    top = float(split.train[0]["maxValue"])
    train = [context_parts(r, top) for r in split.train[:N_TRAIN_SHOWN]]
    test = [{"id": f"p{i}", "activating": True, "bin": q, **context_parts(r, top)} for i, (q, r) in enumerate(split.test_pos)]
    test += [{"id": f"n{i}", "activating": False, "bin": None, **context_parts(r, top)} for i, r in enumerate(split.test_neg)]
    return {"train": train, "test": test}


def prediction_string(samples: list[dict], ids: list[str]) -> str:
    """The scorer's answers in `ids` order: 1 = "fires here", 0 = "does not", ? = no parsable answer."""
    pred = {s["id"]: s["prediction"] for s in samples}
    return "".join("?" if pred.get(i) is None else str(int(pred[i])) for i in ids)


def rates(samples: list[dict]) -> dict:
    """Hit rate on activating and false-alarm rate on non-activating contexts (parsed answers only)."""
    out = {}
    for name, activating in (("tpr", True), ("fpr", False)):
        valid = [s["prediction"] for s in samples if s["activating"] == activating and s["prediction"] is not None]
        out[name] = sum(valid) / len(valid) if valid else float("nan")
    return out


def pick_example_latents(df: pd.DataFrame) -> dict[str, int]:
    """Latents at the 10th, 50th and 90th percentile of difficulty: mean J over the nine
    non-random sources, over latents where all nine have a J. Ties go to the lower latent id and
    the index is q·(n−1) rounded half up, so the choice is fixed by the data, not picked by hand."""
    conds = [c for c in ORDER if c != "random"]
    j = df[df.condition.isin(conds)].pivot_table(index="latent", columns="condition", values="j", aggfunc="first")
    mean_j = j.reindex(columns=conds).dropna().mean(axis=1)
    ordered = sorted(mean_j.items(), key=lambda kv: (kv[1], kv[0]))
    return {name: int(ordered[int(q * (len(ordered) - 1) + 0.5)][0]) for name, q in EXAMPLE_QUANTILES.items()}


def build_examples(df: pd.DataFrame, splits: dict, half_life: float = config.HALF_LIFE_TOKENS) -> list[dict]:
    """For each example latent: inputs (train contexts), outputs (every source's explanation with
    J, L, S and S at H = inf), the 10 shown test contexts with ground truth, the scorer's answers on
    all 50, and which candidate each H4 rule would pick on all 50 contexts (not cross-fit)."""
    from .hypotheses import pick  # imports delphi's metrics; render.py imports this module without it

    examples = []
    for name, latent in pick_example_latents(df).items():
        split, rows = splits[latent], df[df.latent == latent]
        ctx = latent_contexts(split)
        ids = sample_order(split)
        shown = [f"p{i}" for i in range(0, len(split.test_pos), SHOWN_POS_STEP)] + [f"n{i}" for i in range(N_NEG_SHOWN)]
        order = {c: k for k, c in enumerate(ORDER)}
        expl = []
        for r in sorted(rows.to_dict("records"), key=lambda r: (order.get(r["condition"], len(order)), r["condition"])):
            expl.append({"condition": r["condition"], "label": label(r["condition"]),
                         "role": ROLE.get(r["condition"], "existing"), "explanation": r["explanation"].strip(),
                         "j": r["j"], "n_tokens": int(r["n_tokens"]), "s": r["s"],
                         "s_inf": length_penalized_score(r["j"], r["n_tokens"], float("inf")),
                         "preds": prediction_string(r["samples"], ids), **rates(r["samples"])})
        # H4's rules on all 50 contexts, over H4's candidates, in a fixed (seeded) order for exact ties.
        cands = sorted((e for e in expl if e["condition"] in CANDIDATES), key=lambda e: e["condition"])
        random.Random(f"{config.SEED_ANALYSIS}-{latent}-ties").shuffle(cands)
        picks = {rule: pick(cands, rule)["condition"] for rule in ("argmax_s", "argmax_j", "argmin_l")}
        examples.append({"name": name, "quantile": EXAMPLE_QUANTILES[name], "latent": latent,
                         "mean_j": float(rows[rows.condition.isin([c for c in ORDER if c != "random"])].j.mean()),
                         "half_life": half_life, "ids": ids, "shown": shown, **ctx, "explanations": expl, "picks": picks})
    return examples


def explorer_contexts(df: pd.DataFrame, splits: dict) -> dict:
    """docs/contexts.json: per latent, the contexts and every explanation's answers on them, so the
    explorer can show inputs, outputs and ground truth for any latent (loaded only when needed)."""
    out = {}
    for latent, rows in df.groupby("latent"):
        split = splits[int(latent)]
        ids = sample_order(split)
        out[str(int(latent))] = {**latent_contexts(split), "preds": {r["condition"]: prediction_string(r["samples"], ids)
                                                                    for r in rows.to_dict("records")}}
    return out
