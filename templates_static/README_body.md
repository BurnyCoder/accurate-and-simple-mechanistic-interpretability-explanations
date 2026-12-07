## Pipeline: how the code runs

```mermaid
flowchart LR
    NP[("Neuronpedia export<br/>gpt2-small/6-res-jb<br/>explanations + activating contexts")] --> SPLIT["records.py<br/>top-20 train · 25 test positives"]
    OWT[("OpenWebText windows")] --> NEG["negatives.py<br/>GPT-2 small + sae_lens SAE<br/>keep windows where latent = 0"]
    NEG --> SPLIT
    SPLIT --> EXP1["Exp 1 explanations<br/>gpt-3.5 · gpt-4o-mini · top-token · random"]
    SPLIT --> EXPL["explain.py<br/>delphi DefaultExplainer + word budget<br/>Llama-3.1-70B"]
    EXPL --> EXP2["Exp 2 explanations<br/>~2 · 5 · 10 · 20 · 40 words · unconstrained"]
    EXP1 --> DET["scoring.py<br/>delphi DetectionScorer<br/>Llama-3.1-70B, 5 contexts / call"]
    EXP2 --> DET
    DET --> BA["balanced accuracy → J = 2·BA − 1"]
    BA --> S["length_score.py<br/>S = max(J,0) · 2^(−L/H)"]
    S --> AN["analysis.py · examples.py<br/>tests, CIs, scoreboard, examples"]
    AN --> OUT["figures.py · graphics.py · render.py<br/>figures, GIF, poster, these docs, explorer data"]
```

### What happens when you run it

1. **`download`** lists and downloads Neuronpedia's public export for `gpt2-small/6-res-jb` (73 gzipped JSONL batches, about 200 MB, into `data/raw/`). It then checks which latents are eligible and draws the pre-registered samples (main 200, pilot 10, reliability 50) into `data/processed/`.
2. **`negatives`** loads GPT-2 small and the exact same SAE through `sae_lens`. It first checks that it reproduces Neuronpedia's exported activations. It then streams 4,000 random OpenWebText windows and records, for every sampled latent, the windows on which it is exactly 0.
3. **`score`** has two parts:
   - **Exp 2:** Llama-3.1-70B writes explanations at each word budget, using delphi's explainer prompt and the {{design.n_train}} strongest contexts.
   - **Exp 1 + Exp 2:** delphi's `DetectionScorer` asks Llama-3.1-70B, 5 contexts at a time, which contexts match each explanation.

   Every prompt and response goes, untruncated, to `logs/<timestamp>_<phase>.log` and to the terminal. Every per-context prediction goes to `results/<sample>/scores.jsonl`. Re-running skips finished jobs.
4. **`reliability`** re-scores 50 latents with a new shuffle seed, and again with Llama-3.3-70B as the scorer.
5. **`analyze`** recomputes balanced accuracy with delphi's own metric code, then derives J, L and S. It runs the pre-registered tests, then the exploratory checks: split-half reliability on disjoint contexts, H4 over {{exploratory.h4_split_sensitivity.n_splits}} random cross-fit splits, the side-by-side scoreboard, the concrete examples, and test-set audits (`checks.py`: train/test passage overlap, `<|endoftext|>` positives, activation range) with H1–H4 re-run without the `<|endoftext|>` positives. It writes `results/main/numbers.json`, `figures/*` (PNGs, the H-sweep GIF, the poster PDF) and `docs/data.json` + `docs/contexts.json`, and renders this README, `reports/` and `paper/` from `templates/`. It takes a few minutes.

## How to use the score

The score is one function of a detection result and an explanation's text, so it plugs into any delphi-style pipeline:

```python
from concise_interp.length_score import length_penalized_score, n_tokens, youden_j

j = youden_j(balanced_accuracy)  # e.g. delphi's DetectionScorer balanced accuracy: J = 2·BA − 1
s = length_penalized_score(j, n_tokens(explanation), half_life=20)  # S = max(J, 0) · 2^(−L/H)
```

`half_life=float("inf")` turns the length factor off (S = max(J, 0)). To choose among several explanations of one latent, take the one with the highest S, as H4 does.

## Install and run

You need Linux, or WSL2 on Windows (delphi hard-depends on vLLM, which has [no native Windows support](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html)), [uv](https://docs.astral.sh/uv/), an NVIDIA GPU for the `negatives` phase (it ran on an 8 GB laptop GPU in about 3 minutes), and an [OpenRouter](https://openrouter.ai) API key.

```bash
git clone https://github.com/BurnyCoder/accurate-and-simple-mechanistic-interpretability-explanations
cd accurate-and-simple-mechanistic-interpretability-explanations
cp .env.example .env   # then put your OPENROUTER_API_KEY in .env
```

On WSL2 with the repo on the Windows drive (`/mnt/c/...`), keep the virtual environment on the Linux filesystem. Importing torch and vLLM over `/mnt/c` takes minutes:

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/concise-interp
```

```bash
uv sync
uv run pytest -q
uv run python run.py --phase download
uv run python run.py --phase negatives
uv run python run.py --phase score --sample pilot
uv run python run.py --phase score --sample main
uv run python run.py --phase reliability
uv run python run.py --phase analyze --sample main
```

The paper PDF is built from the rendered `paper/paper.md` with pandoc and xelatex:

```bash
bash scripts/build_paper.sh
```

## Reproducibility

`analyze` alone regenerates every table, figure and number in this README and the paper from the committed `results/` files, with no API calls. `uv run python scripts/independent_check.py` recomputes the headline numbers (Table 1, H2, H3, H4) with a separate implementation and exits with an error if any differs. The processed data (`data/processed/`) and all results are committed, so the analysis reproduces without re-downloading or re-scoring. The API-usage totals and provider counts are read from the run logs, which are not in git; they are kept in `numbers.json`, and the logs are on [Hugging Face](https://huggingface.co/datasets/BurnyCoder/length-penalized-autointerp-gpt2-small/tree/main/logs).

Fixed seeds:

- latent samples: main {{design.seed_main}}, pilot {{design.seed_pilot}}, reliability {{design.seed_reliability}};
- delphi's batch shuffle {{design.shuffle_seed}} ({{design.retest_shuffle_seed}} for the re-test);
- analysis seed {{design.seed_analysis}}, with {{design.n_bootstrap:,}} bootstrap resamples.

`uv.lock` pins every package, and delphi is pinned to a commit (below). Re-scoring cannot be repeated exactly: the scorer endpoint used is no longer offered (see [Technologies](#technologies)).

## Features

- **The score:** `length_score.py`, one function on top of delphi's balanced accuracy, with word and character lengths as alternatives.
- **End-to-end pipeline** (`run.py`):
  - Neuronpedia download and pre-registered samples;
  - verified negatives with GPT-2 small + the SAE;
  - explanations at word budgets;
  - delphi detection scoring through OpenRouter, logging every prompt and response;
  - resumable jobs.
- **Pre-registered analysis:**
  - H1–H4 with bootstrap CIs, Wilcoxon and Holm;
  - cross-fit selection;
  - reliability re-scoring and split-half reliability;
  - test-set audits;
  - an independent re-implementation check of the headline numbers.
- **Docs generated from results:** every number in this README, the paper and the reports is filled from `numbers.json`. One command redraws every figure, the GIF, the poster and the X card.
- **Interactive explorer** ([GitHub Pages](https://burnycoder.github.io/accurate-and-simple-mechanistic-interpretability-explanations/)): an H slider, every latent's explanations ranked by S, and each latent's inputs, outputs and ground truth.
- **Open data:** all scored explanations, predictions and logs on [Hugging Face](https://huggingface.co/datasets/BurnyCoder/length-penalized-autointerp-gpt2-small).

<details>
<summary><b>Repository layout</b></summary>

| Path | What it is |
|---|---|
| `run.py` | Command-line entry point; dispatches to the phases in `src/concise_interp/pipeline.py`. |
| `src/concise_interp/length_score.py` | **The method:** J, L, the length factor, S. |
| `src/concise_interp/{data,negatives,records,baselines,experiment}.py` | Data, verified negatives, delphi records, baselines and controls, jobs. |
| `src/concise_interp/{clients,scoring,explain,jsonl}.py` | delphi's OpenRouter client (with logging), DetectionScorer, DefaultExplainer with a word budget, resumable results. |
| `src/concise_interp/{metrics,stats,hypotheses,analysis,checks}.py` | Per-explanation BA/J/S, statistics, H1–H4, exploratory analyses (incl. the scoreboard), test-set audits. |
| `src/concise_interp/examples.py` | The concrete examples and the explorer's contexts: inputs, outputs and ground truth from the stored predictions. |
| `src/concise_interp/{figures,graphics,render,conditions}.py` | Figures; architecture diagram, X card, poster and GIF; docs rendered from results; condition names and labels. |
| `tests/` | pytest suite. |
| `PREREG.md` | Pre-registration (committed before any results) and its deviations. |
| `templates/`, `templates_static/` | Sources of this README, `reports/` and `paper/`. Every number is a placeholder filled from `results/main/numbers.json`. |
| `results/` | All scored explanations with per-context predictions. `pilot_discarded_old_negatives/` is the discarded first pilot. |
| `scripts/` | `build_paper.sh` (PDF), `publish_hf.sh` (Hugging Face upload), `independent_check.py` (re-implements the headline numbers without the package and compares them with `numbers.json`). |
| `figures/` | Every figure, `h_sweep.gif`, `summary_x.png` (X card), `poster.pdf` / `poster.png`. |
| `reports/`, `paper/`, `docs/` | Experiment reports, paper (Markdown + PDF), GitHub Pages explorer (`index.html`, `data.json`, `contexts.json`, `assets/`) + methodology. |

</details>

## Technologies

- [delphi](https://github.com/EleutherAI/delphi), pinned to commit `4fea06e`: detection scorer, explainer, OpenRouter client, metrics.
- [sae_lens](https://github.com/jbloomAus/SAELens) and [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens): GPT-2 small and the SAE.
- [OpenRouter](https://openrouter.ai): Llama-3.1-70B-Instruct, pinned to the DeepInfra provider (fp8 per [OpenRouter's endpoint list](https://openrouter.ai/api/v1/models/meta-llama/llama-3.1-70b-instruct/endpoints), checked 2026-10-31; no longer listed on 2026-11-22, so new scoring runs need another provider), with Llama-3.3-70B as the alternative scorer.
- [tiktoken](https://github.com/openai/tiktoken) (`o200k_base`) for lengths.
- [Neuronpedia](https://www.neuronpedia.org) exports and [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) for data.
- pandas, SciPy, matplotlib (figures, the [PillowWriter](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html) GIF, the poster) for analysis; pytest for tests; uv for the environment; pandoc + xelatex for the paper PDF.

## Next steps

Mostly drawn from the paper's limitations (§6); the item on choosing H comes from §5, and the last item is a further extension:

- [ ] Re-score with a provider that still serves Llama-3.1-70B-Instruct and check that the main numbers hold (the DeepInfra endpoint used is gone).
- [ ] Other SAEs and subject models, and a scorer from another model family.
- [ ] Sample test contexts over the full activation range, including weak activations, with larger test sets (Paulo et al. use 100 + 100 contexts per latent).
- [ ] Use different models as explainer and scorer, to rule out self-preference.
- [ ] Test the premise: are shorter explanations more useful to people or to downstream analyses?
- [ ] Choose H from user preferences or downstream task performance, per use case, instead of fixing it in advance.
- [ ] Apply the same factor to delphi's other scorers (e.g. fuzzing) and compare.
