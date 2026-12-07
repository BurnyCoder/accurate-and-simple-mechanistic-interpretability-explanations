# Accurate and simple mechanistic-interpretability explanations

<!-- Generated from templates/README.md by `uv run python run.py --phase analyze --sample main`.
     Every number below is filled from results/main/numbers.json; edit the template, not this file. -->

**Length-penalized detection scoring for sparse-autoencoder (SAE) feature explanations: a score that rewards explanations for being both accurate and short.**

**[Paper (PDF)](paper/paper.pdf)** · [Poster (PDF)](figures/poster.pdf) · [Interactive explorer](https://burnycoder.github.io/accurate-and-simple-mechanistic-interpretability-explanations/) · [Reports](reports/) · [Methodology](docs/methodology.md) · [Pre-registration](PREREG.md) · [Scored data on Hugging Face](https://huggingface.co/datasets/BurnyCoder/length-penalized-autointerp-gpt2-small) ([collection](https://huggingface.co/collections/BurnyCoder/accurate-and-simple-interpretability-explanations-6ae2bbf0e413a206073deb4e))

![The whole study in one image: the score, the pre-registered predictions against what was observed, and how J and S change with explanation length](figures/summary_x.png)

## TL;DR

**In plain words.** Language models contain internal "detectors" (SAE features) that switch on for particular patterns in text, and each detector gets a short written label. The usual way to grade a label is a quiz: another AI reads only the label and guesses which text snippets switch the detector on. The quiz rewards accurate labels but never penalizes long ones. We added one factor that halves the grade for every {{half_life:g}} tokens of label length (a token is about {{exploratory.unit_robustness_spearman.words_per_token:.2f}} words in these labels), and tested it on {{n_latents}} detectors of GPT-2 small:

- ✅ Used to *choose* the best of several labels, it picks labels {{H4.length_reduction:.0%}} shorter and loses little accuracy.
- ❌ Our main prediction was wrong: at the strength we fixed in advance, a medium-length label does not score best on average; ~2-word labels do.

**For experts.** `S = max(J, 0) · 2^(−L/H)` on top of delphi's detection score (J = 2·BA − 1, L = o200k tokens, pre-registered H = {{half_life:g}}). Setup: GPT-2 small `6-res-jb`, {{n_latents}} random latents, Neuronpedia's explanations plus Llama-3.1-70B explanations at {{design.budgets.0}}–{{design.budgets.4}}-word budgets, delphi's `DetectionScorer` (Llama-3.1-70B) on {{design.n_test_pos}} activating + {{design.n_test_neg}} verified non-activating contexts per latent. Pre-registered results:

- H1 (validity) supported.
- H2 (J rises with length, diminishing returns) supported.
- **H3 (primary: interior optimum of mean S at H = {{half_life:g}}) falsified:** mean S falls monotonically with length.
- H4 (cross-fit selection by S) supported: {{H4.length_reduction:.0%}} shorter picks than by J, at a cost of {{H4.j_loss_argmaxJ_minus_argmaxS.mean:.3f}} held-out J.

Nothing is trained. The API calls cost US${{api_usage.score.cost_usd:.2f}} for the main run plus US${{api_usage.reliability.cost_usd:.2f}} for the reliability re-scoring.

## At a glance

### Motivation

Detection scoring ([Paulo et al. 2024](https://arxiv.org/abs/2410.13928)) is a widely used way to score SAE feature explanations. It is implemented in EleutherAI's [delphi](https://github.com/EleutherAI/delphi), and SAEBench's autointerp metric is a detection-style score similar to it ([Karvonen et al. 2025](https://arxiv.org/abs/2503.09532), §3.2.2). An LLM gets only the explanation and must say which of 5 text snippets the feature fires on. That score rewards accuracy only; Paulo et al. note that "current scoring methods do not account for interpretation length" (§5). Yet a human reader, or a downstream circuit analysis, pays for every extra word of an explanation. That is the premise of this project; we did not test it ([paper §6](paper/paper.pdf)).

### How the score works

This repo adds one factor:

```
S = max(J, 0) · 2^(−L / H)
J = 2·balanced_accuracy − 1      (0 = chance, 1 = perfect; Youden's J, Youden 1950)
L = explanation length in tokens (tiktoken o200k_base)
H = half-life: the score halves every H tokens (pre-registered: 20)
```

In log space, `log S = log J − (ln 2 / H)·L`: a constant cost per token, a fit-versus-length trade-off analogous to minimum description length ([Rissanen 1978](https://doi.org/10.1016/0005-1098(78)90005-5)). Nothing is trained; the only local model run is a GPT-2 small + SAE forward pass that verifies the negatives:

- Explanations and activating contexts come from [Neuronpedia's public export](https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/index.html) for GPT-2 small (`6-res-jb`, [Bloom 2024](https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD/open-source-sparse-autoencoders-for-all-residual-stream)).
- Non-activating contexts are random OpenWebText windows on which the same SAE is verified to be 0.
- delphi's scorer runs unmodified, and its explainer prompt gets one appended length sentence, with Llama-3.1-70B-Instruct via OpenRouter, the explainer and scorer model of Paulo et al. (§3.2, App. F).

Everything was pre-registered in [PREREG.md](PREREG.md) before any results existed.

![Architecture: Neuronpedia data and verified negatives feed delphi's detection scorer; the length factor turns its J into S](figures/fig0_architecture.png)

### What is new

- **A length-aware autointerp score.** The existing scores do not penalize length: explain-then-simulate ([Bills et al. 2023](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html)), detection, fuzzing and the other scorers of [Paulo et al. (2024)](https://arxiv.org/abs/2410.13928), and SAEBench's LLM judge ([Karvonen et al. 2025](https://arxiv.org/abs/2503.09532)). [van der Ben et al. (2026)](https://arxiv.org/abs/2607.19386) cap explanations at ten words in an appendix, but their score does not count length. S is a one-line extension of detection that does.
- **A fit-plus-length trade-off on the text explanation itself.** S has a single interpretable exchange rate, H. MDL-SAEs ([Ayonrinde, Pearce and Sharkey 2024](https://arxiv.org/abs/2410.11179)) instead compare SAEs by the bits of their latent codes, with accuracy as a constraint. In S, accuracy is a multiplicative factor.
- **Brevity rewarded on purpose.** This is the opposite of length-*controlled* LLM judging ([Dubois et al. 2024](https://arxiv.org/abs/2404.04475)), which removes a judge's preference for longer answers.
- **A pre-registered test, with its negative result.** {{n_latents}} random latents; non-activating contexts verified with the SAE itself; held-out (cross-fit) evaluation of selection. The primary hypothesis was falsified, and we report it.

[Features](#features) and [technologies](#technologies) are listed further down.

### Poster

<a href="figures/poster.pdf"><img src="figures/poster.png" width="560" alt="Conference poster summarizing motivation, method, results H1-H4 and limitations"></a>

## Highlights

{{data.n_latents_total}} latents in the SAE; {{n_latents}} sampled at random; {{n_explanations}} explanations scored; {{api_usage.score.calls}} LLM calls in the main run (US${{api_usage.score.cost_usd:.2f}}), plus {{api_usage.reliability.calls}} for the reliability re-scoring (US${{api_usage.reliability.cost_usd:.2f}}).

- ✅ **The base scorer passes the validity check (H1).**
  - Random explanations (another latent's explanation) score J = {{H1.random.mean:.3f}} [{{H1.random.lo:.3f}}, {{H1.random.hi:.3f}}], about chance (the CI lies just below 0, within the pre-registered ±0.05).
  - Neuronpedia's gpt-4o-mini explanations score J = {{H1.gpt4omini.mean:.3f}} [{{H1.gpt4omini.lo:.3f}}, {{H1.gpt4omini.hi:.3f}}], and its gpt-3.5-turbo explanations {{H1.gpt35.mean:.3f}}.
- ✅ **Longer explanations are more accurate, with diminishing returns.**
  - When Llama-3.1-70B is asked for ~2 vs ~40 words, J goes from {{H2.j_by_budget.gen_b2.mean:.3f}} to {{H2.j_by_budget.gen_b40.mean:.3f}} (+{{H2.rise_b40_minus_b2.mean:.3f}} [{{H2.rise_b40_minus_b2.lo:.3f}}, {{H2.rise_b40_minus_b2.hi:.3f}}]).
  - The gain per word is larger from 2→10 words than from 10→40.
- ❌ **Primary hypothesis falsified: at the pre-registered H = 20 there is no interior optimum.**
  - Mean S *decreases* steadily with length: {{H3.s_by_budget.gen_b2.mean:.3f}} (~2 words) > {{H3.s_by_budget.gen_b5.mean:.3f}} > {{H3.s_by_budget.gen_b10.mean:.3f}} > {{H3.s_by_budget.gen_b20.mean:.3f}} > {{H3.s_by_budget.gen_b40.mean:.3f}} (~40 words).
  - At H = 20, the accuracy gained per extra token is smaller than the length cost, so on average the shortest explanation wins.
  - In an exploratory (not pre-registered) sweep, ~10 words ties ~2 words at H = 40. At H = 80 its mean is higher than ~2 words', +{{exploratory.h_sweep.80.tests.best_minus_gen_b2.mean:.3f}} [{{exploratory.h_sweep.80.tests.best_minus_gen_b2.lo:.3f}}, {{exploratory.h_sweep.80.tests.best_minus_gen_b2.hi:.3f}}], but the one-sided Wilcoxon p is {{exploratory.h_sweep.80.tests.best_minus_gen_b2.p_greater:.4f}}: not significant, uncorrected and post hoc.
  - This is about the mean. Per latent, the shortest budget has the highest S for {{exploratory.per_latent_best_budget.gen_b2}} of {{n_latents}} latents and an intermediate one for {{exploratory.per_latent_best_intermediate}}, though single-explanation scores are noisy.
- ✅ **The length factor works as a selection rule.**
  - Among 8 candidate explanations per latent, picking by S instead of plain detection J gives explanations {{H4.length_reduction:.0%}} shorter (median {{H4.median_tokens.argmax_s:.1f}} vs {{H4.median_tokens.argmax_j:.1f}} tokens).
  - The held-out J loss is only {{H4.j_loss_argmaxJ_minus_argmaxS.mean:.3f}} [{{H4.j_loss_argmaxJ_minus_argmaxS.lo:.3f}}, {{H4.j_loss_argmaxJ_minus_argmaxS.hi:.3f}}]: about {{H4.j.argmax_s.mean:.3f}} vs {{H4.j.argmax_j.mean:.3f}}.
  - Picking by S beats "pick the shortest" by {{H4.argmaxS_minus_argminL.mean:.3f}} J. Selection and evaluation used disjoint halves of the test snippets.
  - Re-run on {{exploratory.h4_split_sensitivity.n_splits}} random half-splits (consecutive seeds from 0, including the pre-registered one), all three criteria hold in {{exploratory.h4_split_sensitivity.n_supported}} (exploratory).
- 🔎 **The laziest baseline is competitive.**
  - `the token "X"` (median {{by_condition.top_token.tokens_median:.0f}} tokens) gets J = {{by_condition.top_token.j_mean:.3f}}. That is not distinguishable from gpt-3.5-turbo's {{by_condition.gpt35.j_mean:.3f}} (paired difference {{exploratory.top_token_vs_existing.minus_gpt35_J.mean:+.3f}} [{{exploratory.top_token_vs_existing.minus_gpt35_J.lo:+.3f}}, {{exploratory.top_token_vs_existing.minus_gpt35_J.hi:+.3f}}]) and below gpt-4o-mini's {{by_condition.gpt4omini.j_mean:.3f}} ({{exploratory.top_token_vs_existing.minus_gpt4omini_J.mean:+.3f}} [{{exploratory.top_token_vs_existing.minus_gpt4omini_J.lo:+.3f}}, {{exploratory.top_token_vs_existing.minus_gpt4omini_J.hi:+.3f}}]).
  - Under S it scores {{by_condition.top_token.s_mean:.3f}}, not distinguishable from gpt-3.5-turbo ({{by_condition.gpt35.s_mean:.3f}}; {{exploratory.top_token_vs_existing.minus_gpt35_S.mean:+.3f}} [{{exploratory.top_token_vs_existing.minus_gpt35_S.lo:+.3f}}, {{exploratory.top_token_vs_existing.minus_gpt35_S.hi:+.3f}}]) or from gpt-4o-mini ({{by_condition.gpt4omini.s_mean:.3f}}; {{exploratory.top_token_vs_existing.minus_gpt4omini_S.mean:+.3f}} [{{exploratory.top_token_vs_existing.minus_gpt4omini_S.lo:+.3f}}, {{exploratory.top_token_vs_existing.minus_gpt4omini_S.hi:+.3f}}]). These comparisons are post hoc.
- 🔁 **The scorer is consistent; single scores are noisy because of which contexts are drawn.**
  - On the same 50 contexts, a new batch shuffle and a different scorer (Llama-3.3-70B) mostly keep which explanation of a latent is better: within-latent Spearman J = {{reliability_retest.spearman_j_within:.2f}} and {{reliability_altscorer.spearman_j_within:.2f}}.
  - On two disjoint halves of the contexts, the within-latent Spearman of J is only {{reliability_split_half.spearman_j_within:.2f}}. So the claims rest on means over {{n_latents}} latents, not on single explanations.
  - Measuring length in words or characters instead of tokens changes S rankings negligibly (Spearman ≥ {{exploratory.unit_robustness_spearman.tokens_vs_chars:.3f}}).
  - Dropping the {{checks.eot.pct_positives:.1f}}% of test positives that contain `<|endoftext|>` (never present in the negatives) leaves every hypothesis verdict unchanged.

![Animated, exploratory: mean S of each length budget as the half-life H grows](figures/h_sweep.gif)

*Animation (exploratory):* mean S of each Exp 2 length budget as the half-life H grows from {{design.h_animation.0:g}} to {{design.h_animation.1:g}} tokens, then H = ∞ (no length factor). The ringed point is the budget with the highest mean S. Means only; the confidence intervals and tests are in the H-sweep table below.

![Exp 2: J rises with length, S falls at H = 20](figures/fig3_budget_curves.png)

## Side by side: the method against baselines, a control and an ablation

![Held-out J against median length for every rule, with equal-S curves](figures/fig6_scoreboard.png)

{{table:scoreboard}}

*Exploratory and post hoc (not pre-registered).* Every row is scored on H4's footing. Its explanation is chosen (or fixed) using one half of each latent's test contexts and scored on the other half, both ways, averaged over the two directions and then over latents. *Pick by S* is the method, choosing among the {{design.n_candidates}} candidates. *Pick by J* is plain detection scoring. *Pick by S at H = ∞* removes the length factor; it picks the same explanation as pick by J in {{scoreboard.ablation_same_pick_as_argmax_j:.1%}} of selections, and differs only where every candidate has J ≤ 0. *Always X* uses one source for every latent. "J − method" is the paired difference with a 95% bootstrap CI. The words summarize the paired CIs of J and S (two-sided, no multiplicity correction) and compare median lengths.

### In plain words

- Compared with **plain detection scoring**, the new score prefers explanations that are {{H4.length_reduction:.0%}} shorter and gives up only {{H4.j_loss_argmaxJ_minus_argmaxS.mean:.3f}} accuracy (J) when picking the best explanation per feature. That is the intended trade.
- Compared with the **"just pick the shortest" baseline**, it keeps much more accuracy ({{H4.argmaxS_minus_argminL.mean:.3f}} higher J). Brevity alone is not what it rewards.
- The **random-explanation control** scores about zero under both J ({{by_condition.random.j_mean:+.3f}}) and S ({{by_condition.random.s_mean:.3f}}) on all {{design.n_test}} test contexts (the table's held-out halves give {{scoreboard.rows.always_random.s.mean:.3f}}), so being short cannot rescue an unrelated explanation.
- **Where it did not work as hoped:** at the pre-registered strength (H = 20) the score pushes, on average, all the way to ~2-word labels. In the post-hoc sweep, ~10-word explanations only draw level at H = 40 and have a higher but not significantly higher mean at H = 80, so a much weaker penalty is needed if descriptive explanations are wanted.
- **Ablation:** setting H = ∞ removes the length factor and leaves max(J, 0), plain detection scoring clipped at 0, under which the longest (~40-word) explanations have the highest mean.

## Concrete examples: inputs → outputs → ground truth

Three latents are shown, chosen by a fixed rule rather than by hand: the latents at the 10th, 50th and 90th percentile of mean J over the nine non-random sources (hard, typical, easy). The rule was set after the results existed. Single-latent scores are noisy (within-latent split-half Spearman of J = {{reliability_split_half.spearman_j_within:.2f}}), so read these as illustrations of what is scored, not as evidence. Contexts are shown exactly as the explainer and scorer saw them, in Neuronpedia's token format: raw GPT-2 byte-level BPE with `Ġ` shown as a space, so a newline appears as `Ċ` and curly quotes as `âĢľ`…`âĢĿ` ([GPT-2's byte encoder](https://github.com/openai/gpt-2/blob/master/src/encoder.py)). All {{n_latents}} latents can be browsed, with the same inputs and answers, in the [interactive explorer](https://burnycoder.github.io/accurate-and-simple-mechanistic-interpretability-explanations/).

![The scorer's answer on every test context of the three example latents, per explanation source, against the ground truth](figures/fig7_example_grid.png)

### Typical latent ({{examples.1.quantile:.0%}} quantile)

{{table:example_typical}}

<details>
<summary><b>Hard latent ({{examples.0.quantile:.0%}} quantile): latent {{examples.0.latent}}</b></summary>

{{table:example_hard}}

</details>

<details>
<summary><b>Easy latent ({{examples.2.quantile:.0%}} quantile): latent {{examples.2.latent}}</b></summary>

{{table:example_easy}}

</details>

## Full results

### Every explanation source, under plain detection (J) and the length-penalized score (S)

{{table:conditions}}

BA = balanced accuracy; J = 2·BA − 1; 95% percentile bootstrap CIs over latents. *existing* = Neuronpedia's explanations; *Exp 2* = generated by Llama-3.1-70B with delphi's explainer prompt, asked for ~B words.

![J and S per explanation source](figures/fig1_conditions.png)

### H3 (primary): is there an intermediate length that beats both extremes at H = 20?

{{table:h3}}

No. The ~2-word explanations have the highest mean S, and every longer budget is lower, with a 95% CI of the difference that excludes 0. H3 is **falsified** for H = 20.

### Where the optimum sits depends on H (exploratory)

{{table:h_sweep}}

![Mean S per length budget for each half-life H](figures/fig4_h_sweep.png)

H is an exchange rate between accuracy and brevity, not a measured quantity. For these GPT-2 latents, H = 20 is strong enough that the shortest explanations win on average. At H = 40, ~10-word and ~2-word explanations tie ({{exploratory.h_sweep.40.tests.best_minus_gen_b2.mean:+.3f}} [{{exploratory.h_sweep.40.tests.best_minus_gen_b2.lo:+.3f}}, {{exploratory.h_sweep.40.tests.best_minus_gen_b2.hi:+.3f}}]). Only around H = 80 do ~10-word explanations have the higher mean (bootstrap CI above 0, but one-sided Wilcoxon p = {{exploratory.h_sweep.80.tests.best_minus_gen_b2.p_greater:.4f}}, not below 0.05), at the length where accuracy gains flatten out (see the Exp 2 curve above). These sweep comparisons are post hoc, and the budget tested at each H is the one with the highest mean, which favours it.

### H4: does selecting by S give short and accurate explanations?

{{table:h4}}

![Selection rules](figures/fig5_selection.png)

### Reliability

{{table:reliability}}

The two re-scorings reuse the same 50 contexts, so they measure the scorer's own noise. The split-half row scores each explanation on two disjoint halves of its contexts, which adds the noise from which contexts were drawn. *Within latent* removes each latent's mean first, since differences between latents inflate the pooled correlations. Details: [reports/reliability.md](reports/reliability.md).

![Every scored explanation, J vs length](figures/fig2_j_vs_length.png)

## Methodology

- **Subject model and SAE:** GPT-2 small, residual stream before block 6, Joseph Bloom's 24,576-latent SAE (`gpt2-small-res-jb`).
- **Latents:** {{n_latents}} drawn at random (seed {{design.seed_main}}) from the {{data.n_eligible}} ({{data.eligible_pct:.1f}}%) that have both Neuronpedia LLM explanations, ≥ 45 activating contexts and ≥ 25 zero-activation rows in the export. delphi's two few-shot latents from this SAE are excluded.
- **Contexts per latent:**
  - the {{design.n_train}} strongest activating contexts go to the explainer only;
  - {{design.n_test_pos}} activating test contexts are stratified over {{design.n_bins}} activation-quantile bins of the export's remaining rows (all at least {{checks.activation_ratio.min:.0%}} of the latent's top activation, so weak activations are not tested);
  - {{design.n_test_neg}} negatives are random 17-token OpenWebText windows on which the latent's activation is exactly 0.
- **Checking the negatives:** we run GPT-2 small + the SAE through sae_lens. On {{data.negatives.reproduce_neuronpedia.n}} of Neuronpedia's top-activating windows, our activations reproduce the exported maxima with Pearson r = {{data.negatives.reproduce_neuronpedia.pearson_max:.3f}}.
- **Explanations:** Exp 1 scores Neuronpedia's gpt-3.5-turbo and gpt-4o-mini explanations, the top-token baseline and the random-explanation control. Exp 2 has Llama-3.1-70B write one explanation per word budget (~{{design.budgets.0}} to ~{{design.budgets.4}} words) plus one with delphi's default prompt, from the 20 train contexts.
- **Training:** none. No model is trained or fine-tuned (see the [run matrix](#run-matrix)).
- **Scorer:** delphi `DetectionScorer`, {{design.per_prompt}} contexts per prompt (as in Paulo et al., App. D.1), temperature 0, Llama-3.1-70B-Instruct (OpenRouter, pinned to DeepInfra, which served all {{api_usage.score.calls}} main-run calls).
- **Statistics:** 95% percentile bootstrap CIs ([Efron 1979](https://doi.org/10.1214/aos/1176344552); percentile interval: [Efron and Tibshirani 1993](https://doi.org/10.1201/9780429246593), ch. 13; {{design.n_bootstrap:,}} resamples over latents, paired for differences), one-sided Wilcoxon signed-rank tests ([Wilcoxon 1945](https://doi.org/10.2307/3001968)), Holm correction ([Holm 1979](https://www.jstor.org/stable/4615733)).
  - H4 selects on one half of the test contexts and evaluates on the other (cross-fitting, as in [Chernozhukov et al. 2018](https://doi.org/10.1111/ectj.12097)), to avoid the winner's curse.
  - Parse failures affected {{sample_failure_rate:.3%}} of samples.

Details: [docs/methodology.md](docs/methodology.md), [PREREG.md](PREREG.md) (including two deviations made before any main results; the second was made after the debugging pilot's results had been seen, see [exp0](reports/exp0_pilot_and_negatives.md)), [reports/](reports/).

<details>
<summary><b>Key terms, in plain words and in technical terms</b></summary>

{{include:templates_static/glossary.md}}

</details>

## Run matrix

Nothing is trained. Every run is an inference run: an LLM writes explanations (Exp 2, in the main run and the first pilot) and scores them, and every analysis recomputes from the stored predictions.

{{table:run_matrix}}

Each run scores every explanation source of its latents on the same test contexts. The main run and the first (discarded) pilot also generated the Exp 2 explanations (Llama-3.1-70B); the second pilot re-scored the first pilot's explanations, and the two reliability runs re-score the main run's explanations of {{design.n_reliability}} of its latents. LLM calls and cost, read from the run logs: main {{api_usage.score.calls}} calls (US${{api_usage.score.cost_usd:.2f}}, the Exp 2 explanations included); the two pilot runs together {{pilot.api_usage.score.calls}} (US${{pilot.api_usage.score.cost_usd:.2f}}); retest and altscorer together {{api_usage.reliability.calls}} (US${{api_usage.reliability.cost_usd:.2f}}). Which OpenRouter providers served each run is in [reports/reliability.md](reports/reliability.md).

{{include:templates_static/README_body.md}}
