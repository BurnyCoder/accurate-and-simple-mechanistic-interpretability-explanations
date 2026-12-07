# Accurate and simple mechanistic-interpretability explanations

<!-- Generated from templates/README.md by `uv run python run.py --phase analyze --sample main`.
     Every number below is filled from results/main/numbers.json; edit the template, not this file. -->

**Length-penalized detection scoring for sparse-autoencoder (SAE) feature explanations: a score that rewards explanations for being both accurate and short.**

**[Paper (PDF)](paper/paper.pdf)** · [Poster (PDF)](figures/poster.pdf) · [Interactive explorer](https://burnycoder.github.io/accurate-and-simple-mechanistic-interpretability-explanations/) · [Reports](reports/) · [Methodology](docs/methodology.md) · [Pre-registration](PREREG.md) · [Scored data on Hugging Face](https://huggingface.co/datasets/BurnyCoder/length-penalized-autointerp-gpt2-small) ([collection](https://huggingface.co/collections/BurnyCoder/accurate-and-simple-interpretability-explanations-6ae2bbf0e413a206073deb4e))

![The whole study in one image: the score, the pre-registered predictions against what was observed, and how J and S change with explanation length](figures/summary_x.png)

## TL;DR

**In plain words.** Language models contain internal "detectors" (SAE features) that switch on for particular patterns in text, and each detector gets a short written label. The usual way to grade a label is a quiz: another AI reads only the label and guesses which text snippets switch the detector on. The quiz rewards accurate labels but never penalizes long ones. We added one factor that halves the grade for every 20 tokens of label length (a token is about 0.77 words in these labels), and tested it on 200 detectors of GPT-2 small:

- ✅ Used to *choose* the best of several labels, it picks labels 39% shorter and loses little accuracy.
- ❌ Our main prediction was wrong: at the strength we fixed in advance, a medium-length label does not score best on average; ~2-word labels do.

**For experts.** `S = max(J, 0) · 2^(−L/H)` on top of delphi's detection score (J = 2·BA − 1, L = o200k tokens, pre-registered H = 20). Setup: GPT-2 small `6-res-jb`, 200 random latents, Neuronpedia's explanations plus Llama-3.1-70B explanations at 2–40-word budgets, delphi's `DetectionScorer` (Llama-3.1-70B) on 25 activating + 25 verified non-activating contexts per latent. Pre-registered results:

- H1 (validity) supported.
- H2 (J rises with length, diminishing returns) supported.
- **H3 (primary: interior optimum of mean S at H = 20) falsified:** mean S falls monotonically with length.
- H4 (cross-fit selection by S) supported: 39% shorter picks than by J, at a cost of 0.030 held-out J.

Nothing is trained. The API calls cost US$6.78 for the main run plus US$2.03 for the reliability re-scoring.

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
- **A pre-registered test, with its negative result.** 200 random latents; non-activating contexts verified with the SAE itself; held-out (cross-fit) evaluation of selection. The primary hypothesis was falsified, and we report it.

[Features](#features) and [technologies](#technologies) are listed further down.

### Poster

<a href="figures/poster.pdf"><img src="figures/poster.png" width="560" alt="Conference poster summarizing motivation, method, results H1-H4 and limitations"></a>

## Highlights

24576 latents in the SAE; 200 sampled at random; 2002 explanations scored; 21220 LLM calls in the main run (US$6.78), plus 10040 for the reliability re-scoring (US$2.03).

- ✅ **The base scorer passes the validity check (H1).**
  - Random explanations (another latent's explanation) score J = -0.022 [-0.038, -0.006], about chance (the CI lies just below 0, within the pre-registered ±0.05).
  - Neuronpedia's gpt-4o-mini explanations score J = 0.499 [0.453, 0.547], and its gpt-3.5-turbo explanations 0.444.
- ✅ **Longer explanations are more accurate, with diminishing returns.**
  - When Llama-3.1-70B is asked for ~2 vs ~40 words, J goes from 0.464 to 0.577 (+0.113 [0.079, 0.147]).
  - The gain per word is larger from 2→10 words than from 10→40.
- ❌ **Primary hypothesis falsified: at the pre-registered H = 20 there is no interior optimum.**
  - Mean S *decreases* steadily with length: 0.430 (~2 words) > 0.395 > 0.374 > 0.278 > 0.123 (~40 words).
  - At H = 20, the accuracy gained per extra token is smaller than the length cost, so on average the shortest explanation wins.
  - In an exploratory (not pre-registered) sweep, ~10 words ties ~2 words at H = 40. At H = 80 its mean is higher than ~2 words', +0.041 [0.013, 0.069], but the one-sided Wilcoxon p is 0.0505: not significant, uncorrected and post hoc.
  - This is about the mean. Per latent, the shortest budget has the highest S for 99 of 200 latents and an intermediate one for 100, though single-explanation scores are noisy.
- ✅ **The length factor works as a selection rule.**
  - Among 8 candidate explanations per latent, picking by S instead of plain detection J gives explanations 39% shorter (median 5.5 vs 9.0 tokens).
  - The held-out J loss is only 0.030 [0.017, 0.045]: about 0.612 vs 0.642.
  - Picking by S beats "pick the shortest" by 0.145 J. Selection and evaluation used disjoint halves of the test snippets.
  - Re-run on 20 random half-splits (consecutive seeds from 0, including the pre-registered one), all three criteria hold in 20 (exploratory).
- 🔎 **The laziest baseline is competitive.**
  - `the token "X"` (median 5 tokens) gets J = 0.430. That is not distinguishable from gpt-3.5-turbo's 0.444 (paired difference -0.015 [-0.064, +0.036]) and below gpt-4o-mini's 0.499 (-0.070 [-0.110, -0.028]).
  - Under S it scores 0.365, not distinguishable from gpt-3.5-turbo (0.341; +0.023 [-0.016, +0.064]) or from gpt-4o-mini (0.374; -0.009 [-0.041, +0.023]). These comparisons are post hoc.
- 🔁 **The scorer is consistent; single scores are noisy because of which contexts are drawn.**
  - On the same 50 contexts, a new batch shuffle and a different scorer (Llama-3.3-70B) mostly keep which explanation of a latent is better: within-latent Spearman J = 0.91 and 0.92.
  - On two disjoint halves of the contexts, the within-latent Spearman of J is only 0.66. So the claims rest on means over 200 latents, not on single explanations.
  - Measuring length in words or characters instead of tokens changes S rankings negligibly (Spearman ≥ 0.996).
  - Dropping the 8.3% of test positives that contain `<|endoftext|>` (never present in the negatives) leaves every hypothesis verdict unchanged.

![Animated, exploratory: mean S of each length budget as the half-life H grows](figures/h_sweep.gif)

*Animation (exploratory):* mean S of each Exp 2 length budget as the half-life H grows from 5 to 160 tokens, then H = ∞ (no length factor). The ringed point is the budget with the highest mean S. Means only; the confidence intervals and tests are in the H-sweep table below.

![Exp 2: J rises with length, S falls at H = 20](figures/fig3_budget_curves.png)

## Side by side: the method against baselines, a control and an ablation

![Held-out J against median length for every rule, with equal-S curves](figures/fig6_scoreboard.png)

| rule | role | held-out J [95% CI] | held-out S (H=20) [95% CI] | median tokens | J − method [95% CI] | compared with the method |
|--------------------|-----------|---------------:|---------------:|-------:|---------------:|--------------------|
| **pick by S (this method)** | method | 0.612 [0.574, 0.648] | 0.505 [0.471, 0.537] | 5.5 | — | — |
| pick by J (plain detection) | baseline | 0.642 [0.604, 0.679] | 0.455 [0.422, 0.487] | 9.0 | +0.030 [+0.017, +0.045] | more accurate, longer, lower S |
| pick by S at H = ∞ (length factor removed) | ablation | 0.642 [0.604, 0.679] | 0.455 [0.422, 0.487] | 9.0 | +0.030 [+0.017, +0.045] | more accurate, longer, lower S |
| pick the shortest | baseline | 0.466 [0.425, 0.508] | 0.436 [0.400, 0.473] | 2.0 | -0.145 [-0.179, -0.114] | less accurate, shorter, lower S |
| always top-token baseline | baseline | 0.430 [0.382, 0.477] | 0.366 [0.328, 0.405] | 5.0 | -0.182 [-0.221, -0.144] | less accurate, shorter, lower S |
| always gpt-4o-mini (Neuronpedia) | baseline | 0.500 [0.453, 0.547] | 0.376 [0.342, 0.410] | 8.0 | -0.112 [-0.145, -0.081] | less accurate, longer, lower S |
| always Llama-3.1-70B, ~2 words | baseline | 0.465 [0.423, 0.506] | 0.434 [0.398, 0.471] | 2.0 | -0.147 [-0.181, -0.116] | less accurate, shorter, lower S |
| always Llama-3.1-70B, ~40 words | baseline | 0.578 [0.541, 0.614] | 0.123 [0.115, 0.132] | 45.0 | -0.034 [-0.059, -0.010] | less accurate, longer, lower S |
| always random-explanation control | control | -0.022 [-0.038, -0.005] | 0.027 [0.021, 0.035] | 8.0 | -0.634 [-0.675, -0.591] | less accurate, longer, lower S |

*Exploratory and post hoc (not pre-registered).* Every row is scored on H4's footing. Its explanation is chosen (or fixed) using one half of each latent's test contexts and scored on the other half, both ways, averaged over the two directions and then over latents. *Pick by S* is the method, choosing among the 8 candidates. *Pick by J* is plain detection scoring. *Pick by S at H = ∞* removes the length factor; it picks the same explanation as pick by J in 100.0% of selections, and differs only where every candidate has J ≤ 0. *Always X* uses one source for every latent. "J − method" is the paired difference with a 95% bootstrap CI. The words summarize the paired CIs of J and S (two-sided, no multiplicity correction) and compare median lengths.

### In plain words

- Compared with **plain detection scoring**, the new score prefers explanations that are 39% shorter and gives up only 0.030 accuracy (J) when picking the best explanation per feature. That is the intended trade.
- Compared with the **"just pick the shortest" baseline**, it keeps much more accuracy (0.145 higher J). Brevity alone is not what it rewards.
- The **random-explanation control** scores about zero under both J (-0.022) and S (0.021) on all 50 test contexts (the table's held-out halves give 0.027), so being short cannot rescue an unrelated explanation.
- **Where it did not work as hoped:** at the pre-registered strength (H = 20) the score pushes, on average, all the way to ~2-word labels. In the post-hoc sweep, ~10-word explanations only draw level at H = 40 and have a higher but not significantly higher mean at H = 80, so a much weaker penalty is needed if descriptive explanations are wanted.
- **Ablation:** setting H = ∞ removes the length factor and leaves max(J, 0), plain detection scoring clipped at 0, under which the longest (~40-word) explanations have the highest mean.

## Concrete examples: inputs → outputs → ground truth

Three latents are shown, chosen by a fixed rule rather than by hand: the latents at the 10th, 50th and 90th percentile of mean J over the nine non-random sources (hard, typical, easy). The rule was set after the results existed. Single-latent scores are noisy (within-latent split-half Spearman of J = 0.66), so read these as illustrations of what is scored, not as evidence. Contexts are shown exactly as the explainer and scorer saw them, in Neuronpedia's token format: raw GPT-2 byte-level BPE with `Ġ` shown as a space, so a newline appears as `Ċ` and curly quotes as `âĢľ`…`âĢĿ` ([GPT-2's byte encoder](https://github.com/openai/gpt-2/blob/master/src/encoder.py)). All 200 latents can be browsed, with the same inputs and answers, in the [interactive explorer](https://burnycoder.github.io/accurate-and-simple-mechanistic-interpretability-explanations/).

![The scorer's answer on every test context of the three example latents, per explanation source, against the ground truth](figures/fig7_example_grid.png)

### Typical latent (50% quantile)

**Latent 6825** ([Neuronpedia page](https://www.neuronpedia.org/gpt2-small/6-res-jb/6825)): mean J over the nine non-random sources = 0.54, the 50% quantile over latents.

*Input.* The Llama-3.1-70B explainer (Exp 2) saw the latent's 20 strongest contexts (Neuronpedia's explanations were written from Neuronpedia's own top activations). The 5 strongest are shown, with the peak token in `<<…>>` and its activation as a share of the latent's top activation:

1. ` which he accused the United States and Britain<< of>> âĢľyearning for the colonial era` (1.00)
2. ` also accused President Barack Obama and Senate Democrats<< of>> presiding "over a new normal of flat` (0.98)
3. `Ŀ and accuses the American Civil Liberties Union<< of>> being âĢľspinelessâĢĿ in` (0.97)
4. `all on Monday accused the National Security Agency<< of>> providing false information in a fact sheet about` (0.94)
5. ` accused the deputy leader and several Labour activists<< of>> being 'politically motivated' when they` (0.89)

*Outputs.* Every source's explanation, scored on the same 50 test contexts. *Picked by* marks the candidate (of 8) each H4 rule would choose here, judged on all 50 contexts (not the cross-fit H4 numbers).

| source | role | explanation | L | J | S (H=20) | S (H=∞) | picked by |
|------------------|-----------|----------------------------------------|----:|-----:|--------:|--------:|---------------|
| random-explanation control | control | occurrences of the preposition "in" and related prepositions or conjunctions | 16 | 0.12 | 0.069 | 0.120 |  |
| top-token baseline | baseline | the token "of" | 5 | 0.60 | 0.505 | 0.600 |  |
| gpt-3.5-turbo (Neuronpedia) | existing | phrases related to accusations | 5 | 0.52 | 0.437 | 0.520 |  |
| gpt-4o-mini (Neuronpedia) | existing | phrases involving accusations | 4 | 0.52 | 0.453 | 0.520 | max S (method), shortest |
| Llama-3.1-70B, ~2 words | Exp 2 | Accusation phrase | 4 | 0.48 | 0.418 | 0.480 |  |
| Llama-3.1-70B, ~5 words | Exp 2 | Accusation phrase "of" something. | 9 | 0.56 | 0.410 | 0.560 | max J |
| Llama-3.1-70B, ~10 words | Exp 2 | Preposition "of" used in accusatory phrases and statements. | 13 | 0.56 | 0.357 | 0.560 |  |
| Llama-3.1-70B, ~20 words | Exp 2 | Preposition "of" used to indicate accusation or attribution in formal or political contexts. | 17 | 0.56 | 0.311 | 0.560 |  |
| Llama-3.1-70B, ~40 words | Exp 2 | The preposition "of" is consistently activated in phrases where an entity is accused or alleged to be responsible for something, often in a formal or official context, indicating a pattern of usage in accusatory language. | 42 | 0.52 | 0.121 | 0.520 |  |
| Llama-3.1-70B, delphi default prompt | Exp 2 | The preposition "of" is consistently used to indicate the object or subject of an accusation. | 19 | 0.52 | 0.269 | 0.520 |  |

*Ground truth vs the scorer.* 5 activating test contexts (one per activation bin, strongest first) and the first 5 non-activating ones:

- **P1** (fires, 0.82 of top): ` around Kadaris, whose banners accused Republicans<< of>> justifying âĢľethnic cleansingâĢĿ and`
- **P2** (fires, 0.64 of top): ` after being jailed for falsely accusing her grandfather<< of>> rape in a bid to claim his inheritance`
- **P3** (fires, 0.55 of top): ` has been accused in courts across the country<< of>> practicing predatory lending against minorities.ĊĊ`
- **P4** (fires, 0.39 of top): ` went into attack mode, blaming the government<< for>> allowing refugees into the country. Right-`
- **P5** (fires, 0.23 of top): ` The administration, moreover, stripped the job<< of>> the title âĢľspecial assistant to the`
- **N1** (does not fire): ` in a western nation and yet fear your own government. But the Canada Revenue AgencyâĢ`
- **N2** (does not fire): ` nice job getting physical with the freshman.ĊĊ6. Prestwood vs. Aaron`
- **N3** (does not fire): ` helming the Columbia Pictures film. The trailer sees Greengrass employ a similar tense,`
- **N4** (does not fire): ` Ma ha commesso un errore: ha portato con sÃ© il`
- **N5** (does not fire): ` the individual in that motor vehicle.âĢĿĊĊWATCH: Video shows man accused`

| source | P1 | P2 | P3 | P4 | P5 | N1 | N2 | N3 | N4 | N5 | hit rate | false-alarm rate |
|------------------------------|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|---------:|-----------:|
| random-explanation control | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | 0.44 | 0.32 |
| top-token baseline | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.76 | 0.16 |
| gpt-3.5-turbo (Neuronpedia) | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.60 | 0.08 |
| gpt-4o-mini (Neuronpedia) | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.60 | 0.08 |
| Llama-3.1-70B, ~2 words | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.56 | 0.08 |
| Llama-3.1-70B, ~5 words | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.60 | 0.04 |
| Llama-3.1-70B, ~10 words | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.64 | 0.08 |
| Llama-3.1-70B, ~20 words | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.64 | 0.08 |
| Llama-3.1-70B, ~40 words | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.56 | 0.04 |
| Llama-3.1-70B, delphi default prompt | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.56 | 0.04 |

✓ = the scorer answered correctly, ✗ = wrongly, ? = no parsable answer. Hit and false-alarm rates are over all 25 activating and 25 non-activating test contexts (parsed answers); J = hit rate − false-alarm rate.

<details>
<summary><b>Hard latent (10% quantile): latent 11444</b></summary>

**Latent 11444** ([Neuronpedia page](https://www.neuronpedia.org/gpt2-small/6-res-jb/11444)): mean J over the nine non-random sources = 0.16, the 10% quantile over latents.

*Input.* The Llama-3.1-70B explainer (Exp 2) saw the latent's 20 strongest contexts (Neuronpedia's explanations were written from Neuronpedia's own top activations). The 5 strongest are shown, with the peak token in `<<…>>` and its activation as a share of the latent's top activation:

1. ` the Mediterranean.ĊĊMasses of<< jelly>>fish are an increasingly common nuisance, not` (1.00)
2. ` that there may be an unprecedented swarm of<< jelly>>fish heading for Europe. The mau` (0.96)
3. ` Japanese fishermen.ĊĊMany species of<< jelly>>fish spend the early part of their life` (0.95)
4. `. Rising ocean temperatures are also favourable to<< jelly>>fish.ĊĊThough some species are` (0.94)
5. ` to accept that the âĢľdeadly<< jelly>>fish menaceâĢĿ is on the rise` (0.94)

*Outputs.* Every source's explanation, scored on the same 50 test contexts. *Picked by* marks the candidate (of 8) each H4 rule would choose here, judged on all 50 contexts (not the cross-fit H4 numbers).

| source | role | explanation | L | J | S (H=20) | S (H=∞) | picked by |
|------------------|-----------|----------------------------------------|----:|-----:|--------:|--------:|---------------|
| random-explanation control | control | references to the number 19, particularly in a historical context | 12 | 0.00 | 0.000 | 0.000 |  |
| top-token baseline | baseline | the token "jelly" | 6 | 0.16 | 0.130 | 0.160 |  |
| gpt-3.5-turbo (Neuronpedia) | existing | mentions of jellyfish | 4 | 0.12 | 0.104 | 0.120 |  |
| gpt-4o-mini (Neuronpedia) | existing | references to jellyfish and their ecological impact | 8 | 0.16 | 0.121 | 0.160 |  |
| Llama-3.1-70B, ~2 words | Exp 2 | Jellyfish mentions | 4 | 0.16 | 0.139 | 0.160 | max S (method), max J, shortest |
| Llama-3.1-70B, ~5 words | Exp 2 | Jellyfish as a nuisance. | 7 | 0.16 | 0.126 | 0.160 |  |
| Llama-3.1-70B, ~10 words | Exp 2 | The term "jellyfish" is frequently mentioned in marine contexts. | 14 | 0.16 | 0.098 | 0.160 |  |
| Llama-3.1-70B, ~20 words | Exp 2 | The term "jellyfish" is frequently mentioned in the context of marine life and environmental changes. | 20 | 0.16 | 0.080 | 0.160 |  |
| Llama-3.1-70B, ~40 words | Exp 2 | The term "jelly" consistently appears as part of the compound noun "jellyfish", often in contexts discussing the increasing prevalence, nuisance, and impact of jellyfish on marine ecosystems and human activities, with a focus on environmental and ecological concerns. | 50 | 0.16 | 0.028 | 0.160 |  |
| Llama-3.1-70B, delphi default prompt | Exp 2 | The word "jelly" consistently appears as part of the compound noun "jellyfish", often in contexts discussing the increasing presence or nuisance of jellyfish in various bodies of water. | 37 | 0.16 | 0.044 | 0.160 |  |

*Ground truth vs the scorer.* 5 activating test contexts (one per activation bin, strongest first) and the first 5 non-activating ones:

- **P1** (fires, 0.84 of top): ` create a positive feedback loop and produce more<< jelly>>fish at the expense of the fish.`
- **P2** (fires, 0.49 of top): `'s trunk.[9] The bull's<< prob>>oscis is used in producing extraordinarily loud`
- **P3** (fires, 0.43 of top): ` of the nuclear deal,âĢĿ Mohammad<< Jav>>ad Zarif, IranâĢĻs`
- **P4** (fires, 0.21 of top): `ently, the Cyber Command is headed by<< Admiral>> Mike Rogers, who is also director of`
- **P5** (fires, 0.12 of top): ` on the old road from Sonora to<< Milton>>. The driver stopped at the ferry to`
- **N1** (does not fire): ` clear majority of Americans (averaging 62%) agreed with the government responsibility premise. But`
- **N2** (does not fire): ` hit threes better than yesterday against Kent. After Bobby Hurley satisfied the deepest desires`
- **N3** (does not fire): ` whose welfare caseloads have grown during the recession. But it also encouraged the`
- **N4** (does not fire): ` the planet off orbit.ĊĊIt is even claimed that a fleet of UFOs are`
- **N5** (does not fire): ` here, along with her husband at that time, Dr. Horace Goggins`

| source | P1 | P2 | P3 | P4 | P5 | N1 | N2 | N3 | N4 | N5 | hit rate | false-alarm rate |
|------------------------------|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|---------:|-----------:|
| random-explanation control | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.00 | 0.00 |
| top-token baseline | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.16 | 0.00 |
| gpt-3.5-turbo (Neuronpedia) | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.12 | 0.00 |
| gpt-4o-mini (Neuronpedia) | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.16 | 0.00 |
| Llama-3.1-70B, ~2 words | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.16 | 0.00 |
| Llama-3.1-70B, ~5 words | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.16 | 0.00 |
| Llama-3.1-70B, ~10 words | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.16 | 0.00 |
| Llama-3.1-70B, ~20 words | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.16 | 0.00 |
| Llama-3.1-70B, ~40 words | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.16 | 0.00 |
| Llama-3.1-70B, delphi default prompt | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.16 | 0.00 |

✓ = the scorer answered correctly, ✗ = wrongly, ? = no parsable answer. Hit and false-alarm rates are over all 25 activating and 25 non-activating test contexts (parsed answers); J = hit rate − false-alarm rate.

</details>

<details>
<summary><b>Easy latent (90% quantile): latent 16582</b></summary>

**Latent 16582** ([Neuronpedia page](https://www.neuronpedia.org/gpt2-small/6-res-jb/16582)): mean J over the nine non-random sources = 0.80, the 90% quantile over latents.

*Input.* The Llama-3.1-70B explainer (Exp 2) saw the latent's 20 strongest contexts (Neuronpedia's explanations were written from Neuronpedia's own top activations). The 5 strongest are shown, with the peak token in `<<…>>` and its activation as a share of the latent's top activation:

1. `. âĢľItâĢĻs her<< turn>>,âĢĿ is still the Democratic establishment` (1.00)
2. ` of #Uruguay waiting for his<< turn>> in a public hospital... That's how` (1.00)
3. ` Cranston, perhaps most famous for his<< turn>> as high-school-science-te` (0.97)
4. ` social issue. Now it's others'<< turn>>. I give governments and businesses until the` (0.93)
5. ` Emry Thomas." She also listed her<< turn>>-ons as "music, men,` (0.89)

*Outputs.* Every source's explanation, scored on the same 50 test contexts. *Picked by* marks the candidate (of 8) each H4 rule would choose here, judged on all 50 contexts (not the cross-fit H4 numbers).

| source | role | explanation | L | J | S (H=20) | S (H=∞) | picked by |
|------------------|-----------|----------------------------------------|----:|-----:|--------:|--------:|---------------|
| random-explanation control | control | numerical codes or identifiers related to specific events or statistics | 11 | -0.08 | 0.000 | 0.000 |  |
| top-token baseline | baseline | the token "turn" | 5 | 0.92 | 0.774 | 0.920 |  |
| gpt-3.5-turbo (Neuronpedia) | existing | instances of the word "turn" | 7 | 0.92 | 0.722 | 0.920 | max J |
| gpt-4o-mini (Neuronpedia) | existing | references to the concept of "turns" in various contexts | 12 | 0.88 | 0.581 | 0.880 |  |
| Llama-3.1-70B, ~2 words | Exp 2 | Sequential turn | 2 | 0.80 | 0.746 | 0.800 | max S (method), shortest |
| Llama-3.1-70B, ~5 words | Exp 2 | Sequential or rotational order. | 5 | 0.20 | 0.168 | 0.200 |  |
| Llama-3.1-70B, ~10 words | Exp 2 | The word "turn" indicating a change or shift. | 11 | 0.88 | 0.601 | 0.880 |  |
| Llama-3.1-70B, ~20 words | Exp 2 | The word "turn" is used to indicate a change, shift, or sequence in various contexts, often implying a transition. | 25 | 0.88 | 0.370 | 0.880 |  |
| Llama-3.1-70B, ~40 words | Exp 2 | The word "turn" is consistently activated across various contexts, often indicating a change in situation, opportunity, or sequence, and is frequently used in idiomatic expressions, such as "it's someone's turn" or "a turn of events". | 47 | 0.88 | 0.173 | 0.880 |  |
| Llama-3.1-70B, delphi default prompt | Exp 2 | The word "turn" is consistently activated, often indicating a change in situation, opportunity, or sequence, and is frequently used in idiomatic expressions. | 30 | 0.88 | 0.311 | 0.880 |  |

*Ground truth vs the scorer.* 5 activating test contexts (one per activation bin, strongest first) and the first 5 non-activating ones:

- **P1** (fires, 0.60 of top): `-Based games, each character has a<< turn>>. Turn order is usually decided by initiative`
- **P2** (fires, 0.47 of top): ` involved in fixing these issues. At every<< turn>>, they were rebuffed by the board`
- **P3** (fires, 0.41 of top): ` few state campgrounds and a couple little<< turn>>outs where people park RVs. All`
- **P4** (fires, 0.29 of top): ` economy more than the others."ĊĊ<<Turn>>out stood at 57 percent, according to`
- **P5** (fires, 0.23 of top): ` Interpol released its stunning debut album,<< Turn>> On The Bright Lights, bursting out of`
- **N1** (does not fire): ` provided two thirds of the Senators present concur...ĊĊOne of three types of`
- **N2** (does not fire): ` dented by the discipline with which the GOP put up with the mainstream media and Democrats`
- **N3** (does not fire): ` life. It is telling that when Constantine built his new eastern capital on seven hills along`
- **N4** (does not fire): ` simple MapReduce exampleĊĊThe best way to understand MapReduce is to`
- **N5** (does not fire): `-year-oldâĢĻs representatives Chiel Dekker confirmed the Premier League side`

| source | P1 | P2 | P3 | P4 | P5 | N1 | N2 | N3 | N4 | N5 | hit rate | false-alarm rate |
|------------------------------|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|---------:|-----------:|
| random-explanation control | ✗ | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.08 | 0.16 |
| top-token baseline | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.92 | 0.00 |
| gpt-3.5-turbo (Neuronpedia) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.92 | 0.00 |
| gpt-4o-mini (Neuronpedia) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.88 | 0.00 |
| Llama-3.1-70B, ~2 words | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.80 | 0.00 |
| Llama-3.1-70B, ~5 words | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | 0.32 | 0.12 |
| Llama-3.1-70B, ~10 words | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.88 | 0.00 |
| Llama-3.1-70B, ~20 words | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.88 | 0.00 |
| Llama-3.1-70B, ~40 words | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.88 | 0.00 |
| Llama-3.1-70B, delphi default prompt | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 0.88 | 0.00 |

✓ = the scorer answered correctly, ✗ = wrongly, ? = no parsable answer. Hit and false-alarm rates are over all 25 activating and 25 non-activating test contexts (parsed answers); J = hit rate − false-alarm rate.

</details>

## Full results

### Every explanation source, under plain detection (J) and the length-penalized score (S)

| explanation source | role | n | mean BA | mean J [95% CI] | median tokens | mean S (H=20) [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| random-explanation control | control | 200 | 0.489 | -0.022 [-0.038, -0.006] | 8 | 0.021 [0.015, 0.029] |
| top-token baseline | baseline | 200 | 0.715 | 0.430 [0.382, 0.477] | 5 | 0.365 [0.326, 0.404] |
| gpt-3.5-turbo (Neuronpedia) | existing | 200 | 0.722 | 0.444 [0.400, 0.490] | 8 | 0.341 [0.307, 0.377] |
| gpt-4o-mini (Neuronpedia) | existing | 200 | 0.750 | 0.499 [0.453, 0.547] | 8 | 0.374 [0.339, 0.408] |
| Llama-3.1-70B, ~2 words | Exp 2 | 200 | 0.732 | 0.464 [0.423, 0.506] | 2 | 0.430 [0.393, 0.467] |
| Llama-3.1-70B, ~5 words | Exp 2 | 200 | 0.747 | 0.493 [0.455, 0.530] | 6 | 0.395 [0.365, 0.424] |
| Llama-3.1-70B, ~10 words | Exp 2 | 200 | 0.774 | 0.548 [0.508, 0.587] | 11 | 0.374 [0.347, 0.400] |
| Llama-3.1-70B, ~20 words | Exp 2 | 200 | 0.776 | 0.552 [0.512, 0.591] | 20 | 0.278 [0.258, 0.297] |
| Llama-3.1-70B, ~40 words | Exp 2 | 200 | 0.789 | 0.577 [0.540, 0.613] | 45 | 0.123 [0.115, 0.131] |
| Llama-3.1-70B, delphi default prompt | Exp 2 | 200 | 0.781 | 0.563 [0.524, 0.601] | 30 | 0.204 [0.189, 0.220] |

BA = balanced accuracy; J = 2·BA − 1; 95% percentile bootstrap CIs over latents. *existing* = Neuronpedia's explanations; *Exp 2* = generated by Llama-3.1-70B with delphi's explainer prompt, asked for ~B words.

![J and S per explanation source](figures/fig1_conditions.png)

### H3 (primary): is there an intermediate length that beats both extremes at H = 20?

| comparison (S at H=20) | mean difference [95% CI] | Wilcoxon p (one-sided) | Holm p |
|---|---:|---:|---:|
| ~5 words − ~2 words | -0.035 [-0.064, -0.006] | 0.99 | 1 |
| ~5 words − ~40 words | +0.272 [+0.246, +0.297] | 6.6e-33 | 3.3e-32 |
| ~10 words − ~2 words | -0.056 [-0.081, -0.031] | 1 | 1 |
| ~10 words − ~40 words | +0.251 [+0.230, +0.271] | 1.9e-33 | 1.1e-32 |
| ~20 words − ~2 words | -0.152 [-0.181, -0.123] | 1 | 1 |
| ~20 words − ~40 words | +0.155 [+0.141, +0.169] | 6.8e-33 | 3.3e-32 |

No. The ~2-word explanations have the highest mean S, and every longer budget is lower, with a 95% CI of the difference that excludes 0. H3 is **falsified** for H = 20.

### Where the optimum sits depends on H (exploratory)

| H (tokens) | random-explanation control | top-token baseline | gpt-3.5-turbo (Neuronpedia) | gpt-4o-mini (Neuronpedia) | Llama-3.1-70B, ~2 words | Llama-3.1-70B, ~5 words | Llama-3.1-70B, ~10 words | Llama-3.1-70B, ~20 words | Llama-3.1-70B, ~40 words | Llama-3.1-70B, delphi default prompt | best budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 0.009 | 0.216 | 0.161 | 0.163 | 0.332 | 0.203 | 0.119 | 0.037 | 0.001 | 0.014 | ~2 words |
| 10 | 0.016 | 0.306 | 0.262 | 0.280 | 0.394 | 0.316 | 0.255 | 0.140 | 0.027 | 0.079 | ~2 words |
| 20 | 0.021 | 0.365 | 0.341 | 0.374 | 0.430 | 0.395 | 0.374 | 0.278 | 0.123 | 0.204 | ~2 words |
| 40 | 0.025 | 0.398 | 0.391 | 0.434 | 0.449 | 0.442 | 0.454 | 0.392 | 0.266 | 0.337 | ~10 words |
| 80 | 0.027 | 0.416 | 0.419 | 0.468 | 0.459 | 0.467 | 0.500 | 0.467 | 0.392 | 0.435 | ~10 words |
| ∞ (no length factor: max(J, 0)) | 0.029 | 0.435 | 0.450 | 0.505 | 0.469 | 0.494 | 0.551 | 0.556 | 0.578 | 0.565 | ~40 words |

![Mean S per length budget for each half-life H](figures/fig4_h_sweep.png)

H is an exchange rate between accuracy and brevity, not a measured quantity. For these GPT-2 latents, H = 20 is strong enough that the shortest explanations win on average. At H = 40, ~10-word and ~2-word explanations tie (+0.005 [-0.022, +0.032]). Only around H = 80 do ~10-word explanations have the higher mean (bootstrap CI above 0, but one-sided Wilcoxon p = 0.0505, not below 0.05), at the length where accuracy gains flatten out (see the Exp 2 curve above). These sweep comparisons are post hoc, and the budget tested at each H is the one with the highest mean, which favours it.

### H4: does selecting by S give short and accurate explanations?

| selection rule | held-out mean J [95% CI] | median tokens |
|---|---:|---:|
| pick highest J (plain detection) | 0.642 [0.604, 0.679] | 9.0 |
| pick highest S (this method) | 0.612 [0.574, 0.648] | 5.5 |
| pick shortest | 0.466 [0.425, 0.508] | 2.0 |

![Selection rules](figures/fig5_selection.png)

### Reliability

| second scoring (Spearman) | contexts | latents | expl. | J pooled | S pooled | J within | S within |
|------------------------|--------------|-------:|-------:|-------:|-------:|-------:|-------:|
| new shuffle seed (43) | same 50 | 50 | 502 | 0.961 | 0.957 | 0.909 | 0.945 |
| Llama-3.3-70B scorer | same 50 | 50 | 502 | 0.971 | 0.968 | 0.919 | 0.957 |
| other half of contexts | disjoint 25/25 | 200 | 1802 | 0.824 | 0.849 | 0.663 | 0.829 |

The two re-scorings reuse the same 50 contexts, so they measure the scorer's own noise. The split-half row scores each explanation on two disjoint halves of its contexts, which adds the noise from which contexts were drawn. *Within latent* removes each latent's mean first, since differences between latents inflate the pooled correlations. Details: [reports/reliability.md](reports/reliability.md).

![Every scored explanation, J vs length](figures/fig2_j_vs_length.png)

## Methodology

- **Subject model and SAE:** GPT-2 small, residual stream before block 6, Joseph Bloom's 24,576-latent SAE (`gpt2-small-res-jb`).
- **Latents:** 200 drawn at random (seed 0) from the 17226 (70.1%) that have both Neuronpedia LLM explanations, ≥ 45 activating contexts and ≥ 25 zero-activation rows in the export. delphi's two few-shot latents from this SAE are excluded.
- **Contexts per latent:**
  - the 20 strongest activating contexts go to the explainer only;
  - 25 activating test contexts are stratified over 5 activation-quantile bins of the export's remaining rows (all at least 10% of the latent's top activation, so weak activations are not tested);
  - 25 negatives are random 17-token OpenWebText windows on which the latent's activation is exactly 0.
- **Checking the negatives:** we run GPT-2 small + the SAE through sae_lens. On 152 of Neuronpedia's top-activating windows, our activations reproduce the exported maxima with Pearson r = 0.988.
- **Explanations:** Exp 1 scores Neuronpedia's gpt-3.5-turbo and gpt-4o-mini explanations, the top-token baseline and the random-explanation control. Exp 2 has Llama-3.1-70B write one explanation per word budget (~2 to ~40 words) plus one with delphi's default prompt, from the 20 train contexts.
- **Training:** none. No model is trained or fine-tuned (see the [run matrix](#run-matrix)).
- **Scorer:** delphi `DetectionScorer`, 5 contexts per prompt (as in Paulo et al., App. D.1), temperature 0, Llama-3.1-70B-Instruct (OpenRouter, pinned to DeepInfra, which served all 21220 main-run calls).
- **Statistics:** 95% percentile bootstrap CIs ([Efron 1979](https://doi.org/10.1214/aos/1176344552); percentile interval: [Efron and Tibshirani 1993](https://doi.org/10.1201/9780429246593), ch. 13; 10,000 resamples over latents, paired for differences), one-sided Wilcoxon signed-rank tests ([Wilcoxon 1945](https://doi.org/10.2307/3001968)), Holm correction ([Holm 1979](https://www.jstor.org/stable/4615733)).
  - H4 selects on one half of the test contexts and evaluates on the other (cross-fitting, as in [Chernozhukov et al. 2018](https://doi.org/10.1111/ectj.12097)), to avoid the winner's curse.
  - Parse failures affected 0.035% of samples.

Details: [docs/methodology.md](docs/methodology.md), [PREREG.md](PREREG.md) (including two deviations made before any main results; the second was made after the debugging pilot's results had been seen, see [exp0](reports/exp0_pilot_and_negatives.md)), [reports/](reports/).

<details>
<summary><b>Key terms, in plain words and in technical terms</b></summary>

| Term | Meaning | In plain words |
|---|---|---|
| SAE latent / feature | One unit of a sparse autoencoder trained on a model's internal activations. | A "detector" inside the model that switches on for some pattern in text. |
| Explanation | A short text describing when a latent fires, e.g. `the token "notice"`. | A label that says what the detector detects. |
| Detection scoring | An LLM sees the explanation and 5 text snippets at a time, and says which snippets the latent fires on ([Paulo et al. 2024](https://arxiv.org/abs/2410.13928), §3.3.1, App. D.1). | A quiz: given only the label, can someone pick out the right snippets? |
| BA (balanced accuracy) | (TPR + TNR) / 2: the mean of the hit rate on activating snippets and the correct-rejection rate on non-activating ones. | The quiz score, fair even if the classes are unbalanced. |
| J (Youden's J) | 2·BA − 1 = TPR − FPR. 0 = chance, 1 = perfect ([Youden 1950](https://doi.org/10.1002/1097-0142(1950)3:1%3C32::AID-CNCR2820030106%3E3.0.CO;2-3)). | How far above guessing the label gets you. |
| L | Length of the explanation in tokens (o200k_base tokenizer). | How long the label is; in these explanations one token is 0.77 words on average. |
| H (half-life) | The length at which the length factor halves the score. Pre-registered as 20 tokens. | How strongly length is penalized. |
| S | max(J, 0) · 2^(−L/H): **the proposed score**. | Accurate *and* short labels score high. |
| Explainer / scorer | The explainer LLM writes an explanation from a latent's top contexts; the scorer LLM sees only the explanation and answers yes/no per test context. Here both are Llama-3.1-70B. | One AI writes the label, another takes the quiz. |
| Hit rate / false-alarm rate | TPR = share of activating contexts the scorer says yes to; FPR = share of non-activating ones it says yes to. J = TPR − FPR. | How often the quiz-taker finds the right snippets, and how often it picks wrong ones. |
| Baseline / control / ablation | A baseline is a simple alternative the method should beat; a control should score ~0 if the measurement is valid; an ablation removes one part of the method (here the length factor, H = ∞). | Something to compare with, a sanity check, and the method with one piece taken out. |
| Held-out | Evaluated on test contexts that were not used to make the choice being evaluated. | Graded on questions you have not seen. |
| Pre-registration | Hypotheses, metrics, tests and falsification criteria written down and committed before any results existed ([PREREG.md](https://github.com/BurnyCoder/accurate-and-simple-mechanistic-interpretability-explanations/blob/main/PREREG.md)). | Calling your shot before taking it. |
| Top-token baseline | `the token "X"`, where X is the most common peak token in the strongest examples. | The laziest possible label. |
| Random control | Another latent's explanation. | A wrong label; it should score ~0. |
| Verified negatives | Random OpenWebText snippets on which the latent's activation is exactly 0 (checked by running GPT-2 small + the SAE). | Snippets where the detector is known to be off. |
| Cross-fitting | Choose an explanation using half of the test snippets, and measure it on the other half, then swap ([Chernozhukov et al. 2018](https://doi.org/10.1111/ectj.12097)). | Don't grade yourself on the questions you used to choose your answer. |
| Bootstrap CI | 95% percentile interval from resampling latents 10,000 times ([Efron 1979](https://doi.org/10.1214/aos/1176344552); [Efron and Tibshirani 1993](https://doi.org/10.1201/9780429246593), ch. 13). | The range the average would plausibly fall in with a different set of latents. |
| Wilcoxon / Holm | Paired signed-rank test ([Wilcoxon 1945](https://doi.org/10.2307/3001968)); Holm corrects p-values for running several tests ([Holm 1979](https://www.jstor.org/stable/4615733)). | Is the difference real, after accounting for running many tests? |


</details>

## Run matrix

Nothing is trained. Every run is an inference run: an LLM writes explanations (Exp 2, in the main run and the first pilot) and scores them, and every analysis recomputes from the stored predictions.

| run | results file | latent sample | latents | explanations scored | sources | scorer | batch-shuffle seed | purpose |
|---|---|---|---:|---:|---:|---|---:|---|
| pilot_discarded | `results/pilot_discarded_old_negatives/scores.jsonl` | pilot (seed 1) | 10 | 100 | 10 | llama-3.1-70b-instruct | 42 | Debugging pilot with Neuronpedia's zero-activation rows as negatives; discarded once they turned out to be near-duplicates (PREREG deviation 2). |
| pilot | `results/pilot/scores.jsonl` | pilot (seed 1) | 10 | 100 | 10 | llama-3.1-70b-instruct | 42 | Debugging pilot: the discarded pilot's explanations re-scored with the verified negatives; no claim uses it. |
| main | `results/main/scores.jsonl` | main (seed 0) | 200 | 2002 | 12 | llama-3.1-70b-instruct | 42 | Every pre-registered hypothesis (H1–H4) and every exploratory analysis. |
| retest | `results/main/scores_retest.jsonl` | reliability (seed 2, inside main) | 50 | 502 | 12 | llama-3.1-70b-instruct | 43 | Reliability: the same explanations and contexts, a new batch shuffle. |
| altscorer | `results/main/scores_altscorer.jsonl` | reliability (seed 2, inside main) | 50 | 502 | 12 | llama-3.3-70b-instruct | 42 | Reliability: the same explanations and contexts, a different scorer model. |

Each run scores every explanation source of its latents on the same test contexts. The main run and the first (discarded) pilot also generated the Exp 2 explanations (Llama-3.1-70B); the second pilot re-scored the first pilot's explanations, and the two reliability runs re-score the main run's explanations of 50 of its latents. LLM calls and cost, read from the run logs: main 21220 calls (US$6.78, the Exp 2 explanations included); the two pilot runs together 2060 (US$0.64); retest and altscorer together 10040 (US$2.03). Which OpenRouter providers served each run is in [reports/reliability.md](reports/reliability.md).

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
   - **Exp 2:** Llama-3.1-70B writes explanations at each word budget, using delphi's explainer prompt and the 20 strongest contexts.
   - **Exp 1 + Exp 2:** delphi's `DetectionScorer` asks Llama-3.1-70B, 5 contexts at a time, which contexts match each explanation.

   Every prompt and response goes, untruncated, to `logs/<timestamp>_<phase>.log` and to the terminal. Every per-context prediction goes to `results/<sample>/scores.jsonl`. Re-running skips finished jobs.
4. **`reliability`** re-scores 50 latents with a new shuffle seed, and again with Llama-3.3-70B as the scorer.
5. **`analyze`** recomputes balanced accuracy with delphi's own metric code, then derives J, L and S. It runs the pre-registered tests, then the exploratory checks: split-half reliability on disjoint contexts, H4 over 20 random cross-fit splits, the side-by-side scoreboard, the concrete examples, and test-set audits (`checks.py`: train/test passage overlap, `<|endoftext|>` positives, activation range) with H1–H4 re-run without the `<|endoftext|>` positives. It writes `results/main/numbers.json`, `figures/*` (PNGs, the H-sweep GIF, the poster PDF) and `docs/data.json` + `docs/contexts.json`, and renders this README, `reports/` and `paper/` from `templates/`. It takes a few minutes.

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

- latent samples: main 0, pilot 1, reliability 2;
- delphi's batch shuffle 42 (43 for the re-test);
- analysis seed 0, with 10,000 bootstrap resamples.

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

