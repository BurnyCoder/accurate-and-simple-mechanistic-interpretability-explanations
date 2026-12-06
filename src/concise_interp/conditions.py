"""Names, roles, display labels and order of the explanation sources ("conditions").

Global context: every scored explanation has a condition (PREREG section 5). The analysis groups
by it, the figures and tables label it, and H4 picks among some of them. Keeping the names here
means `analysis`, `hypotheses`, `figures` and `render` cannot drift apart.
"""

from . import config

BUDGET_CONDITIONS = [f"gen_b{b}" for b in config.BUDGETS]  # Exp 2, asked for ~B words
EXP1_CONDITIONS = ["gpt35", "gpt4omini", "top_token", "random"]  # existing, baseline, control
CANDIDATES = [*BUDGET_CONDITIONS, "gen_unconstrained", "gpt35", "gpt4omini"]  # H4 candidate set
ORDER = ["random", "top_token", "gpt35", "gpt4omini", *BUDGET_CONDITIONS, "gen_unconstrained"]

# Table labels (README, reports, paper).
LABELS = {"gpt35": "gpt-3.5-turbo (Neuronpedia)", "gpt4omini": "gpt-4o-mini (Neuronpedia)",
          "top_token": "top-token baseline", "random": "random-explanation control",
          "gen_unconstrained": "Llama-3.1-70B, delphi default prompt",
          **{f"gen_b{b}": f"Llama-3.1-70B, ~{b} words" for b in config.BUDGETS}}
# Shorter labels for figure axes, where the table labels would not fit.
SHORT_LABELS = LABELS | {"random": "random control", "gen_unconstrained": "Llama-70B unconstrained",
                         **{f"gen_b{b}": f"Llama-70B ~{b} words" for b in config.BUDGETS}}
ROLE = {"gpt35": "existing", "gpt4omini": "existing", "top_token": "baseline", "random": "control",
        **{c: "Exp 2" for c in [*BUDGET_CONDITIONS, "gen_unconstrained"]}}

# Scoreboard (exploratory, analysis.scoreboard): H4's selection rules, the H = inf ablation and
# fixed sources, all scored on H4's cross-fit halves. Rows in display order, with roles and labels.
SCOREBOARD_FIXED = ["top_token", "gpt4omini", "gen_b2", "gen_b40", "random"]
SCOREBOARD_ORDER = ["argmax_s", "argmax_j", "argmax_s_inf", "argmin_l", *[f"always_{c}" for c in SCOREBOARD_FIXED]]
RULE_ROLE = {"argmax_s": "method", "argmax_j": "baseline", "argmax_s_inf": "ablation", "argmin_l": "baseline",
             **{f"always_{c}": "control" if c == "random" else "baseline" for c in SCOREBOARD_FIXED}}
RULE_LABELS = {"argmax_s": "pick by S (this method)", "argmax_j": "pick by J (plain detection)",
               "argmax_s_inf": "pick by S at H = ∞ (length factor removed)", "argmin_l": "pick the shortest",
               **{f"always_{c}": f"always {LABELS[c]}" for c in SCOREBOARD_FIXED}}
RULE_SHORT = RULE_LABELS | {"argmax_s": "pick by S (method)", "argmax_j": "pick by J", "argmax_s_inf": "H = ∞ ablation",
                            **{f"always_{c}": f"always {SHORT_LABELS[c]}" for c in SCOREBOARD_FIXED}}
