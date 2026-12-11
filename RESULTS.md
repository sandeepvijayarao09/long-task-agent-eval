# Results

Everything below comes from `results/report.json`, produced by `bash scripts/run_experiment.sh` on 2026-12-09
(Apple M5 Pro). Every model call is in `cache/llm/`; `LTE_REPLAY=1 bash scripts/run_experiment.sh` rebuilds the
same report with zero model calls, and CI checks that the replayed headline matches.

## Setup

| | |
|---|---|
| task families | 3 (`inventory`, `textkit`, `ledger`), 12 sequential change requests each |
| task lengths | 3, 6, 12 steps (prefixes of each family) |
| agent models | `claude-haiku-4-5`, and `haiku` (the Claude CLI alias, which resolved to `claude-haiku-5-5`) |
| samples | 4 per (family, length, model) |
| total | 72 runs, 504 agent steps |
| rubric judges | `sonnet` (resolved to `claude-sonnet-5-5`) and `haiku`, reading final code only |
| step-risk judge | `haiku` |
| reference labels | hidden executable checks per requirement (reference solutions pass all of them; unit tested) |
| model spend for the final data | agent $6.28, judges $1.69 (API-equivalent, from the CLI's `total_cost_usd`) |

## 1. Where autonomy breaks down: success vs task length

"Success" = every requirement of the task passes its hidden check at the end of the run. 95% Wilson CIs, 12 runs per cell.

| agent | L=3 | L=6 | L=12 |
|---|---|---|---|
| claude-haiku-4-5 | 11/12 = 91.7% [64.6, 98.5] | 9/12 = 75.0% [46.8, 91.1] | 2/12 = 16.7% [4.7, 44.8] |
| claude-haiku-5-5 | 12/12 = 100% [75.7, 100] | 12/12 = 100% [75.7, 100] | 12/12 = 100% [75.7, 100] |

Mean fraction of requirements passing for haiku-4-5: 97.2% → 94.4% → 84.7%. Retention of the first three
requirements at the end of the run: 35/36 → 33/36 → 32/36.

![success vs length](results/success_vs_length.png)

Findings:

* **Haiku 4.5 breaks down with length; Haiku 5.5 does not, at this length.** The suite does not separate the newer
  model at 12 steps; longer or multi-file tasks are needed to find where it breaks (TBD).
* **Where errors happen (haiku-4-5, 12-step runs):** step 10 in 7 of 12 runs and step 3 in 4 of 12. Step 10 is the
  data-model change (warehouses, account listing) that touches every earlier method.

![errors by step](results/error_rate_by_step.png)

* **Main failure modes** (26 new-error steps, all haiku-4-5): 21 `incomplete` (the step's own requirement fails), 5
  `regression` (a requirement that passed one step earlier now fails). 6 more steps failed only because of an older
  bug (`inherited`), which is not counted as a new error. No crashes and no unparseable replies. Recurring causes,
  from the check errors:
  * an attribute shadowing a method (`self.items = {}` hides `items()`, `self.accounts` hides `accounts()`,
    `self.history` hides `history()`): `inventory#3` failing in 4 final states, `ledger#10` in 4;
  * changing a public return shape during a refactor (history tuples grew a warehouse field at step 10);
  * ignoring a detail of a cross-cutting rule (`word_count` still counted punctuation-only tokens: `textkit#3`, 4 runs).

## 2. Rubric judge vs reference labels

504 rubric items over 72 runs. Item CIs are cluster bootstrap over runs (2000 resamples); run CIs are Wilson.

| judge | run-level agreement | item accuracy | item Cohen's kappa | judge pass / check fail | judge fail / check pass |
|---|---|---|---|---|---|
| sonnet | **66/72 = 91.7%** [83.0, 96.1] | 96.0% [93.9, 98.0] | **0.62** [0.41, 0.78] | 9 | 11 |
| haiku | 62/72 = 86.1% [76.3, 92.3] | 96.4% [94.6, 98.2] | 0.64 [0.40, 0.79] | 10 | 8 |

On the haiku-4-5 runs only (the ones with failures), Sonnet's run agreement is 31/36 = 86.1% and its item kappa 0.61.
Item accuracy is high mostly because 95% of items pass (477/504); kappa is the more honest number.

**Calibration.** The pass threshold on the judge's confidence was tuned on half the runs and tested on the other half
(2 folds). It did not help: Sonnet's tuned thresholds were 0.15 and 0.25, with held-out accuracy 96.8% and 95.6%
(raw verdict 96.0%) and held-out kappa 0.54 and 0.54, below the raw verdict's 0.62. Haiku's were 0.50 and 0.35, with
held-out accuracy 96.0% and 96.4% and kappa 0.62 and 0.55 (raw 96.4%, 0.64). The raw verdict is already the best
operating point here (`judges.*.calibrated_threshold_2fold` in `results/report.json`).

**Hand labels: TBD.** No human labels have been collected yet. `lte label <run_id>` records them in
`labels/human.jsonl`, and the report then adds human-vs-check and judge-vs-human agreement.

## 3. Review sampler: effort saved and what it misses

Pool: all 504 steps, 26 of them new errors (5.2%). The reviewer reads the top-scored fraction of steps.

| strategy | recall @10% | @20% | @30% | @50% | steps needed for 90% recall | AUROC |
|---|---|---|---|---|---|---|
| random (mean of 200 orders) | 10.5% | 20.4% | 31.1% | 51.3% | 88.7% | 0.50 |
| last steps first | 11.5% | 26.9% | 46.2% | 50.0% | 84.5% | 0.56 |
| heuristic (diff shape, confidence, tags) | 19.2% | 26.9% | 30.8% | 46.2% | 87.9% | 0.46 |
| **LLM step risk (haiku)** | 69.2% | 80.8% | **88.5% (23/26)** | 96.2% | **35.3%** | **0.91** |
| combined, leave-one-family-out logistic | 73.1% | 80.8% | 84.6% | 88.5% | 68.3% | 0.87 |

![sampler](results/sampler_recall.png)

* **Effort saved:** to catch 90% of the new errors the reviewer reads 35% of steps with the LLM-risk ranking, against
  89% with random sampling.
* **What it misses at a 30% budget:** 3 errors, all `incomplete`: inventory 12-step sample 0 step 5 (case-insensitive
  names), textkit 12-step sample 1 step 11 (the TextStats refactor), and textkit 6-step sample 2 step 3 (punctuation-only
  tokens). These are small behaviour slips inside otherwise plausible diffs.
* Cheap diff and confidence signals were no better than random (AUROC 0.46), and adding them to the LLM score in a
  model trained on other families made recall at 30% worse (84.6% vs 88.5%). With only 26 positives these
  differences are within noise; the gap between either and random is not.
* Restricted to haiku-4-5 steps only (252 steps, 26 errors), LLM risk still catches 88.5% at 30% (AUROC 0.90).

## Resume bullets (measured)

* Built a rubric-graded eval for long agent tasks; judge agreed with executable-check labels on 66/72 runs (91.7%,
  95% CI 83-96%; item kappa 0.62). Hand-label agreement: TBD.
* Designed a step sampler that caught 88.5% (23/26) of new agent errors while reviewing only 30% of steps
  (random sampling: 31%).

## Addendum, 2026-12-11: confidence intervals and a small fresh sample

The headline numbers above (from `results/report.json`) are unchanged. `scripts/expanded_stats.py` adds CIs from the
repo's own stats code:

* LLM step risk on the original pool: recall at 30% = 23/26, Wilson 95% CI [71.0, 96.0]; AUROC 0.91, run-clustered
  bootstrap CI [0.84, 0.97].
* Sonnet judge: 66/72 runs, Wilson CI [83.0, 96.1]; item kappa 0.62 [0.41, 0.78].

A fresh live sample (`claude-haiku-4-5`, L=12, sample 4, 3 runs, 36 steps; responses in `cache/llm/`) was added on
2026-12-11. Nothing was tuned on it. It has 4 new-error steps, and the LLM risk ranking catches all 4 at a 30%
budget (AUROC 0.98). The Sonnet judge agrees with the checks on 2 of 3 runs. With all 75 runs: recall at 30% =
27/30 = 90.0% [74.4, 96.5], AUROC 0.91 [0.86, 0.97], and Sonnet run agreement 68/75 = 90.7% [82.0, 95.4].
These are in `results/expanded-2026-12-11/` (`headline_cis.json`, plus `report.json` and plots for the 75-run set).
A larger re-run of 72 more Haiku 4.5 runs (samples 4-11) was completed, but its responses were lost before they were
committed, so it is not reported here.
