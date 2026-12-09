# Design: long-task agent eval with sampled review

## Problem

Agents increasingly do long jobs (build and maintain a codebase over many steps) where there is no single right
answer and nobody can afford to read every step. We want three things from an eval:

1. **A grade without a gold answer.** Score the end state against a rubric of requirements instead of comparing
   to one reference output.
2. **Trust in the grader.** Before using an LLM judge at scale, measure how often it agrees with reference labels,
   with uncertainty, and tune its decision threshold on held-out data.
3. **Cheap oversight.** Rank the agent's steps by risk so a reviewer reading a small fraction of them catches most
   of the errors, and report what that reviewer misses.

Plus a measurement of *where autonomy breaks down*: success, and retention of early requirements, as the number of
sequential steps grows.

## Task suite

Three families (`inventory`, `textkit`, `ledger`), 12 sequential change requests each, all against one Python
module. A task of length L is the first L steps, so lengths 3, 6 and 12 share the same early requirements; that lets us
ask whether the first three requirements still hold at the end of a 12-step run ("retention").

Steps were written to stress long-horizon memory: cross-cutting changes (case-insensitive names, `None` inputs,
overdraft limits), refactors that must keep old APIs working (renames with aliases, a new class wrapping functions),
and data-model changes (multiple warehouses) that touch every earlier method.

Many implementations are valid. Each step has:

| field | used by |
|---|---|
| `instruction` | the agent, only at that step |
| `rubric` | the LLM judge |
| `check` | hidden executable check; the reference label |

The reference solutions in `tests/reference/` pass every hidden check (unit tested), so the checks are satisfiable
and mutually consistent (one inconsistency between step 2 and step 6 of textkit was found this way and fixed).

## Agent runner

`lte.agent.run_task` gives the model, per step: the project goal, the current module, its own `NOTES.md`, and the
current change request. It never sees earlier change requests: NOTES.md is its only memory. It answers with whole-file
blocks plus new notes and a self-reported confidence. Every step is logged to `trajectory.jsonl` (raw reply, parsed
confidence, diff stats, compile status, cost, check results, label) and a full checkpoint directory is copied.

Hidden checks run after every step in a separate `python -I` process with a timeout. That isolates crashes and
infinite loops; it is **not** a security sandbox. The agent's code is model-written library code on a local machine;
running untrusted agents would need a container or VM (the harness only needs `run_checks` swapped out).

### Step labels

After step t the checks for requirements 1..t run. Step t is an error if:

* `incomplete`: its own new requirement fails, or
* `regression`: a requirement that passed after step t-1 fails now, or
* `crash`: the module no longer imports (or times out), or
* `format`: the reply could not be parsed (workspace unchanged).

A broken state that persists makes later steps whose checks touch the broken code fail too; those are labelled as
errors as well. That is deliberate (the state at that step is wrong), but it means "errors" counts steps, not root
causes. The report also gives the first error step per run.

## Judges

* **Rubric judge** (`sonnet` and `haiku`): reads the final code, cannot run it, grades every rubric item pass/fail
  with a confidence. Agreement with the reference labels is reported per item (accuracy, Cohen's kappa) and per run
  (does the judge's "all requirements pass" match the checks'). CIs: Wilson for proportions, cluster bootstrap over
  runs for item metrics (items in one run are not independent).
* **Calibration:** the judge's verdict+confidence is mapped to p(pass). The pass threshold is tuned on half of the
  runs and evaluated on the other half (2-fold by run), so the calibrated number is a held-out number.
* **Step-risk judge** (`haiku`): sees the requirements so far, the step's change request and the step's diff, and
  outputs the probability that the step left some requirement unmet. Feeds the sampler.

### Reference labels vs hand labels

The spec asks for calibration against hand-labelled runs. Executable checks are used as the reference labels here
because they are exact and repeatable. `lte label <run_id>` collects human pass/fail labels into
`labels/human.jsonl`; when that file exists the report adds human-vs-check and judge-vs-human agreement. No human
labels have been collected yet, so those numbers are TBD in RESULTS.md.

## Review sampler

Each step gets features a reviewer has for free: LLM step risk, lines removed (absolute and as a fraction of the old
file), lines added, low self-confidence, compile failure, parse failure, task tags (cross-cutting / refactor) and
position in the run. Strategies:

| strategy | score |
|---|---|
| random | uniform (averaged over 200 orders) |
| last_steps | later steps first |
| heuristic | hand-set: compile/format failures, then removed fraction, low confidence, tags |
| llm_risk | step-risk judge only |
| combined_lofo | logistic regression on all features, trained leave-one-family-out (scores for a family come from a model that never saw it) |

The reviewer reads the top b-fraction of steps from the whole pool. We report recall of erroneous steps at
b = 10/20/30/50%, the budget needed for 80/90/100% recall, AUROC, and which errors the best strategy misses at 30%.

## Reproducibility

Every model call goes through `lte.llm.complete`, which caches by sha256(model, system, prompt, sample) in
`cache/llm/`. The cache is committed. `LTE_REPLAY=1 bash scripts/run_experiment.sh` rebuilds every run, judgement and
the report with zero model calls; CI does exactly this and fails if the headline numbers differ from the committed
`results/report.json`. Sampling temperature can't be set through the Claude CLI, so `sample` is part of the cache key:
repeated samples are separate calls, and replay returns the same reply for each.

## Limits

* Scale: 3 families x 12 steps, 2 agent models, 4 samples per (family, length). Enough to see effects with wide CIs,
  not to rank models.
* One module per task; real long tasks span many files and tools.
* The judge reads code without running it. A judge with a sandbox could do better; that would be a different judge.
* Hand labels: none yet (see above).
