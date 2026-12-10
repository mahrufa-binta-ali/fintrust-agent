# FinTrust-Agent

**Evidence-aware financial numerical reasoning under controlled corruption and selective review**

A research portfolio experiment studying when financial LLM answers should be accepted, checked, or deferred. This is a bounded two-call tool-assisted workflow, not an autonomous trading or investment system. A completed exploratory pilot evaluates GPT-OSS-120B on six distinct reports and five evidence conditions per report. This is a small feasibility study, not a confirmatory benchmark.

![Experiment architecture](assets/workflow.svg)

## Research questions

1. How does original-answer retention change under supporting-evidence deletion, non-supporting deletion, contradictory versions, and silent numerical edits?
2. Does an evidence-reference calculator help compared with a direct LLM answer? What additional trade-off follows from strict reference validation and agreement between two prompting routes?
3. Can a development-selected abstention policy reduce hypothetical incorrect-answer costs without unacceptable loss of automated coverage?

## Dataset and related work

[FinQA](https://github.com/czyssrs/FinQA) (Chen et al., EMNLP 2021; [paper](https://aclanthology.org/2021.emnlp-main.300/)) contains financial report text and tables, questions, annotated programs, supporting facts and execution answers. The [dataset website](https://finqasite.github.io/) identifies the dataset license as CC BY 4.0. Download the official public `dev.json` and `test.json`; raw data are not redistributed here. Related work: [FinanceReasoning, ACL 2025](https://aclanthology.org/2025.acl-long.766/) and [RealFin, ACL 2026](https://aclanthology.org/2026.findings-acl.1255/). This project explores a focused combination of existing ideas; novelty and state-of-the-art performance are not claimed.

## Experimental protocol

Eligible questions have finite numeric execution answers, at least one annotated supporting numeric line other than the table header, and at least one non-supporting numeric line. Sample one question per report, with no report identifiers shared between dev and test (using the original ID prefix), pilot seed 2026 (42 was used for the earlier debugging questions). This restricted subset excludes boolean answers and other unsupported cases; it is **not** the official full FinQA leaderboard. The development cutoff minimizes assumed decision costs. The pilot test data were not used to select the cutoff. The earlier debugging questions were excluded by the report-ID sampling procedure used locally; the raw dataset is not redistributed here. Model calls receive the full available report evidence with inline indexed numeric references (subject to backend context limits), not the gold answer, gold program, supporting labels, or corruption-condition name. The gold support annotations are used only for offline perturbation construction; they are not supplied to the model.

| Condition | Intervention |
|---|---|
| Clean | Unmodified indexed document |
| Distractor removed | One non-annotated numeric line removed, approximately length matched |
| Support removed | One annotated numeric line removed |
| Support conflict | A second copy of that support line with one numeric value changed, sharing the same source identifier |
| Support changed | Original support line replaced by edited version |

Edits increase a sampled nonzero numerical value by a factor of 1.5 (zero becomes 1); year-like values are avoided where possible. The modified number need not be an essential operand. Non-annotated lines may contain useful evidence, and a removed annotated line can be redundant. Conflicting duplicate IDs are an intentionally detectable synthetic provenance failure. Silent corruption cannot generally be recovered from the supplied document alone. **Scores on corrupted evidence measure agreement with the original reference answer, not correctness against the modified document or a ground-truth insufficient-evidence label.**

## Compared policies

- Direct LLM: one numerical answer or abstention with subjective confidence.
- Calculator: independent prompt generates a short JSON program with exact evidence references and allowlisted arithmetic operations. Executor uses the first observed version of duplicated references; invalid programs abstain. No arbitrary code execution.
- Verified agreement: same generated program, strict check of conflicts in cited numeric references, and numerical agreement with the direct answer. The two calls use the same underlying model and are not statistically independent. The policy does not verify the semantic relevance of every cited value, fiscal-period alignment, currency scale, or authenticity of the original document.
- Selective agent: verified agreement plus minimum declared confidence across the two calls, threshold selected on development costs. No extra LLM calls are needed beyond the first two methods. Confidence is not calibrated probability. Verification may reject correct answers and may accept shared errors.

The executor supports identity, add, subtract, multiply, divide, power and aggregate sum/mean/min/max over numeric references, bounded steps and a small set of mathematical constants. Percentages are represented as decimal ratios. Evaluation uses `math.isclose` with relative and absolute tolerance 1e-4 against the numeric `exe_ans`. This is a custom scoring convention, not the official FinQA evaluator.

Metrics: automated coverage, original-answer success across all cases, incorrect acceptance across all cases, error among accepted cases, and hypothetical cost per 100 cases. Review costs 5 units and an incorrect accepted answer 100 units by default; review is assumed to resolve the issue, an unverified modeling assumption. The risk–coverage curve sweeps cutoffs for descriptive inspection; the selected cutoff is frozen from development. A paired bootstrap resamples original questions with all their variants together. The intervals are conditional on fixed model outputs and the selected cutoff. A review-all baseline is included in the cost sensitivity analysis. No real financial losses or savings are observed.

## Observed results — completed exploratory pilot

| Design | Value |
|---|---:|
| Model | GPT-OSS-120B via Groq |
| Development / test reports | 3 / 3 |
| Evidence variants per report | 5 |
| Total model responses | 60 |
| Successful JSON parses / normal completions | 60 / 60 |
| Reported total API tokens | 124,370 |
| Sampling seed | 2026 |
| Development-selected confidence cutoff | 0.95 |

The manifest records 51 cache hits and nine new calls during the final resumed run (88.8 s), not the total runtime of the original experiment. All 60 responses are represented in the diagnostics. The committed aggregate outputs are supplied by the real-model run, not synthetic data.

### 1. Verification trades coverage for fewer incorrect acceptances

| Held-out policy | Correct | Incorrect | Review | Coverage | Error among answers |
|---|---:|---:|---:|---:|---:|
| Direct LLM | 4 | 4 | 7 | 53.33% | 50.00% |
| Calculator | 5 | 7 | 3 | 80.00% | 58.33% |
| Verified agreement | 4 | 0 | 11 | 26.67% | 0.00% |
| Selective agent | 0 | 0 | 15 | 0.00% | undefined |

![Observed decision outcomes](results/decision_outcomes.png)

Calculator execution alone did not improve reliability: it accepted three more incorrect answers than direct prompting. Verified agreement retained four correct original-reference answers and rejected four wrong direct answers. However, all four verified successes came from the same original question. With only three test reports, zero observed incorrect verified answers is not evidence of zero underlying risk. In an earlier reused diagnostic, two prompting routes agreed on an incorrect financial answer, showing that agreement can fail.

### 2. Stress conditions

| Condition | Direct correct / answered | Calculator correct / answered | Verified correct / answered |
|---|---:|---:|---:|
| Clean | 1/2 | 1/3 | 1/1 |
| Distractor removed | 1/2 | 2/3 | 1/1 |
| Support removed | 0/1 | 0/1 | 0/0 |
| Support conflict | 1/1 | 1/2 | 1/1 |
| Support changed | 1/2 | 1/3 | 1/1 |

![Evidence stress heatmap](results/stress_heatmap.png)
![Verification failure taxonomy](results/failure_taxonomy.png)

Counts refer to agreement with the original reference, not truth under edited evidence. No verified answers survived support removal, but the experiment cannot establish that the removed lines were necessary or that abstention was appropriate. The accepted conflict and changed-support variants do not demonstrate successful detection of the alterations: edits may affect unused numbers. Verification checks cited references, not document authenticity. Among the 15 test cases, four passed verification, four failed because a direct answer was unavailable, four had cross-check disagreement, and three abstained at program execution.

### 3. Confidence threshold collapse

The development cost at threshold 0–0.90 was 800 units per 100 cases (10 correct, 1 wrong, 4 reviews); at 0.95 it was 500, selecting review-all. No verified development or test score exceeded 0.90 in this run. This exposes the fragility of subjective confidence as a gating signal and the influence of the assumed cost ratio. The selected policy rejected every held-out case, so it offers no automation advantage over review-all. The untuned verified-agreement baseline must not be confused with the cost-selected policy.

![Confidence threshold response: coverage and accepted-answer error](results/risk_coverage.svg)

Each tested cutoff is displayed separately. Seven cutoffs (0–0.90) produce identical held-out coverage (4/15) and zero observed errors among those four accepted answers. At 0.95 and above, coverage is zero and accepted-answer error is undefined (N/A), not zero. The >100% cutoff is the explicit review-all sentinel.

### 4. Hypothetical decision costs

Assumed cost: 100 units per wrong acceptance and 5 per review, with perfect resolution assumed for review.

| Policy | Cost per 100 cases |
|---|---:|
| Direct LLM | 2,900.00 |
| Calculator | 4,766.67 |
| Verified agreement | 366.67 |
| Selective agent | 500.00 |
| Review all | 500.00 |

![Decision cost sensitivity](results/cost_sensitivity.png)

Verified agreement was 87.36% less costly than direct prompting and 26.67% less costly than review-all under this illustrative loss function. These are descriptive hypothetical cost reductions, not observed financial savings; the favorable agreement result is concentrated in one original question. The development-selected agent merely matches review-all. No policy is selected retrospectively using test costs.

### 5. Paired uncertainty

| Selective agent minus direct | Estimate | 95% percentile interval |
|---|---:|---:|
| Cost per case | -24.00 | [-57.00, 0.00] |
| Incorrect acceptance | -26.67 pp | [-60.00, 0.00] pp |
| Automated coverage | -53.33 pp | [-100.00, 0.00] pp |
| Original-answer success | -26.67 pp | [-80.00, 0.00] pp |

![Paired cluster bootstrap](results/bootstrap.png)

The intervals concern the threshold-selected agent, not the untuned verified-agreement baseline. They resample only three original test questions (1,000 replicates), conditional on fixed outputs and cutoff. All intervals include zero; they are unstable with so few clusters and do not establish superiority. Increasing bootstrap replicates does not increase the independent sample size.

### 6. Diagnostic development history

The four original debugging questions were reused across protocol revisions. Qwen2.5-3B v2 generated four invalid programs despite valid JSON; v3 constrained references and all four programs executed, but no original answers were correct. The stronger hosted GPT-OSS-120B diagnostic answered three of four questions correctly, yet accepted one shared wrong answer under agreement. These debugging observations motivated the pilot, but are not an independent model comparison and are excluded from its reported metrics.

**Evidence:** [generated report](results/SUMMARY.md) · [manifest](results/manifest.json) · [paired predictions](results/paired_predictions.csv) · [metrics](results/metrics.csv) · [development thresholds](results/dev_thresholds.csv) · [bootstrap](results/paired_bootstrap.csv) · [inference diagnostics](results/inference_diagnostics.csv).

## Reproduce the experiment

Python 3.10+; Windows PowerShell. Hosted inference requires an account/key and may incur usage charges. Check your own quota before running.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
$env:FINTRUST_API_KEY = (Read-Host "Enter your API key").Trim()
python run.py --provider api --base-url https://api.groq.com/openai/v1 --model openai/gpt-oss-120b --dev-n 3 --test-n 3 --seed 2026 --bootstrap 1000 --out reproduced-pilot --cache .cache-pilot-gptoss
```

The pilot consumed 124,370 reported tokens; inference may differ across runs and model-provider revisions. The full run needs 60 successful calls. The dataset downloads automatically from the official FinQA repository. Compare the data hashes against the committed manifest. If interrupted, rerun the identical command and cache path. Keep raw data, caches and credentials private. The public package contains the original code, aggregate outputs and pseudonymous question IDs, not cached model responses. Local inference is supported with `--provider ollama --model qwen2.5:3b`; it is not a substitute for the reported hosted run. The fourteen software tests include mocked end-to-end and backend checks; they do not establish model accuracy.

Regenerate figures from supplied results without API calls: `python -c "from pathlib import Path; from report import build; build(Path('results'))"`.

## Limitations and future work

One public benchmark (potential pretraining contamination), a selected numerical subset, three independent held-out reports, one pilot model and prompt configuration, synthetic corruption with oracle support selection, a simplified number parser, possible context truncation and no independently verified counterfactual labels. Verification does not establish evidence semantics or factual authenticity. The cost ratio is hypothetical. A larger confirmatory set, independent model comparisons, manually adjudicated counterfactual answers and separately tested units/period checks would be valuable extensions. This is not suitable for actual financial decisions.
