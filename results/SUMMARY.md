# Observed benchmark results

Model: `openai/gpt-oss-120b` (api); development reports: 3; held-out reports: 3; 5 condition(s) per report.
Development-selected confidence cutoff: 0.95; error/review costs: 100 / 5.

| Method | Coverage | Original-answer success | Incorrect acceptance | Selective error | Cost per 100 |
|---|---:|---:|---:|---:|---:|
| Direct LLM | 53.33% | 26.67% | 26.67% | 50.00% | 2900.00 |
| Calculator | 80.00% | 33.33% | 46.67% | 58.33% | 4766.67 |
| Verified agreement | 26.67% | 26.67% | 0.00% | 0.00% | 366.67 |
| Selective agent | 0.00% | 0.00% | 0.00% | nan% | 500.00 |

The target is agreement with the original FinQA execution answer. Corrupted variants may have a different logically correct answer or may remain answerable. This is not counterfactual accuracy, verified insufficiency detection, or a causal estimate. Review is assumed to resolve errors without additional loss beyond the review cost. Confidence is subjective.

| Paired difference (agent minus direct) | Estimate | 95% percentile interval |
|---|---:|---:|
| loss | -24.0000 | [-57.0000, 0.0000] |
| incorrect | -0.2667 | [-0.6000, 0.0000] |
| answered | -0.5333 | [-1.0000, 0.0000] |
| correct | -0.2667 | [-0.8000, 0.0000] |

Intervals resample entire original-question clusters, conditional on fixed outputs and the selected development cutoff. They do not capture model, prompt, or dataset variation.

## Figures

![decision outcomes](decision_outcomes.png)

![stress heatmap](stress_heatmap.png)

![risk coverage](risk_coverage.png)

![cost sensitivity](cost_sensitivity.png)

![failure taxonomy](failure_taxonomy.png)

![bootstrap](bootstrap.png)
