# Local controls and full cross-task results

## Passage selection versus ordering

On 1,000 MuSiQue questions with cached OpenIE, the same Llama 3.1 8B Q5_K_M reader saw five passages per question. Only 490 restored prompts differed from both prior arms. Identical inputs reused cached answers.

| Selection | Order | Answer F1 | Exact match |
|---|---|---:|---:|
| PPR | PPR | 25.76% | 18.6% |
| Extension C | PPR | 29.11% | 21.9% |
| Extension C | Greedy | 29.55% | 22.4% |

Changing the set while retaining PPR order added 3.35 F1 points (95% CI +1.69 to +5.01). Reordering that set added 0.44 points (-0.53 to +1.47). The main gain persisted without greedy ordering. [Paired results by hop count](order-control.csv)

## Sensitivity

Every cell uses the same 1,000 questions and the original shared-entity graph. Relevance, coverage and redundancy coefficients stayed at 0.65, 0.15 and -0.15. The pool size changes both the eligible passages and the normalization range. A pool of five permits reordering only. A zero bridge coefficient still rewards query coverage and penalizes redundancy.

| Candidates | Bridge weight | Recall@5 | Complete@5 | F1 |
|---:|---:|---:|---:|---:|
| 10 | 0.20 | 53.92% | 22.9% | 28.26% |
| 30 | 0 | 52.03% | 19.0% | 26.12% |
| 30 | 0.20 (original) | 55.21% | 25.0% | 29.55% |
| 100 | 0.20 | 56.90% | 27.7% | 31.06% |
| 100 | 0.50 | 56.95% | 31.4% | 32.53% |
| 100 | 0.75 | 56.10% | 32.2% | 32.53% |

Widening the original pool from 30 to 100 increased median selection time from 1.73 to 6.38 ms. At weight 0.20, 46 of 166 four-hop questions had all evidence in the top 100, but none retained all four passages in the final five. No setting recovered more than two complete four-hop sets.

The 42 settings share the evaluation set. Keep 30 and 0.20 as the primary result. The two highest F1 values round to the same score and need independent validation. The NV-Embed-v2 reference still leads at 33.93%. [All 42 configurations and hop strata](sensitivity.csv) use fractions. Retrieval deltas compare against plain PPR. QA columns labeled connected compare against the original extension.

## Full cross-task evaluation

The [expanded results](cross-task-full.csv) supersede the 917-pair pilot for cross-task claims. The lightweight graph uses titles and capitalized phrases across all seven tasks. Its MuSiQue baseline differs from the cached OpenIE experiment above. Both arms use the same reader and candidate pool within each pair.

| Dataset | Pairs | PPR F1 | Extension F1 | Change in points (95% CI) |
|---|---:|---:|---:|---:|
| NaturalQuestions | 1,000 | 60.45% | 60.28% | -0.17 [-1.49, +1.17] |
| PopQA | 1,000 | 64.49% | 64.82% | +0.32 [-1.03, +1.62] |
| MuSiQue | 1,000 | 25.11% | 28.21% | +3.11 [+1.48, +4.66] |
| 2Wiki | 1,000 | 45.40% | 48.66% | +3.26 [+1.28, +5.15] |
| HotpotQA | 1,000 | 61.31% | 64.09% | +2.78 [+1.16, +4.42] |
| LV-Eval | 124 | 9.03% | 13.29% | +4.26 [+0.61, +8.08] |
| NarrativeQA | 293 | 20.71% | 19.54% | -1.17 [-2.82, +0.31] |

All four multi-hop intervals exclude zero. The other three intervals permit both gains and losses. Paired bootstrap intervals use 2,000 question-level draws, seed 592, without multiplicity adjustment or clustering by document. Deltas use unrounded values. Blank or truncated answers count as zero, including seven arm-level blanks across the full transfer runs. These tests evaluate local retrieval, not the full 70B pipeline.

## Reproduce

Finish [local QA](../LOCAL.md) with 1,000 questions. Keep the server running. In the original PowerShell window, use the same Python environment for the controls and seven-dataset comparison.

```powershell
& $py "$ext/order_control.py"
& $py "$ext/sensitivity.py"
& $py "$ext/sweep_qa.py"
& $py "$ext/cross_fetch.py"
& $py "$ext/cross_task.py"
& $py "$ext/cross_eval.py" popqa nq_rear musique 2wikimultihopqa hotpotqa narrativeqa_dev_10_doc lveval musique-original
& $py "$ext/cross_single.py"
& $py "$ext/cross_eval.py" --qa 1000 nq_rear popqa hotpotqa 2wikimultihopqa musique narrativeqa_dev_10_doc lveval
& $py "$ext/sensitivity_report.py"
```

The last command regenerates the three summary CSVs in this folder. Per-question results stay under `.unity/local/`. The commands use CPU embeddings. I also used [GPU encoding](CROSS_TASK.md) for the larger corpora. Batching can affect generation and timings.
