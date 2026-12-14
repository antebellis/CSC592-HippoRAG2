# Cross-task pilot

See [full results](SENSITIVITY.md) for the expanded run.


The selector improved passage recall on four of five labeled datasets. On NaturalQuestions it lost 0.73 points of recall (95% CI −1.49 to +0.05). Answer F1 fell slightly on NaturalQuestions and NarrativeQA. Both intervals include zero, so these tests cannot establish either a loss or equivalence.

| Dataset | Recall@5, PPR → C | QA pairs | F1, PPR → C | F1 change, points (95% CI) |
|---|---:|---:|---:|---:|
| NaturalQuestions | 68.85 → 68.12 | 100 | 67.97 → 67.17 | −0.80 [−4.80, +2.40] |
| PopQA | 51.30 → 53.20 | 100 | 64.65 → 66.89 | +2.24 [−1.81, +6.56] |
| MuSiQue | 50.66 → 53.59 | 100 | 18.39 → 18.87 | +0.48 [−4.10, +5.17] |
| 2Wiki | 72.18 → 74.88 | 100 | 44.89 → 46.09 | +1.20 [−4.00, +6.20] |
| HotpotQA | 87.40 → 89.90 | 100 | 55.19 → 56.98 | +1.79 [−3.26, +7.16] |
| LV-Eval | — | 124 | 9.03 → 13.29 | +4.26 [+0.61, +8.08] |
| NarrativeQA | — | 293 | 20.71 → 19.54 | −1.17 [−2.82, +0.31] |

## Interpretation

- Recall uses 1,000 questions per labeled corpus. LV-Eval and NarrativeQA lack passage labels. On factual QA, annotated passages may be interchangeable. Complete@5 need not imply every passage was necessary.
- QA uses fixed random samples (seed 592) or the entire supplied set for LV-Eval and NarrativeQA. Paired question bootstrap, 2,000 draws, unadjusted for multiple comparisons. Questions sharing stories may be correlated. Only LV-Eval's F1 interval excludes zero. Nine scores improved and one declined.
- Both arms use the same BGE-small graph, top 30, reader and prompt. Titles and capitalized phrases approximate entities across all seven datasets. This differs from the original local MuSiQue run with cached OpenIE and from full HippoRAG 2. The short-answer prompt can disadvantage narrative answers.
- On all 1,000 MuSiQue questions the proxy yielded +4.60 points Complete@5 versus +6.80 with cached extraction. The original local ranking replay matched both saved rankings exactly. Its separate 1,000-question QA result remains +3.79 F1 points.
- On the original local graph, 891 distinct initial subquestions (428 natural, 463 templated) gained 10 target passages and lost one at five. Hit@5 rose from 93.04% to 94.05%. This diagnostic reuses MuSiQue.
- Median reranking took 1.86–2.46 ms per query. Timings cover selection only, excluding feature construction, graph search and inference.

## Reproduce

Complete the local setup in [LOCAL.md](../LOCAL.md) through generation of the MuSiQue rankings. Run at the repository root in the same environment. The [authors' additional samples](https://huggingface.co/datasets/osunlp/HippoRAG_2) and model responses stay under .unity/local/cross.

```powershell
$ext = "extensions/complete_evidence"
& $py "$ext/cross_fetch.py"
& $py "$ext/cross_task.py" popqa nq_rear
& $py -m pip install --target .unity/local/cross/gpu --no-deps onnxruntime-gpu==1.23.2
& $py "$ext/cross_task.py" --gpu narrativeqa_dev_10_doc 2wikimultihopqa hotpotqa lveval
& $py "$ext/cross_eval.py" popqa nq_rear musique 2wikimultihopqa hotpotqa narrativeqa_dev_10_doc lveval musique-original
& $py "$ext/cross_single.py"
```

The GPU encoder used PyTorch 2.6.0+cu124 to load CUDA libraries. Omit --gpu for CPU encoding. Start the reader from LOCAL.md with -c 16384 -np 1 for long LV-Eval inputs. Most original requests used three 4,096-token slots, with a larger slot for the remaining long inputs. Cached responses use the exact prompt hash.

```powershell
& $py "$ext/cross_eval.py" --qa 100 popqa nq_rear musique 2wikimultihopqa hotpotqa
& $py "$ext/cross_eval.py" --qa 293 narrativeqa_dev_10_doc lveval
& $py "$ext/cross_report.py"
```

[Paired results](cross-task.csv) use fractions. [Timings](cross-timings.csv) use milliseconds.
