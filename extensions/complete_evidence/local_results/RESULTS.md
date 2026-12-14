# Beyond Passage Relevance

Across 1,000 MuSiQue questions, connectivity-aware selection recovered all supporting passages for 68 additional questions on net. Both graph methods used the same BGE-small embeddings, shared-entity graph, top 30 candidates and Llama 3.1 8B Instruct Q5_K_M reader.

| Local method | Recall@5 | Complete@5 | QA F1 | Exact match |
|---|---:|---:|---:|---:|
| BGE-small dense | 50.60% | 17.10% | 24.74% | 18.10% |
| Local PPR | 50.98% | 18.20% | 25.76% | 18.60% |
| Local PPR + Extension C | 55.21% | 25.00% | 29.55% | 22.40% |
| NV-Embed-v2 dense, saved Unity passages | 69.38% | 37.50% | 33.93% | 25.10% |

### Effect of selection

Differences are percentage points relative to local PPR. Intervals are paired question-level bootstrap estimates with 2,000 draws.

| Hops | Questions | Complete@5 change (95% CI) | QA F1 change (95% CI) |
|---|---:|---:|---:|
| All | 1,000 | +6.80 [5.30, 8.50] | +3.79 [2.05, 5.58] |
| 2 | 518 | +9.85 [7.34, 12.55] | +4.77 [2.14, 7.42] |
| 3 | 316 | +5.38 [2.85, 8.23] | +4.04 [0.94, 7.03] |
| 4 | 166 | 0.00 (no complete sets) | +0.22 [−1.84, 2.30] |

- **Evidence.** Of 517 intermediate steps, 113 were retrieved versus 94 before selection. The gain was 3.68 points [1.83, 5.62]. Terminal hits increased from 333 to 406. Removing the shared-entity term reduced Complete@5 from 25.0% to 19.0%.
- **Answers.** Among 70 newly complete sets, F1 improved on 37, tied on 32 and declined on one. Two sets lost completeness. Passage order also changes, so the results do not isolate the direct effect of intermediate evidence on F1.
- **Limit.** Only 18 of 166 four-hop candidate pools contained every supporting passage. Neither selector recovered a complete four-hop set. The stronger NV-Embed dense reference still leads overall. This is a local graph experiment. A claim about HippoRAG 2 itself requires its top-30 export.
- **Protocol.** Weights were fixed before scoring. The 100-question pilot is part of the 1,000. All methods used a common short-answer prompt. Two BGE and one PPR answers scored zero for missing or truncated output. See [run instructions](../LOCAL.md).
