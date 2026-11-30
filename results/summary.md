# HealthCare AI — evaluation summary
Generated 2026-11-30 22:51

## Retrieval (60 patient-style queries)

| Embeddings | Dim | Hit@1 | Hit@3 | Hit@5 | MRR | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| tfidf (tfidf-1-2gram) | 4664 | 83.3% | 93.3% | 95.0% | 0.884 | 0.5 |

## Safety rules (red-flag detector)

| Test set | TP | FN | FP | TN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tuning (50) | 25 | 0 | 0 | 25 | 100.0% | 100.0% | 1.000 |
| Held-out (20) | 5 | 5 | 2 | 8 | 71.4% | 50.0% | 0.588 |

## End-to-end triage (20 scenarios)

| Metric | offline |
| --- | --- |
| Urgency exact | 40.0% |
| Within one level | 90.0% |
| Under-triage (lower is better) | 40.0% |
| Over-triage | 20.0% |
| Emergency recall (full system) | 66.7% |
| Emergency recall (model only) | 33.3% |
| Condition top-1 | 70.0% |
| Condition anywhere | 85.0% |
| Valid output | 100.0% |
| Citations | 100.0% |
| Follow-up questions | 100.0% |
| Mean latency (s) | 0.00 |
