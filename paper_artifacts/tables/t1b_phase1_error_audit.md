# Manual audit of HHEM rejections

| Experiment | Primary finding | Flagged claims | FinanceBench query ID and claim number |
| --- | --- | --- | --- |
| E3 | Extrinsic scope error | 2 | financebench_id_02987#1, financebench_id_00460#1 |
| E3 | Numerical derivation or unit conversion | 9 | financebench_id_00684#1, financebench_id_05718#1, financebench_id_04254#1, financebench_id_03473#1, financebench_id_10136#1, financebench_id_00669#1, financebench_id_00711#1, financebench_id_03718#2, financebench_id_04302#1 |
| E3 | Compound summary or interpretive scope | 3 | financebench_id_01936#1, financebench_id_00956#1, financebench_id_02049#1 |
| E3 | Direct table reading | 2 | financebench_id_01346#1, financebench_id_03718#1 |
| E3 | Demonstrable scorer truncation | 0 | None |

FinanceBench `cc39aeb4afdf33909ee1412188bf89035950c2eb`, seed 42, code `b18099ba4b29d4eed4a80531e9c36bcc6924724d`. [Experiment register](../../brain.md#phase-1-verified-runs). Locked test split. Each rejected claim appears once. Claim numbering starts at 1 within each question. The classification describes the evidence and does not establish why the verifier rejected a claim. HHEM cutoff 0.5. [Scored trace](../../data/processed/traces/phase1_naive_test.jsonl) and [manual notes](../../results/phase1/README.md).
