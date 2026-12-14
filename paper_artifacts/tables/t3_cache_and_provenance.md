# RBI v1 cache and provenance

Exact replay of seeded questions. Hit latency includes query encoding and database lookup. db_lookup_ms includes the live lineage CTE. cte_ms measures that nested traversal. The independent audit traversal is timed after the lookup. Cross-version retention requires Phase 4. See E11 in the experiment register for settings.

| Experiment | Metric | Value |
| --- | --- | --- |
| E11 | replay_commit | f580c80aa724d846cf4c8949686b09f9dd9894d4 |
| E11 | test_queries | 96 |
| E11 | test_exact_replay_hits | 38 |
| E11 | test_hit_p50_ms | 1580.8056500001157 |
| E11 | test_hit_p95_ms | 5205.920180000019 |
| E11 | test_recursive_cte_p50_ms | 7.739399999991292 |
| E11 | test_recursive_cte_p95_ms | 23.050889999888113 |
| E11 | all_cached | 60 |
| E11 | all_open_gaps | 68 |
| E11 | all_wrong_response_ids | 17 |
| E11 | calibration_cached | 22 |
| E11 | calibration_cached_exact_hits | 22 |
| E11 | calibration_cached_exact_replay_accuracy | 1.0 |
| E11 | calibration_open_gaps | 10 |
| E11 | calibration_open_gap_false_hits | 2 |
| E11 | calibration_open_gap_false_hit_rate | 0.2 |
| E11 | test_cached | 38 |
| E11 | test_cached_exact_hits | 38 |
| E11 | test_cached_exact_replay_accuracy | 1.0 |
| E11 | test_open_gaps | 58 |
| E11 | test_open_gap_false_hits | 15 |
| E11 | test_open_gap_false_hit_rate | 0.25862068965517243 |
| E11 | test_hit_embed_ms_p50 | 1486.6269500000726 |
| E11 | test_hit_embed_ms_p95 | 4968.61892000005 |
| E11 | test_hit_db_lookup_ms_p50 | 111.57490000005055 |
| E11 | test_hit_db_lookup_ms_p95 | 452.2342499998671 |
| E11 | test_hit_cte_ms_p50 | 8.348550000050636 |
| E11 | test_hit_cte_ms_p95 | 37.9775100000188 |
| E11 | test_hit_total_ms_p50 | 1580.8056500001157 |
| E11 | test_hit_total_ms_p95 | 5205.920180000019 |
