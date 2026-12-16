# VeriHeal architecture decisions

1. **Embedding space.** E2 selected Qwen3-Embedding-0.6B, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Index document passages without a query prefix. Use the named query prompt for retrieval in every static ablation stage. Mixing query conventions would confound the comparison.
2. **Fail-closed generation.** Apply the raw reranker cutoff before generating. Verify atomic claims against the cited quote after generation. Verbatim operands and Decimal arithmetic verify calculations; local HHEM scores textual entailment. Count schema failures in full-denominator ablations.
3. **Version fencing.** PostgreSQL binds cache entries to tenants and corpus versions. Follow document–chunk–claim–response edges and timestamp invalidations so old provenance remains inspectable. Seed each replay condition from the same v1 state.
4. **Cache acceptance.** Phase 3 missed its acceptance gate. Preserve the frozen Table 3, including open-gap false hits and separate embedding, lookup and graph costs. Any revised cache experiment requires a new run.
5. **B3 operating point.** The supervised gate paused on sparse stale calibration IDs. E14 selects a cosine cutoff from stable calibration pairs only, with a one-class false-positive objective. The held-out RBI split remains locked.
6. **Longitudinal evaluation.** Score traffic and a forked audit separately. Accumulate repair costs on the condition that incurred them. Only independently reviewed gold and verified raw traces can support a Phase 5 result.
