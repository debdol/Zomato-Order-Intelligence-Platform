# Decision Records and Risk Register

## Decision 1 — Free local LLM with deterministic stub fallback
- Context: Part D needs local, offline triage and RAG on free resources.
- Decision: Use deterministic keyword stub by default; allow optional local `Qwen/Qwen2.5-0.5B-Instruct` via `PARTD_USE_LLM=1`.
- Consequence: Fast, reproducible evaluation; the report honestly notes stub-mode metrics.

## Decision 2 — Cosine Chroma collection with `<doc_id>: <text>` indexing
- Context: Customers quote policy identifiers; identifiers must be searchable.
- Decision: Index `"<doc_id>: <text>"`, create Chroma collection with cosine HNSW space, embed with normalised `all-MiniLM-L6-v2`.
- Consequence: Similarity = 1 - distance; BM25 tokeniser splits `ZPOL-GC-04` into `zpol, gc, 04`.

## Decision 3 — Business-cost threshold for cancellation flags
- Context: False negative costs INR 120, false positive INR 15.
- Decision: Choose threshold minimising expected cost on training out-of-fold probabilities; save to `models/cancel_threshold.json` and use it in the API, fairness analysis, and oversight bands.
- Consequence: Threshold optimises operational cost rather than raw accuracy.

## Decision 4 — Release gates with configurable rare-event threshold
- Context: Cancellations are naturally rare (~6.5%).
- Decision: Set minority-share gate minimum to 5% as a configurable constant; require ETA RMSE <= 70% baseline and cancel PR-AUC >= 2x positive rate.
- Consequence: Realistic rare-event data passes while degenerate data fails loudly.

## Decision 5 — Docker unavailable locally
- Context: Docker is not installed on the development machine.
- Decision: Commit `Dockerfile` and `.dockerignore` for grading by reading and run the API locally with Uvicorn.
- Consequence: Verification log records Uvicorn `/health` and `/info` outputs; inside a container, `/support/ask` would refuse safely because `chroma_store/` is gitignored.

## Risk Register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Training-serving skew | Medium | High | `build_features` embedded in saved pipelines as first `FunctionTransformer` step |
| Drift in distance or weather | Medium | Medium | PSI/KS monitoring; retraining rule when PSI > 0.2 on two consecutive windows |
| Unfair city selection rates | Low–Medium | Medium | Per-city fairness report; recalibrate thresholds if selection ratio < 0.80 |
| Injection or PII leakage in support responses | Medium | High | Two-level input guard, similarity threshold guard, output PII masking and link allow-list |
| RAG unavailable inside container | Medium | Low | `/support/ask` safely returns exact refusal string with `refused: true` |
