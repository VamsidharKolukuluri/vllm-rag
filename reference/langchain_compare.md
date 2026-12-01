# LangChain pipeline vs the hand-built one

Hand-built numbers are the recorded run `v4_relabel`. Same chunks, same embedding model, same items, same scoring code. Values are MRR@10 (mean), and Δ is LangChain minus hand-built on the same items with a paired bootstrap 95% CI.

## docs_link (n=179)

| variant | LangChain retriever | LangChain | hand-built | Δ MRR@10 | Δ recall@5 |
|---|---|---:|---:|---:|---:|
| mixed | bm25(default) | 0.020 | 0.041 | -0.021 [-0.047, +0.002] | -0.006 [-0.045, +0.028] |
| mixed | bm25(stemmed) | 0.029 | 0.041 | -0.012 [-0.024, -0.002] | -0.006 [-0.028, +0.011] |
| mixed | dense | 0.032 | 0.032 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| mixed | hybrid(default) | 0.030 | 0.036 | -0.006 [-0.030, +0.015] | -0.011 [-0.045, +0.017] |
| mixed | hybrid(stemmed) | 0.026 | 0.036 | -0.010 [-0.021, -0.002] | -0.011 [-0.028, +0.000] |
| per_source | bm25(default) | 0.125 | 0.203 | -0.078 [-0.133, -0.027] | -0.073 [-0.140, -0.011] |
| per_source | bm25(stemmed) | 0.203 | 0.203 | -0.001 [-0.024, +0.022] | +0.011 [-0.022, +0.045] |
| per_source | dense | 0.248 | 0.248 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| per_source | hybrid(default) | 0.241 | 0.235 | +0.006 [-0.039, +0.052] | -0.034 [-0.089, +0.017] |
| per_source | hybrid(stemmed) | 0.238 | 0.235 | +0.003 [-0.019, +0.022] | -0.022 [-0.056, +0.006] |

## engine_args_version (n=57)

| variant | LangChain retriever | LangChain | hand-built | Δ MRR@10 | Δ recall@5 |
|---|---|---:|---:|---:|---:|
| mixed | bm25(default) | 0.000 | 0.454 | -0.454 [-0.551, -0.358] | -0.719 [-0.825, -0.597] |
| mixed | bm25(stemmed) | 0.404 | 0.454 | -0.051 [-0.106, +0.002] | -0.105 [-0.193, -0.035] |
| mixed | dense | 0.079 | 0.114 | -0.035 [-0.087, +0.007] | -0.070 [-0.140, -0.018] |
| mixed | hybrid(default) | 0.019 | 0.328 | -0.309 [-0.381, -0.242] | -0.597 [-0.719, -0.474] |
| mixed | hybrid(stemmed) | 0.223 | 0.328 | -0.105 [-0.162, -0.051] | -0.281 [-0.404, -0.158] |
| per_source | bm25(default) | 0.157 | 0.548 | -0.392 [-0.490, -0.296] | -0.351 [-0.509, -0.193] |
| per_source | bm25(stemmed) | 0.458 | 0.548 | -0.091 [-0.162, -0.024] | -0.123 [-0.228, -0.035] |
| per_source | dense | 0.344 | 0.344 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| per_source | hybrid(default) | 0.109 | 0.472 | -0.363 [-0.436, -0.292] | -0.614 [-0.737, -0.491] |
| per_source | hybrid(stemmed) | 0.440 | 0.472 | -0.032 [-0.094, +0.025] | +0.070 [-0.035, +0.175] |

## release_lookup (n=150)

| variant | LangChain retriever | LangChain | hand-built | Δ MRR@10 | Δ recall@5 |
|---|---|---:|---:|---:|---:|
| mixed | bm25(default) | 0.955 | 0.915 | +0.040 [+0.012, +0.071] | -0.007 [-0.020, +0.000] |
| mixed | bm25(stemmed) | 0.882 | 0.915 | -0.033 [-0.055, -0.012] | -0.020 [-0.047, +0.000] |
| mixed | dense | 0.245 | 0.259 | -0.014 [-0.031, -0.002] | -0.027 [-0.053, -0.007] |
| mixed | hybrid(default) | 0.687 | 0.553 | +0.134 [+0.089, +0.179] | +0.120 [+0.067, +0.180] |
| mixed | hybrid(stemmed) | 0.520 | 0.553 | -0.032 [-0.062, -0.004] | -0.073 [-0.113, -0.033] |
| per_source | bm25(default) | 0.949 | 0.992 | -0.043 [-0.074, -0.016] | -0.027 [-0.053, -0.007] |
| per_source | bm25(stemmed) | 0.983 | 0.992 | -0.009 [-0.023, -0.001] | +0.000 [+0.000, +0.000] |
| per_source | dense | 0.430 | 0.430 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| per_source | hybrid(default) | 0.746 | 0.706 | +0.040 [+0.002, +0.082] | +0.033 [-0.007, +0.080] |
| per_source | hybrid(stemmed) | 0.678 | 0.706 | -0.028 [-0.051, -0.006] | -0.013 [-0.053, +0.027] |

## labelled (n=133)

| variant | LangChain retriever | LangChain | hand-built | Δ MRR@10 | Δ recall@5 |
|---|---|---:|---:|---:|---:|
| mixed | bm25(default) | 0.086 | 0.184 | -0.099 [-0.146, -0.051] | -0.143 [-0.203, -0.083] |
| mixed | bm25(stemmed) | 0.183 | 0.184 | -0.001 [-0.007, +0.006] | -0.015 [-0.045, +0.015] |
| mixed | dense | 0.176 | 0.176 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| mixed | hybrid(default) | 0.145 | 0.197 | -0.052 [-0.090, -0.017] | -0.068 [-0.128, -0.007] |
| mixed | hybrid(stemmed) | 0.198 | 0.197 | +0.001 [-0.010, +0.014] | -0.007 [-0.023, +0.000] |
| per_source | bm25(default) | 0.278 | 0.495 | -0.216 [-0.296, -0.136] | -0.196 [-0.286, -0.105] |
| per_source | bm25(stemmed) | 0.466 | 0.495 | -0.029 [-0.063, +0.004] | -0.015 [-0.060, +0.030] |
| per_source | dense | 0.438 | 0.438 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| per_source | hybrid(default) | 0.406 | 0.474 | -0.068 [-0.137, -0.001] | -0.098 [-0.188, -0.015] |
| per_source | hybrid(stemmed) | 0.469 | 0.474 | -0.005 [-0.025, +0.015] | -0.023 [-0.053, +0.007] |

## Checks

- LangChain's `HuggingFaceEmbeddings` reproduces the stored chunk vectors: minimum cosine 1.0 over 200 chunks.
- Chroma (HNSW) top 10 against exact search with the same query vector: 99.1% overlap over 519 queries.
- Chroma was filled in 62.5 s with 81806 vectors reused from the existing index and 0 computed fresh.

## Milliseconds per query

| leg, source scope | LangChain |
|---|---:|
| bm25(default), all | 775.61 |
| bm25(default), docs | 99.72 |
| bm25(default), release_notes | 20.31 |
| bm25(default), threads | 1304.53 |
| bm25(stemmed), all | 587.68 |
| bm25(stemmed), docs | 49.53 |
| bm25(stemmed), release_notes | 13.33 |
| bm25(stemmed), threads | 881.27 |
| dense, all | 83.28 |
| dense, docs | 55.15 |
| dense, release_notes | 40.19 |
| dense, threads | 176.46 |

Hand-built, all sources: BM25 1.89 ms, dense search 3.91 ms (query embedding excluded). The LangChain dense figures include embedding the query the first time it is seen, on CPU.
