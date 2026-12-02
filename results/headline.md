| Suite | Point | Compressed by both | trim-1 kept | trim-2 kept | Δ kept | trim-1 cut | trim-2 cut | Δ cut | Unchanged, trim-1 / trim-2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HotpotQA, 8k-32k tokens | `balanced` | 293 of 300 | 93.9% | 96.2% | +2.4 [+0.0, +5.1] | 87.0% | 89.9% | +2.9 [+2.2, +3.7] | 0 / 7 |
| MuSiQue, 8k-32k tokens | `balanced` | 295 of 300 | 59.7% | 29.1% | -30.5 [-35.9, -24.8] | 77.1% | 92.7% | +15.6 [+13.9, +17.2] | 1 / 5 |
| MuSiQue, nearest named points (not matched) | `aggressive` | 295 of 300 | 29.5% | 23.1% | -6.4 [-11.9, -1.4] | 91.5% | 94.1% | +2.6 [+2.1, +3.2] | 0 / 5 |
| Haystack, later hops share no query word | `balanced` | 182 of 300 | 54.4% | 56.0% | +1.7 [-18.5, +20.1] | 65.5% | 57.7% | -7.8 [-25.7, +13.8] | 117 / 1 |
| Haystack control, every hop names the query entity | `balanced` | 190 of 300 | 100.0% | 92.1% | -7.9 [-15.2, -2.5] | 70.4% | 63.8% | -6.6 [-20.5, +12.2] | 109 / 1 |
