# Auxiliary model (Phi-tiny-MoE (3.8B, top-2 of 16, sparsemixer)), forward-only: IOI screening and IOI-position route flips

Not part of the main analysis; the hypothesis tests use OLMoE-1B-7B only.

Commit `1f459b4` (dirty), host `host`, GPU NVIDIA GeForce RTX 4070 Ti SUPER, started 2026-12-03 14:50:17, 1.5 min. Model `phitiny`: 32 layers, top-2 of 16. 3,200 prompts (base and source of IOI-gen pairs; 2,400 in-distribution, 800 held out), names 70 in / 18 held out. E0 passed: True.

## Behavior at the final position and route flips at S2..final

| condition | acc | acc in / held-out | logit diff | KL (final) | top-1 agree | mean F S2..final | max F (layer) | mean F final | mean W S2..final | silent-flip share |
|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0.994 | 0.995 / 0.993 | 7.47 | 0 | 1 | 0 | - | 0 | 0 | - |
| W8 | 0.995 | 0.995 / 0.996 | 7.48 | 0.0198 | 0.958 | 0.042 | 0.087 (17) | 0.055 | 0.0172 | 0.807 |
| W6 | 0.994 | 0.995 / 0.994 | 7.34 | 0.0296 | 0.945 | 0.059 | 0.117 (17) | 0.075 | 0.0243 | 0.898 |
| W5 | 0.994 | 0.995 / 0.991 | 7.34 | 0.0542 | 0.926 | 0.086 | 0.175 (15) | 0.105 | 0.0356 | 0.961 |
| W4 | 0.995 | 0.995 / 0.995 | 7.82 | 0.1251 | 0.880 | 0.141 | 0.279 (15) | 0.173 | 0.0592 | 0.996 |
| W3 | 0.971 | 0.974 / 0.962 | 5.39 | 0.6274 | 0.658 | 0.340 | 0.641 (19) | 0.370 | 0.1543 | 1.000 |
| W4+R | 0.994 | 0.993 / 0.995 | 7.98 | 0.1664 | 0.863 | 0.270 | 0.645 (15) | 0.314 | 0.1170 | 1.000 |
| R-only | 0.994 | 0.994 / 0.994 | 7.56 | 0.0818 | 0.902 | 0.240 | 0.602 (15) | 0.282 | 0.1036 | 1.000 |

Silent-flip share: among prompts answered correctly by both BF16 and the condition, the share with a flipped top-k set at the final position in at least one layer.

## E2 screening criteria (reported only, no decision depends on them)

- BF16 accuracy >= 90%: **yes** (99.4%)
- W4 flip rate >= 10% on IOI positions: **yes** (max over layers 27.9%, mean 14.1%; Phi-tiny-MoE (3.8B, top-2 of 16, sparsemixer) has no selected sites, so the max over layers stands in for the candidate layers)

## Per layer at W4 (S2..final)

| layer | F S2..final | F final | W S2..final | R-only F S2..final |
|---|---|---|---|---|
| 0 | 0.043 | 0.088 | 0.0179 | 0.078 |
| 1 | 0.038 | 0.001 | 0.0177 | 0.119 |
| 2 | 0.088 | 0.000 | 0.0400 | 0.203 |
| 3 | 0.060 | 0.000 | 0.0246 | 0.105 |
| 4 | 0.036 | 0.000 | 0.0158 | 0.073 |
| 5 | 0.070 | 0.074 | 0.0307 | 0.111 |
| 6 | 0.108 | 0.083 | 0.0448 | 0.214 |
| 7 | 0.042 | 0.004 | 0.0177 | 0.069 |
| 8 | 0.131 | 0.198 | 0.0597 | 0.156 |
| 9 | 0.119 | 0.237 | 0.0397 | 0.189 |
| 10 | 0.116 | 0.171 | 0.0437 | 0.207 |
| 11 | 0.168 | 0.184 | 0.0690 | 0.342 |
| 12 | 0.151 | 0.083 | 0.0588 | 0.215 |
| 13 | 0.173 | 0.174 | 0.0695 | 0.262 |
| 14 | 0.161 | 0.110 | 0.0665 | 0.250 |
| 15 | 0.279 | 0.288 | 0.1298 | 0.602 |
| 16 | 0.156 | 0.142 | 0.0671 | 0.281 |
| 17 | 0.252 | 0.401 | 0.1162 | 0.518 |
| 18 | 0.207 | 0.323 | 0.0892 | 0.448 |
| 19 | 0.201 | 0.321 | 0.0909 | 0.363 |
| 20 | 0.229 | 0.431 | 0.1048 | 0.360 |
| 21 | 0.204 | 0.315 | 0.0843 | 0.362 |
| 22 | 0.130 | 0.101 | 0.0558 | 0.240 |
| 23 | 0.148 | 0.263 | 0.0662 | 0.209 |
| 24 | 0.148 | 0.272 | 0.0547 | 0.256 |
| 25 | 0.105 | 0.039 | 0.0421 | 0.163 |
| 26 | 0.201 | 0.255 | 0.0931 | 0.319 |
| 27 | 0.191 | 0.285 | 0.0937 | 0.221 |
| 28 | 0.136 | 0.128 | 0.0526 | 0.210 |
| 29 | 0.217 | 0.256 | 0.0716 | 0.318 |
| 30 | 0.072 | 0.151 | 0.0185 | 0.080 |
| 31 | 0.137 | 0.153 | 0.0488 | 0.145 |
