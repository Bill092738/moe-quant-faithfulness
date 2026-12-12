# Auxiliary model (Granite-3.1-1B-A400M), forward-only: IOI screening and IOI-position route flips

Not part of the main analysis; the hypothesis tests use OLMoE-1B-7B only.

Commit `9e1c84b`, host `worker`, GPU NVIDIA GeForce RTX 4060, started 2026-11-10 18:37:28, 1.5 min. Model `granite`: 24 layers, top-8 of 32. 3,200 prompts (base and source of IOI-gen pairs; 2,400 in-distribution, 800 held out), names 31 in / 8 held out. E0 passed: True.

## Behavior at the final position and route flips at S2..final

| condition | acc | acc in / held-out | logit diff | KL (final) | top-1 agree | mean F S2..final | max F (layer) | mean F final | mean W S2..final | silent-flip share |
|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0.998 | 0.997 / 0.999 | 4.22 | 0 | 1 | 0 | - | 0 | 0 | - |
| W8 | 0.997 | 0.997 / 0.999 | 4.15 | 0.0056 | 0.971 | 0.066 | 0.109 (21) | 0.081 | 0.0046 | 0.809 |
| W6 | 0.998 | 0.998 / 0.999 | 4.30 | 0.0180 | 0.941 | 0.141 | 0.215 (9) | 0.174 | 0.0099 | 0.983 |
| W5 | 0.999 | 0.999 / 1.000 | 4.83 | 0.0487 | 0.916 | 0.256 | 0.388 (9) | 0.291 | 0.0186 | 1.000 |
| W4 | 0.994 | 0.992 / 0.999 | 3.99 | 0.1366 | 0.844 | 0.424 | 0.607 (9) | 0.496 | 0.0335 | 1.000 |
| W3 | 0.882 | 0.890 / 0.860 | 2.84 | 0.6791 | 0.600 | 0.707 | 0.886 (9) | 0.781 | 0.0771 | 1.000 |
| W4+R | 0.993 | 0.992 / 0.998 | 4.02 | 0.1444 | 0.836 | 0.484 | 0.667 (9) | 0.550 | 0.0392 | 1.000 |
| R-only | 0.998 | 0.998 / 0.999 | 4.25 | 0.0157 | 0.952 | 0.291 | 0.435 (21) | 0.313 | 0.0209 | 1.000 |

Silent-flip share: among prompts answered correctly by both BF16 and the condition, the share with a flipped top-k set at the final position in at least one layer.

## E2 screening criteria (reported only, no decision depends on them)

- BF16 accuracy >= 90%: **yes** (99.8%)
- W4 flip rate >= 10% on IOI positions: **yes** (max over layers 60.7%, mean 42.4%; Granite-3.1-1B-A400M has no selected sites, so the max over layers stands in for the candidate layers)

## Per layer at W4 (S2..final)

| layer | F S2..final | F final | W S2..final | R-only F S2..final |
|---|---|---|---|---|
| 0 | 0.274 | 0.655 | 0.0127 | 0.309 |
| 1 | 0.240 | 0.076 | 0.0052 | 0.155 |
| 2 | 0.469 | 0.775 | 0.0199 | 0.285 |
| 3 | 0.398 | 0.416 | 0.0174 | 0.267 |
| 4 | 0.445 | 0.527 | 0.0271 | 0.275 |
| 5 | 0.512 | 0.540 | 0.0300 | 0.261 |
| 6 | 0.392 | 0.449 | 0.0265 | 0.296 |
| 7 | 0.501 | 0.533 | 0.0424 | 0.331 |
| 8 | 0.559 | 0.652 | 0.0520 | 0.379 |
| 9 | 0.607 | 0.636 | 0.0567 | 0.425 |
| 10 | 0.500 | 0.385 | 0.0423 | 0.318 |
| 11 | 0.503 | 0.569 | 0.0445 | 0.337 |
| 12 | 0.308 | 0.422 | 0.0238 | 0.250 |
| 13 | 0.389 | 0.520 | 0.0364 | 0.273 |
| 14 | 0.406 | 0.336 | 0.0365 | 0.287 |
| 15 | 0.325 | 0.261 | 0.0254 | 0.208 |
| 16 | 0.360 | 0.353 | 0.0306 | 0.183 |
| 17 | 0.433 | 0.589 | 0.0383 | 0.337 |
| 18 | 0.428 | 0.676 | 0.0381 | 0.311 |
| 19 | 0.362 | 0.453 | 0.0257 | 0.229 |
| 20 | 0.476 | 0.579 | 0.0437 | 0.339 |
| 21 | 0.548 | 0.752 | 0.0555 | 0.435 |
| 22 | 0.457 | 0.347 | 0.0483 | 0.303 |
| 23 | 0.293 | 0.403 | 0.0248 | 0.190 |
