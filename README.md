# Does the Explanation Survive the Rounding?

Code and results for **"Does the Explanation Survive the Rounding? Causal-Abstraction Faithfulness of
Mixture-of-Experts Models under Quantization"** ([report/Report.pdf](report/Report.pdf)).

Interpretability results are obtained on full-precision models, but the models that are deployed are quantized. We fit
a causal-abstraction explanation with Distributed Alignment Search (DAS) on a BF16 Mixture-of-Experts model, and ask
whether it still describes the same model after weight quantization. If it does not, is the loss caused by changed
expert routing or by the perturbed computation?

Main model: OLMoE-1B-7B. Task: Indirect Object Identification (IOI). Faithfulness is measured by
interchange-intervention accuracy (IIA).

## Findings

- **The explanation breaks at 4 bits, the behavior does not.** IIA drops by 9.0–12.0 points at all four sites, while
  task accuracy falls by 0.08 points. Down to 5 bits the explanation holds.
- **The choice of experts is not the cause.** Forcing the full-precision routes into the 4-bit model recovers at most
  a tenth of the loss. Restoring the gate values as well recovers a quarter to a half.
- **The damage sits in the expert weights** of the layers up to the explained site. Rounding error costs about twice as
  much IIA as Gaussian noise of the same size, and smaller quantization groups remove most of the loss.
- **Output metrics give no warning.** The output KL divergence grows smoothly across bit-widths, with no sign of the
  cliff between 5 and 4 bits.

At 4 bits the verdicts are the same at subspace ranks 4, 8 and 16. The scope is one task, one main model and simulated
round-to-nearest quantization; see the limitations section of the report.

## Repository layout

| Path | Contents |
|---|---|
| `experiments/` | All code: shared library, experiment scripts (GPU), statistics and analysis scripts (CPU) |
| `experiments/results/` | Per-pair results (`.json`), fitted subspaces (`.pt`), generated summaries (`.md`, `.json`) |
| `figures/` | Figures written by the analysis scripts |
| `scripts/` | `run_experiments.sh` (GPU) and `analyze.sh` (CPU) |
| `report/Report.pdf` | The report |

## Setup

```bash
conda env create -f environment.yml
conda activate moe-quant-faithfulness
```

`transformers` is pinned to 5.19.0, the version of the published runs: the code patches the MoE routers, and version
5.21 changed the interface of the Granite router (5.18 to 5.20 also work). The other packages are not pinned;
`environment.yml` lists the versions of the published runs.

The OLMoE experiments need one GPU with 16 GB of memory (the BF16 weights take 12.9 GiB) and about 24 GB of free CPU
RAM, because a copy of the full-precision weights is kept there to switch between bit-widths. Models and WikiText-2 are
downloaded from the Hugging Face Hub on first use. The analysis needs no GPU.

## Reproducing the results

**Summaries and figures from the saved results** (CPU only):

```bash
bash scripts/analyze.sh
```

**The experiments themselves** (GPU), with the arguments of the published runs:

```bash
bash scripts/run_experiments.sh --help          # stages, run times, options
bash scripts/run_experiments.sh checks          # quick check that the setup works
bash scripts/run_experiments.sh main locate     # selected stages
SEEDS="3 4" bash scripts/run_experiments.sh main    # resume from seed 3
bash scripts/run_experiments.sh all             # everything, about 38 GPU hours
```

New results replace the published files of the same name in `experiments/results/`.

| Experiment | Script | Report |
|---|---|---|
| E0 infrastructure checks (exact pinning, reversibility, replay) | `e0_checks.py` | Method |
| E1 route-flip atlas | `e1_atlas.py`, `analyze_e1.py` | Fig. 1 |
| E2 behavior and task screening | `e2_behavior.py` | Method |
| E3 site selection | `e3_sites.py` | Method |
| E4 transfer, re-fit, cross-evaluation; E5a 2×2 of weights and routes | `e4_main.py`, `analyze_e4.py`, `analyze_e4_robust.py` | Fig. 2, Tables 1–7 |
| E5b–d gate pinning, forced and selective flips | `e5_rerouting.py`, `analyze_final.py`, `analyze_figs.py` | Fig. 3, Tables 9–11 |
| E6 which weights carry the loss | `e6_locate.py`, `analyze_final.py`, `analyze_figs.py` | Fig. 4, Table 8 |
| E7 regression on flip mass | `analyze_final.py` | Results (H3) |
| E8 controls | `e8_controls.py`, `analyze_final.py` | Table 12 |
| Other routers: Granite-3.1-1B-A400M, Phi-tiny-MoE (forward passes only) | `e1_atlas.py`, `aux_granite_ioi.py` | Table 13 |
| Diagnostic for layer 9 under forced flips | `diag_l9.py`, `analyze_diag_l9.py` | – |

`qmoe.py` holds the shared parts: router adapters for the three architectures, recording and pinning of routes,
reversible simulated quantization, the IOI generator and DAS. `stats.py` holds the bootstrap, the tests and the decision
rules.

## Reading the result files

- File prefixes: `e4_final_` is the main run (rank 8, 5 seeds, best of 10 restarts), `e4_final_r4_` and
  `e4_final_r16_` are the rank checks, and `e4_seed*` is the preliminary round (3 seeds, best of 3 restarts).
- `W8` … `W3` are bit-widths; `W4+R` also quantizes the router. In the 2×2 cells the first letter is the weights and
  the second the routes (`B` = BF16, `Q` = quantized), so `QB` is the quantized model on BF16 routes.
- Comments and docstrings that mention "the plan" refer to the experiment plan written before the runs. Its hypotheses
  and decision rules are described in the report.
- The `meta` field records arguments, GPU and start time. `host` (RTX 4070 Ti SUPER, 16 GB) and `worker` (RTX 4060,
  8 GB) are nicknames of the two machines. `commit` refers to the private development repository, so these hashes do
  not resolve here.

## License

The code and result files are released under the [MIT License](LICENSE). The license does not cover
`report/Report.pdf`, which is © 2026 Haoran Zhao, all rights reserved.
