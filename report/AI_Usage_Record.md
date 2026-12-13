# Supplementary Material S1: Record of AI Tool Use

This document records how AI tools were used in this work. It supplements the AI statement and the Methods section of the main text. All AI outputs were reviewed by the author, and the author takes full responsibility for the final content.

- **Paper / report title:** Does the Explanation Survive the Rounding? Causal-Abstraction Faithfulness of Mixture-of-Experts Models under Quantization
- **Author:** Haoran Zhao
- **Record period:** 2026-09-21 to 2026-12-12
- **Last updated:** 2026-12-12

---

## 1. AI Tools Used

| ID | Tool | Model / Version | Developer | Access Method | Period of Use | Main Purpose |
|---|---|---|---|---|---|---|
| T1 | Claude Code | Claude Opus 5.5 (`claude-opus-5-5`), effort: high | Anthropic | Claude Code CLI | 2026-09 to 2026-12 | Automating experiment runs and data collection; language editing of the report |
| T2 | GitHub Copilot | GPT-6 Luna (`gpt-6-luna`) | OpenAI (model); GitHub (service) | VS Code extension | 2026-09 to 2026-11 | Code completion and optimization |
| T3 | Gemini | Gemini 3 Pro | Google | Gemini web app | 2026-09 to 2026-10 | Suggestions on experiment code (did not edit any code or files); summary report of one reference paper |
| T4 | Claude | Claude Opus 5.5, effort: high | Anthropic | Claude web app | 2026-10 to 2026-11 | Organizing office hour questions; summary reports of reference papers |

Key settings:

- T1: reasoning effort set to "high"; no permission to edit any files during the automated experiment runs
- T2: default Copilot settings; suggestions accepted or rejected by the author line by line
- T3: default settings; reasoning level could not be adjusted. All suggestions were applied manually by the author, if at all
- T4: reasoning effort set to "high"

---

## 2. AI Use in the Research Pipeline (per experiment run)

All automated experiment runs were launched, monitored, and logged by T1 (Claude Code). Each run wrote a log file, and the log file name is used below as the record ID. Timestamps for each run are kept in the log files. These logs are not included in the public repository (see Section 6).

The results of all experiment and analysis runs listed below were checked by the author (see Section 2.5).

Codes in the Notes column (e.g., R04, F1) refer to entries in the author's internal run notes, which are not included in this repository.

### 2.1 Experiment runs

AI role: T1 launched each run, monitored its progress, and collected the outputs and logs.

| Log File | Experiment | Subject Model | Notes |
|---|---|---|---|
| `e0_phitiny.log` | E0: infrastructure checks (routing pinning, reversible quantization, etc.) | Phi-tiny-MoE | |
| `e1_atlas_olmoe.log` | E1: routing-flip atlas | OLMoE | |
| `e1_atlas_phitiny.log` | E1: routing-flip atlas | Phi-tiny-MoE | R21 |
| `aux_phitiny_ioi.log` | Auxiliary: forward-pass screening on the IOI task | Phi-tiny-MoE | R21 |
| `e2_behavior_olmoe.log` | E2: IOI behavior and accuracy screening after quantization, including held-out templates | OLMoE | |
| `e3_sites_olmoe.log` | E3: DAS site selection using BF16 only (layer × position × rank sweep) | OLMoE | |
| `e4_main_olmoe.log` | E4 + E5a, preliminary version (3 seeds × K = 3, rank 8) | OLMoE | R11 |
| `e4_final_olmoe.log` | E4 + E5a, final version (5 seeds × K = 10, rank 8) | OLMoE | F1, R13 |
| `e4_final_r4_olmoe_part1_seeds01.log` | Final rank 4 robustness check, part 1 (seeds 0 and 1; paused at seed 2) | OLMoE | Continued in part 2 |
| `e4_final_r4_olmoe_part2.log` | Final rank 4 robustness check, part 2 (seeds 2 to 4) | OLMoE | |
| `e4_final_r16_olmoe.log` | Final rank 16 robustness check | OLMoE | |
| `e5bcd_final_olmoe.log` | E5b to E5d: strong routing interventions (forcing a different top-1 expert, pinning together with gate weights, selective pinning) | OLMoE | F3, R18 |
| `e6_final_olmoe.log` | E6: locating the weight effect (quantizing only attention or only experts, layers before or after the site, Gaussian noise), plus group size 64 and 32 | OLMoE | F2, F6, R17 |
| `e8_w4_final_olmoe.log` | E8: controls on W4 (no intervention, random subspace, shuffled labels) | OLMoE | |
| `e8_random_olmoe.log` | E8 control: DAS on a randomly initialized model | OLMoE (random init) | |
| `diag_l9.log` | Diagnosis of the unexpected L9 result in E5c | OLMoE | R22 |

### 2.2 Failed or discarded runs

These runs are kept for completeness. Their results were not used in the paper.

| Log File | Experiment | Subject Model | What Happened | Notes |
|---|---|---|---|---|
| `e1_atlas_olmoe_oom_2026-11-10.log` | E1 atlas, first run | OLMoE | Killed for running out of memory after the BF16 part finished; rerun as `e1_atlas_olmoe.log` | R04 |
| `e4_final_olmoe_aborted_nosave.log` | E4 final version, first launch | OLMoE | Stopped manually because the subspace Π was not being saved; discarded and rerun as `e4_final_olmoe.log` | |

### 2.3 Analysis runs

AI role: T1 ran the analysis scripts on the experiment outputs and saved the summaries.

| Log File | Content | Based On |
|---|---|---|
| `analyze_e4_final.log` | Statistical summary and decision for E4 + E5a final version, rank 8 | `e4_final_olmoe.log` |
| `analyze_e4_final_r4_interim.log` | Interim statistical summary for rank 4 (seeds 0 and 1 only) | `e4_final_r4_olmoe_part1_seeds01.log` |
| `analyze_e4_final_r4.log` | Statistical summary for rank 4 final version | rank 4 part 1 and part 2 |
| `analyze_e4_final_r16.log` | Statistical summary for rank 16 final version | `e4_final_r16_olmoe.log` |
| `analyze_e4_robust_final.log` | Robustness analysis for E4 + E5a (per-seed estimates, etc.), rank 8 | `e4_final_olmoe.log` |
| `analyze_e4_robust_final_r4.log` | Robustness analysis, rank 4 | rank 4 part 1 and part 2 |
| `analyze_e4_robust_final_r16.log` | Robustness analysis, rank 16 | `e4_final_r16_olmoe.log` |
| `analyze_final_extra.log` | Final round summary: E5b to E5d, E6, E7 Φ regression, E8 | `e5bcd_final_olmoe.log`, `e6_final_olmoe.log`, `e8_*.log` |

### 2.4 Job queue records

AI role: T1 scheduled the GPU and analysis jobs and ran them in order.

| Log File | Content |
|---|---|
| `queue_after.log` | Follow-up queue: Phi-tiny-MoE E0, IOI screening, E1 |
| `queue_final.log` | Final round GPU queue: after F1, ran E6, E5b to E5d, and E8 in order |
| `queue_robust.log` | Rank 4 and rank 16 robustness queue, including the pause and resume |
| `analyze_final.log` | Timestamp record of the analysis queue: waited for F1 to finish, then ran three analysis scripts in order |

### 2.5 Human oversight of the pipeline

The results of all experiment and analysis runs in Sections 2.1 and 2.3 were checked by the author before they were used. For every experiment, from the preliminary runs to the final runs, the results were saved in `experiments/results/` as JSON files, together with Markdown summaries and the saved subspaces (`.pt` files), and the author checked them by hand. All decisions to stop, pause, or rerun experiments were made by the author.

Result files checked:

| Result Files | Experiment |
|---|---|
| `e0_*.json` | E0: infrastructure checks |
| `e1_atlas_*.json`, `e1_summary_*.md` | E1: routing-flip atlas |
| `aux_*_ioi.json`, `aux_*_ioi.md` | Auxiliary: IOI forward-pass screening |
| `e2_behavior_*.json` | E2: IOI behavior and accuracy screening |
| `e3_sites_*.json` | E3: DAS site selection |
| `e4_seed*.json`, `e4_summary.*`, `e4_robustness.*` | E4 + E5a, preliminary version |
| `e4_final_seed*.json`, `e4_final_subspaces_seed*.pt`, `e4_final_summary.*`, `e4_final_robustness.*` | E4 + E5a, final version, rank 8 |
| `e4_final_r4_*` | Final version, rank 4 robustness check |
| `e4_final_r16_*` | Final version, rank 16 robustness check |
| `e5bcd_final_seed*.json` | E5b to E5d: strong routing interventions |
| `e6_final_seed*.json` | E6: locating the weight effect |
| `e8_*.json` | E8: controls |
| `diag_l9_seed*.json`, `diag_l9_summary.md` | Diagnosis of the L9 result in E5c |
| `final_summary_extra.*` | Final round summary: E5b to E5d, E6, E7, E8 |

The following result files are from preliminary trials only. They are not reported in the final report, and they have no entries in Section 2.1: `e0_granite.json`, `e0_olmoe.json`, `e1_atlas_granite.json`, `e1_summary_granite.md`, and `aux_granite_ioi.*`.

Notes on errors and fixes:

- `e1_atlas_olmoe_oom_2026-11-10.log`: Memory use became too high, and systemd killed Claude Code together with the automated processes running under it. Before the rerun, a limit on memory use was set.
- `e4_final_olmoe_aborted_nosave.log`: The run was stopped because the subspace Π was not being saved. Before the rerun, saving of Π was added.

---

## 3. AI Assistance in Writing Experiment Code

All code produced or changed through AI completion or optimization was reviewed by the author before it was used in any experiment. Suggestions from T3 were only adopted after review, and the author made those changes by hand.

| Code Module / File | Tool | Type of Assistance |
|---|---|---|
| `experiments/e*_*.py` | T2 | Code completion and optimization |
| `experiments/analyze_*.py` | T2 | Code completion and optimization |
| `experiments/aux_*.py`, `experiments/diag_*.py` | T2 | Code completion and optimization |
| `experiments/qmoe.py` | T2, T3 | Code completion and optimization (T2); suggestions only from T3, which wrote no code into files |
| `experiments/stats.py` | T2, T3 | Code completion and optimization (T2); suggestions only from T3, which wrote no code into files |

---

## 4. AI Use in Writing Across Files

The written documents of this project were developed over several stages, and each document went through several revisions. The table records AI use for the final PDF of each document. Only the final report is included in the public repository; the other documents were sent to the professor separately. All AI-edited text was reviewed and revised by the author.

| Stage | File | Where Shared | Tool | Type of Use | Extent |
|---|---|---|---|---|---|
| Problem statement | `ProblemStatement_Final.pdf` | Sent to the professor | T1 | Language and readability editing | Sentence-level wording changes; no new content |
| Experiment plan | `ExperimentPlan.pdf` | Sent to the professor | T1 | Language and readability editing | Sentence-level wording changes; no new content |
| Preliminary report | `PreliminaryReport.pdf` | Sent to the professor | T1 | Language and readability editing | Sentence-level wording changes; no new content |
| Final results | `FinalResults.pdf` | Sent to the professor | T1 | Language and readability editing | Sentence-level wording changes; no new content |
| Wrap-up | `WrapUp.pdf` | Sent to the professor | T1 | Language and readability editing | Sentence-level wording changes; no new content |
| Final report | `report/Report.pdf` | Public repository | T1 | Language and readability editing | Sentence-level wording changes; no new content |

Not used for: generating figures, generating data, writing conclusions, or creating references.

---

## 5. Other Uses

This section records AI uses that are not covered by Sections 2 to 4.

| Use | Tool | Description |
|---|---|---|
| Office hour questions | T4 | Organized the questions raised by the professor during office hours |
| Reference summaries | T3, T4 | Generated summary reports of the papers listed below, one report for each paper; the tool used for each paper is given after the reference |

Papers summarized:

1. P. Gu. Detecting a route flip is easier than knowing whether to fix it: Causal route-mediated damage in quantized mixture-of-experts. arXiv preprint arXiv:2608.11212, 2026. *(T4)*
2. A. Geiger, Z. Wu, C. Potts, T. Icard, and N. Goodman. Finding alignments between interpretable causal variables and distributed neural representations. In Proceedings of the Third Conference on Causal Learning and Reasoning (CLeaR), volume 236 of Proceedings of Machine Learning Research, 2024. *(T4)*
3. A. Geiger, D. Ibeling, A. Zur, M. Chaudhary, S. Chauhan, J. Huang, A. Arora, Z. Wu, N. Goodman, C. Potts, and T. Icard. Causal abstraction: A theoretical foundation for mechanistic interpretability. Journal of Machine Learning Research, 26(83):1–64, 2025. *(T3)*

No text from the summaries was copied directly into the report. All statements about these papers in the report were checked against the original papers by the author.

---

## 6. Logs and Availability

- **Code repository:** https://github.com/Bill092738/moe-quant-faithfulness. The repository contains the code, the report, and the scripts to reproduce the experiments.
- **Experiment logs:** The logs listed in Section 2 are not included in the public repository. They are available from the author on request.
- **Data privacy:** No personal or confidential data was sent to third-party AI services.
