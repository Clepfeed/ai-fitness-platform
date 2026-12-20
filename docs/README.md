# Documentation Index

Welcome to the documentation for the AI Fitness Platform monorepo. The root [`README.md`](../README.md) is the primary portfolio overview; the files here provide deeper operational details. For the full development history, coursework conclusions, experiment details, and testing overview, see the [**Project Wiki**](https://github.com/Clepfeed/ai-fitness-platform/wiki).

## Guides

| Document | Purpose |
| --- | --- |
| [`QUICK_START.md`](QUICK_START.md) | Step-by-step local setup, verification, and troubleshooting |
| [`TESTING_AND_CI.md`](TESTING_AND_CI.md) | Test suites, coverage, database preparation, and GitHub Actions |
| [`BACKUP_AND_RESTORE.md`](BACKUP_AND_RESTORE.md) | Local database backup/restore and handling of omitted large artifacts |
| [`THESIS_WRITING_MAP.md`](THESIS_WRITING_MAP.md) | Mapping between research reports/figures and thesis chapters |

## Research Sources

- [`research/README.md`](../research/README.md) — research workspace structure and commands.
- [`research/EXPERIMENT_LOG.md`](../research/EXPERIMENT_LOG.md) — experiment chronology and environment notes.
- [`research/reports/stage_04_final_comparison.md`](../research/reports/stage_04_final_comparison.md) — full model benchmark, ablation, confidence intervals, and latency.
- [`research/reports/stage_05_integration_report.md`](../research/reports/stage_05_integration_report.md) — 600-profile / 1,800-plan integration simulation.
- [`research/ARTIFACTS_LOCAL_ONLY.md`](../research/ARTIFACTS_LOCAL_ONLY.md) — artifacts intentionally omitted from the public repository.

## Architecture & Data Images

The diagrams embedded in the root README are stored in [`docs/images/`](images/):

- [`fig_integration_architecture.png`](images/fig_integration_architecture.png)
- [`fig_er_data_model.png`](images/fig_er_data_model.png)
- [`model_comparison_f1_composite_main.png`](images/model_comparison_f1_composite_main.png)
- [`ablation_raw_vs_enriched.png`](images/ablation_raw_vs_enriched.png)
- UI screenshots captured from the running app with demo accounts:
  [`ui_generator.png`](images/ui_generator.png), [`ui_generator_full.png`](images/ui_generator_full.png), [`ui_generator_plan.png`](images/ui_generator_plan.png),
  [`ui_profile.png`](images/ui_profile.png), [`ui_login.png`](images/ui_login.png), [`ui_register.png`](images/ui_register.png),
  [`ui_admin.png`](images/ui_admin.png), [`ui_admin_editor.png`](images/ui_admin_editor.png),
  [`ui_admin_difficulty.png`](images/ui_admin_difficulty.png), [`ui_admin_settings.png`](images/ui_admin_settings.png)

## Repository Checks

Run from the repository root:

```bash
python -m pytest research/tests -q
python scripts/check_repo.py
```

`check_repo.py` validates the split invariants, JSON metadata, documentation links, and tracked file sizes.
