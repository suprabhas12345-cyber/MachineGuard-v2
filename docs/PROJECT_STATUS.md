# MachineGuard — Project Status and Agent Handoff

Last updated: 15 December 2026

## Overview

MachineGuard is an educational Streamlit application with two separate predictive-maintenance experiments:

- The AI4I 2020 module classifies failure-associated conditions in a recorded machine row. It does not predict a future failure time.
- The NASA C-MAPSS FD001 module estimates bounded remaining useful life (RUL) and provides an empirical prediction interval using simulated turbofan data.

Neither module establishes performance or safety for real industrial equipment.

## Architecture and technology

- Python with Streamlit for the local web application.
- scikit-learn pipelines, serialized with Joblib, for classification and RUL regression.
- Pandas and NumPy for data preparation and metrics.
- Python standard-library SQLite for local fleet snapshot persistence.
- Streamlit's built-in charts and tables for visualization.
- `unittest` tests, including Streamlit `AppTest`.

The README requires Python 3.11 or newer. `requirements.txt` pins pandas 3.1.2, scikit-learn 1.10.0, joblib 1.6.0, and Streamlit 1.68.0. NumPy is used by the project and is installed as a scikit-learn dependency.

## Implemented functionality

### Failure prediction

- Individual AI4I machine assessment.
- Batch CSV classification with input validation.
- Saved classifier, configuration, and evaluation report.
- The AI4I task is same-record classification on synthetic data, not a future-horizon failure forecast.

### NASA C-MAPSS FD001 RUL

- `train_rul.py` builds and evaluates a regression pipeline from local FD001 data.
- Training engines are separated into disjoint fit, model-selection validation, and calibration groups (60/20/20 for the current 100-engine training set).
- Model selection uses validation MAE. Calibration uses a separate engine group and does not fit or select the estimator.
- RUL predictions and interval endpoints are bounded to 0–125 cycles.
- The split-conformal-style interval uses absolute residuals from 20 calibration engines, with a nominal 90% target.
- The official FD001 test set is reserved for final evaluation.

The interval is an aggregate uncertainty aid, not an individual-engine guarantee. The calibration sample is small, and its truncated observations may differ from final-observation test conditions. The simulator data and possible distribution mismatch limit coverage interpretation and real-world applicability.

### Fleet Health and history

- Built-in FD001 demonstration telemetry and validated telemetry CSV upload.
- Latest-row fleet predictions, configurable priority heuristics, ranking, worklists, charts, and CSV export.
- Per-engine sensor trends and historical predicted-RUL traces. Each trace point is an independent row prediction, not a temporal sequence prediction.
- Persistent SQLite fleet snapshots with summary and per-engine results, inspection, deletion, and comparison. Raw telemetry and sensor readings are not saved.

Priority labels are configurable heuristics, not validated maintenance or safety thresholds. Snapshot prediction changes do not prove mechanical degradation or improvement.

## Latest verified milestone

- Phase 5 Task 3: calibrated RUL prediction intervals.
- Latest reported commit: `e56a52b` — “Add calibrated RUL prediction intervals”.
- The owner-provided Git status showed branch `main` aligned with `origin/main`; untracked `.github/` and `CLAUDE.md` were present. This is a point-in-time report; check Git status before any work.
- The owner reported 26 tests passing after this milestone. These tests have **not** been independently rerun during the session in which this document was created.

## Change log (15 December 2026)

- Classifier pages now reject physically impossible inputs (zero or negative temperatures or speed, negative torque or tool wear) and warn when inputs fall outside the approximate AI4I training range. Previously a speed of -500 rpm was scored as "no failure" and a torque of 1e12 as "failure" with no warning.
- Added `tests/test_input_guardrails.py`. All tests pass in the session where this was made (Python 3.12, pinned requirements installed).
- README corrected: `ai4i2020.csv` is not bundled, and macOS/Linux install steps and a run-vs-retrain data note were added.
- UI polish: input boxes show typical ranges as hover help with sensible steps; Individual Assessment shows a score-vs-threshold bar; Batch page offers an example CSV template download; Machine Type is now case-insensitive (`m` is read as `M`).
- `.gitignore` now keeps `data/raw/CMAPSSData/test_FD001.txt` tracked so a deployed copy still has its built-in demo data; other raw data stays ignored.
- Second polish pass: sidebar footer note and a new "About and Limitations" page; plain-language glossary on the RUL, Fleet Health and About pages; Critical/High/Monitor shown in colour (chart, tables, per-engine badge; CSV exports keep plain labels); example deployment notes and `.streamlit/config.toml`.
- Bug fixed: the Fleet RUL distribution chart ordered its bins as text (100-112 before 18-30); bars now follow numeric order.
- Added `tests/test_app_pages.py` (smoke test of every page). Test count is now 40 (all passing).
- Not changed: models were not retrained. `train_baseline.py` and `train_rul.py` were not rerun because the raw training datasets are not in the repository.

## Change log (15 December 2026, visual and validation refresh)

- Added a **System Overview** page with live artifact status, dataset and evaluation summaries, and a local industrial machinery visual.
- Replaced the blue/cyan visual identity with the dark emerald, metallic-green and gold palette specified for the demonstration.
- Added restrained page entrance, card hover, progress, and navigation motion with reduced-motion support.
- Added local industrial imagery placements to Individual Assessment, RUL Estimation, Fleet Health, and About and Limitations.
- Changed Batch CSV Analysis to process valid rows even when other rows are invalid; the downloadable table includes CSV row number, validation status, model score and assessment/error text.
- Added 50 representative individual-input combinations and explicit missing, NaN, infinity, negative, zero-speed and threshold-consistency tests.
- No saved models or evaluation artifacts were retrained or replaced during this refresh.

## Change log (15 December 2026, professional UI/UX redesign)

- Replaced the large prototype-style hero with a compact, image-backed machine-system header.
- Rebuilt the sidebar brand and navigation visual system with a logo mark, numbered destination indicators, active green state, hover transitions and a clear footer divider.
- Standardized the dashboard palette on `#07130E`, `#0B1C13`, `#10251A`, `#264A35`, `#22C55E`, `#4ADE80`, `#C5A45A`, `#F0F5F0` and `#A7B8AA`.
- Removed the global photographic background and used local industrial assets only in strategic overview and feature surfaces.
- Tightened card radii, spacing, metric typography and section hierarchy; KPI labels remain visible rather than truncated.
- Added page entrance, card hover, progress transition and reduced-motion behavior without changing prediction logic or model artifacts.
- Added responsive column wrapping and compact sidebar/main padding for narrower widths.
- Narrowed the classifier artifact-load exception handling to specific file, data and serialization errors.

## Change log (15 December 2026, phase-based UI restyle)

- Applied a presentation-only design system in the existing Streamlit theme and single `inject_ui_theme()` CSS block.
- Updated overview KPIs to equal-height, tabular-number cards with a thin hover accent and compact image-backed hero.
- Polished the sidebar with a compact brand mark, pill navigation, numbered text indicators, active/hover states and a quiet footer divider.
- Converted fleet RUL and priority bars to styled Altair charts while preserving their existing data and priority order/colors.
- Added an individual-score threshold marker and bounded RUL interval range presentation.
- Added loading spinners and clearer empty-state hints for snapshots, worklists and invalid batch results.
- Added 390px and 768px responsive rules, text contrast, column wrapping and reduced-motion behavior.
- Replaced deprecated Altair container-width arguments with Streamlit's `width="stretch"` API.
- No model, dataset, RUL, fleet calculation or prediction function was modified for this restyle.

## Remaining priorities

1. Check consistency between application behavior, model configuration/evaluation metadata, tests, and documentation as features evolve.
2. Improve engineering quality and reproducibility with focused changes, including test automation where appropriate.
3. Polish the UI/UX without replacing the existing Streamlit architecture.
4. Prepare deployment and competition presentation materials, preserving clear statements of scope and limitations.

Verify the current repository before selecting work; do not assume these priorities are still outstanding.

## Multi-agent handoff

- Treat the current repository as the source of truth. Before work, read the root `AGENTS.md` if present, this status file, relevant implementation and tests, and inspect current Git status and recent commits.
- Preserve existing uncommitted changes. If unexplained changes conflict with the task, stop and ask the owner.
- Keep changes focused, avoid unnecessary dependencies and rewrites, and do not retrain or replace models without a clear reason.
- Run relevant tests when permitted; report only commands actually run and results actually observed. Update this document after meaningful project milestones.
- The owner controls Git commits, pushes, remote configuration, and repository visibility. Do not commit, push, change remotes, force-push, or rewrite history. Provide commands for the owner to run when needed.
- Never add datasets, credentials, environment files, local databases, or generated temporary files to Git unless the owner explicitly approves them.
