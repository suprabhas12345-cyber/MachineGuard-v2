# MachineGuard

MachineGuard is a local educational prototype with a scikit-learn classifier and a separate experimental RUL regression module.

## Problem statement

The project studies whether measurements in an AI4I 2020 record are associated with the dataset's `Machine failure` label. It is a binary, same-record classification task. Given one row of operating measurements, the fitted model returns an uncalibrated model score and a threshold-based class decision.

The AI4I classifier does **not** predict whether a machine will fail in a future time window, estimate the time of a breakdown, or estimate remaining useful life (RUL). A separate experimental FD001 module estimates RUL from simulated turbofan engine data and is available on its own page in the app.

## Dataset and attribution

The `ai4i2020.csv` file used for training (not included in the repository; place it in the project folder to retrain) is the [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i). UCI describes it as synthetic and provides 10,000 records. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); attribute the dataset to the UCI Machine Learning Repository and cite the dataset page when redistributing or presenting it.

Because labels and measurements are synthetic, results are evidence about this dataset and its label-generation process. They do not establish performance on real industrial equipment.

## Target and input features

Target: `Machine failure`.

Inputs:

- `Type` (categorical)
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

Excluded columns: `UDI` and `Product ID` are identifiers; `Machine failure` is the target; `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are failure-mode labels that would reveal components of the target. The primary model does not add derived features intended to reconstruct the documented failure rules.

## Training and evaluation

Run `train_baseline.py` to:

1. Read the bundled CSV and select the documented input features.
2. Make a stratified random row split: 70% training, 15% validation, and 15% test, using random seed 42.
3. Fit scaling and one-hot encoding inside a scikit-learn pipeline on training data only.
4. Compare a prior-probability `DummyClassifier` baseline and four scikit-learn classifiers using validation Average Precision.
5. Select the highest-AP model and choose a threshold by maximizing F1 on validation data.
6. Evaluate the chosen model once on the held-out test partition and save its model, configuration, and evaluation report under `models/`.

The split is random by row, not chronological. It estimates performance on a stratified random holdout and is not evidence of future-period generalization. Test-set results are not used to select a model or threshold.

### Metrics

- **Average Precision** summarizes precision–recall performance across model-score thresholds; it is useful when failure records are a minority.
- **Precision** is the fraction of flagged test rows that are positive.
- **Recall** is the fraction of positive test rows that are flagged.
- **F1** combines precision and recall at the validation-selected threshold.
- **ROC-AUC** measures ranking across thresholds and is secondary to the precision–recall view for this imbalanced target.
- The confusion matrix uses actual classes as rows and predictions as columns.

The model score is **not calibrated** as a real-world failure probability. Feature importance describes predictive behavior and does not establish causation.

## Experimental C-MAPSS FD001 RUL module

Run `python train_rul.py` to train, calibrate and evaluate regression pipelines on the local NASA C-MAPSS FD001 files in `data/raw/CMAPSSData/`. The script:

1. Reads the whitespace-separated, headerless training and test files and assigns the 26 documented column names.
2. Defines each training row's RUL as that engine's maximum observed cycle minus the row's cycle, then caps training targets at 125 cycles. The cap is an experimental modeling choice.
3. Assigns whole training engines to fit, model-selection validation and interval calibration groups (60/20/20 engines for the 100-engine FD001 training set). No time-series rows from an engine are split across groups.
4. Samples one validation observation per validation engine, reproducibly choosing a cycle in the inclusive 50%-90% lifespan range and strictly before engine end (seed 2026). Targets are capped at 125 cycles.
5. Compares the 300-tree Random Forest, three compact Random Forest configurations (100/16/2, 75/12/4, 50/10/8 for tree count/depth/minimum leaf size), and `HistGradientBoostingRegressor` by validation MAE. Median imputation is fitted inside each pipeline on fit-engine rows only.
6. Keeps the selected model fitted only on the fit group. A separate sample, one pre-terminal observation from each calibration engine in the same 50%-90% truncation range (seed 2028), produces absolute residuals against capped RUL. These residuals are not used to fit or choose the model. The old validation engines are not reused for calibration.
7. Uses the finite-sample split-conformal rank `ceil((n+1) * 0.90)` of sorted absolute residuals as a symmetric radius. For the current 20 calibration engines this is rank 19. The point and endpoints are clipped to the valid target range `[0, 125]` cycles. If a sample is too small for the requested rank, calibration falls back to the full supported interval.
8. Only after fitting, model selection and interval calibration are frozen does the script read official test trajectories and RUL labels. It evaluates one prediction and interval per test engine using the last observed row and corresponding official RUL label. Test values do not affect model or interval fitting.

The official test report includes MAE, RMSE, and the asymmetric NASA score (sum across engines; lower is better). Underestimates use an exponential scale of 13 cycles and overestimates a scale of 10 cycles. It also reports empirical interval coverage for capped targets and uncapped official targets, and average interval width `mean(upper - lower)` in cycles. Capped coverage checks whether `min(actual RUL, 125)` lies inside the interval; uncapped coverage checks the raw official value (an actual value above 125 cannot be covered by design). These are descriptive proportions on the single held-out simulated test set, not a future-performance guarantee.

The nominal 90% split-conformal-style level relies on calibration and evaluation examples being exchangeable. The calibration set contains only 20 engines, making its tail quantile coarse; additionally, the calibration sample is a randomly selected mid-to-late truncated observation, whereas official test evaluation uses each test engine's final observed row with an unknown future RUL label. That distribution mismatch and the synthetic simulator weaken the formal coverage interpretation. The displayed interval is an aggregate uncertainty aid, not a calibrated confidence statement for an individual engine. Tree-to-tree variation in the Random Forest is not used as an interval.

The model is deliberately not refit on validation or calibration engines after interval calibration: adding engines would change the prediction residual distribution and invalidate this simple calibration. Consequently, it is fitted on 60 rather than all 100 training engines; this is a point-performance/data-efficiency trade-off made to keep calibration separate.
The evaluation JSON also records the saved pipeline's size in bytes and MiB.

Generated files:

- `models/rul_pipeline.joblib`
- `models/rul_config.json`
- `models/rul_evaluation.json`

This is a simulated-dataset experiment, not evidence of performance on real engines. The 125-cycle cap applies to the model target and app predictions/interval endpoints. Official uncapped test labels are also reported for point metrics and uncapped coverage so the cap's effect remains visible.

### Using the RUL Estimation page

Start the app and choose **RUL Estimation** in the sidebar. The built-in demonstration loads `data/raw/CMAPSSData/test_FD001.txt`; select an engine ID to estimate RUL from its latest observed cycle. The page does not load or use `RUL_FD001.txt` labels.

Alternatively, upload a comma-separated telemetry CSV containing these columns:

```text
unit_number,time_in_cycles,op_setting_1,op_setting_2,op_setting_3,sensor_1,...,sensor_21
```

Engine IDs and cycle numbers must be positive whole numbers. All required measurements must be numeric and finite, and each `(unit_number, time_in_cycles)` pair must be unique. After validation, select an engine; the app predicts from its latest available row and displays the readings and sensor trends across its available cycles. Extra CSV columns are ignored and are not passed to the model.

The estimate and nominal 90% conformal-style interval are results from NASA C-MAPSS FD001 simulation, not a real-world engine guarantee. The interval is calibrated from 20 engine-disjoint training examples and may not cover at that rate when operating conditions or the evaluation sampling point differ. It describes marginal empirical error behavior under assumptions; it is not an individual-engine confidence level. The model cannot estimate RUL above the explicit 125-cycle cap, does not predict an exact failure date, and should not be used for maintenance or safety decisions without validation on suitable real-world data.

### Using the Fleet Health page

Choose **Fleet Health** in the sidebar and use either the built-in FD001 telemetry or upload a CSV with the same required 26-column telemetry schema described above. The app validates the file, identifies the latest available row for each engine, and calls the saved RUL pipeline once for the fleet. The full assessment remains ranked by predicted RUL (lowest first), with the latest cycle and a configurable priority label. Fleet RUL distribution, priority counts, summary KPIs, and a downloadable complete assessment CSV are provided.

The maintenance worklist can be filtered to **All**, **Critical**, **High**, or **Monitor**. Its ranked list shows engine ID, predicted RUL, latest observed cycle, and priority, with a separate CSV export for the current filter. The full-fleet assessment and its CSV export remain available regardless of that filter. Select an engine to review its prediction, priority, latest available cycle, operating settings, sensor readings, a historical predicted-RUL trace, and historical sensor trends. Choose a subset of sensors to plot; the default is three.

The default priority heuristics are **Critical** at or below 20 cycles, **High** above 20 and at or below 50 cycles, and **Monitor** above 50 cycles. Set positive whole-number thresholds from 1 to 1000; the High threshold must be greater than the Critical threshold. Lower predicted RUL maps to a higher priority under these configurable demonstration rules. RUL is the model estimate; priority is a separate threshold heuristic. Neither is a validated safety threshold, a maintenance recommendation, or a guarantee. The historical predicted-RUL trace evaluates each observed row independently with the saved model; it is not a temporal sequence model. Training RUL labels were capped at 125 cycles, so the trace is not an unrestricted remaining-life estimate. Sensor trends are descriptive and do not identify causes of a prediction or failure.

Fleet and individual engine estimates use the latest *available* observation in that engine's input. For uploaded data this may not be the engine's true final cycle. The app does not load official `RUL_FD001.txt` labels for either built-in or uploaded fleet estimates. Predictions and trends should be interpreted only within the NASA C-MAPSS FD001 simulation context; they do not establish performance on real engines.

The historical predicted-RUL trace passes each available row through the saved pipeline as an independent prediction, and shows the bounded point estimate with calibrated interval endpoints; the estimator is not a temporal sequence model. Rows are sorted by observed cycle, and only operating-setting/sensor columns are used as model inputs. Missing or invalid cycles and duplicate engine-cycle records are rejected by telemetry validation. The 125-cycle cap is shown beside the trace; predictions and interval endpoints remain within 0-125 cycles.

### Persistent fleet snapshots

The Fleet Health page can save an assessment to a local SQLite database. Saving requires an explicit fleet name and form submission. A snapshot contains its UTC save time, fleet name, engine count, summary metrics and priority thresholds, the selected model name, SHA-256 fingerprints of the saved model and configuration (including the active priority thresholds), and one latest-cycle/RUL/priority record per engine. Raw telemetry and sensor readings are not saved.

On Windows, the default database is `%LOCALAPPDATA%\MachineGuard\fleet_history.sqlite3` (normally under the current user's local application data). On other platforms it uses `$XDG_DATA_HOME/MachineGuard/fleet_history.sqlite3`, falling back to `~/.local/share/MachineGuard/fleet_history.sqlite3`. To choose another local path, set `MACHINEGUARD_HISTORY_DB` before starting Streamlit; for example, in PowerShell:

```powershell
$env:MACHINEGUARD_HISTORY_DB = "$env:LOCALAPPDATA\MachineGuard\fleet_history.sqlite3"
streamlit run app.py
```

Snapshot history is shown newest first. Select a saved snapshot to inspect its engine records, or explicitly confirm deletion; deleting a snapshot removes only its summary and saved assessment records, not current telemetry or model files. Two snapshots can be compared for fleet counts, priority summaries, and per-engine predicted-RUL/priority changes. For matching model and configuration fingerprints, a higher later predicted RUL is labelled **Improved** and a lower one **Worsened**; these labels describe model outputs only and do not establish actual mechanical change. If fingerprints differ, common-engine changes are labelled not directly comparable and the UI warns against a like-for-like interpretation. This local history is not encrypted; protect access to the computer and database file accordingly.

Run the app regression, RUL-trace, and temporary-database snapshot tests from the project folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

## Interface

The Streamlit interface uses a black and dark-emerald industrial command-centre theme, with neon-green emphasis, restrained metallic borders, smooth page-entry and card interactions, and reduced-motion support. A system overview provides live artifact and held-out metric summaries. Three local industrial machine photographs are stored in `assets/` and used across overview, assessment, RUL and fleet sections without runtime network requests.

## Installation and execution

Use Python 3.11 or newer. From this folder in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 if the browser does not open by itself.

### Data files: what is needed to run vs. to retrain

To **run the app** you only need the files already in the repository: the saved models in `models/` and `data/raw/CMAPSSData/test_FD001.txt`.

To **retrain** you must download the raw datasets yourself, because they are excluded from Git:

- `train_baseline.py` needs `ai4i2020.csv` in the project folder ([UCI AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i)).
- `train_rul.py` needs `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/raw/CMAPSSData/` (NASA C-MAPSS turbofan dataset).

### Input checks on the classifier pages

Physically impossible values (zero or negative temperatures or speed, negative torque or tool wear) are rejected. Fleet Health shows priorities in colour (red Critical, orange High, green Monitor), and an **About and Limitations** page plus a plain-language glossary explain the terms. Machine Type is case-insensitive. The Batch page has a button to download an example CSV template. Values outside the approximate range seen in the AI4I training data are accepted but flagged with a warning, because the score there is an extrapolation.

The app loads the existing saved model artifacts and does not train either model when launched. Ensure the classifier artifacts, RUL artifacts, and built-in FD001 telemetry file are present in their documented locations. The Streamlit app provides individual classification, batch CSV analysis, model/evaluation information, single-engine RUL estimation, and fleet prioritization. Classifier batch input must include all six listed AI4I feature columns. The classifier training script generates these classifier files:

- `models/machineguard_pipeline.joblib`
- `models/model_config.json`
- `models/evaluation.json`

Do not load Joblib model files from untrusted sources: Joblib uses Python serialization and loading an untrusted artifact can execute code.

## Deploying online (optional)

The app can be hosted for free on Streamlit Community Cloud. This has not been tested on a hosted service, so check each step.

1. Put the project folder on GitHub. `.venv/`, local databases and the large raw datasets are already excluded by `.gitignore`; `test_FD001.txt` and the models (about 40 MB) are kept so the built-in demo works.
2. Sign in at share.streamlit.io with GitHub, choose **Create app**, pick the repository and branch, and set the main file to `app.py`. Under advanced settings, choose Python 3.12 or newer if offered.
3. Know the limits of a hosted copy: saved fleet snapshots live on the server's temporary disk, so they can disappear when it restarts and are visible to every visitor of that copy. Do not upload private data.

`.streamlit/config.toml` holds the theme colour and turns off usage-statistics collection.

## Limitations

- AI4I 2020 is synthetic; the project has no validation on real machines.
- The target is associated with the recorded row, not a future prediction horizon.
- The random row split is not a chronological validation design.
- The threshold maximizes validation F1, which is a project decision rule and not a maintenance-cost optimum.
- Scores are uncalibrated and feature importance is not causal.
- Correlated rows and the dataset's simulator-generated labels may make random-holdout results more favorable than performance on new operating periods or equipment.
- This project is an educational prototype, not a certified industrial safety system.
