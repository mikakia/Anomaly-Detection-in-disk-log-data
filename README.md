# Anomaly Detection Pipeline

Detect disk failures in Backblaze SMART data as anomalies.

The main model is an LSTM/GRU autoencoder that keeps temporal dependencies. It learns to reconstruct normal behavior, and a high reconstruction error flags an anomaly. We test how the training data affects it by training on 0%, 1%, 5% and 10% failure data, and compare it to Isolation Forest or One-Class SVM baselines on sliding windows.


## Dataset
2025 Data, Q4 1.2 GB Zip file, 12.17 GB on Disk, 92 files
## Structure
```
anomalyDetection/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
│
├── configs/
│   ├── base.yaml
│   ├── failures_0pct.yaml
│   ├── failures_1pct.yaml
│   ├── failures_5pct.yaml
│   └── failures_10pct.yaml
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── predict.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_backblaze.py
│   │   ├── clean.py
│   │   ├── add_failures.py
│   │   └── windows.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── autoencoder.py
│   │   ├── isolation_forest.py
│   │   └── one_class_svm.py
│   │
│   ├── train/
│   │   ├── __init__.py
│   │   ├── train_autoencoder.py
│   │   └── train_baselines.py
│   │
│   └── evaluate/
│       ├── __init__.py
│       ├── metrics.py
│       ├── compare_models.py
│       └── plots.py
│
├── saved_models/
│   └── .gitkeep
│
├── results/
│   ├── plots/
│   │   └── .gitkeep
│   └── tables/
│       └── .gitkeep
│
├── notebooks/
│   └── explore_data.ipynb
│
└── tests/
    ├── test_windows.py
    ├── test_add_failures.py
    └── test_models.py
```
## Steps

We start with the Jupyter notebook to explore data.

1. **Download a slice of Backblaze data** into `data/raw/` (3 months).
2. **Load data in `src/data/load_backblaze.py`** (`load_csv`, `load_backblaze`). 
3. **Explore in `notebooks/explore_data.ipynb` using data from step 2**:
   - how many disks and how many failures
   - missing values
   - disk models etc
4. **When finding something useful in EDA, we write as a function in the corresponding src files**
   - `src/data/clean.py` - missing values, features, scaling
   - `src/data/windows.py` - sliding windows and labels
   - `src/data/add_failures.py` - 0/1/5/10% failure training sets
5. **Build the models** in `src/models/`: Isolation Forest, the GRU/LSTM autoencoder, then One-Class SVM.
6. **Training and evaluation** in `src/train/` and `src/evaluate/`, then connect everything in `main.py`.
7. **Add configs**, once we know which settings we actually need.



## Folders

| Folder | Purpose |
|---|---|
| `main.py` | Entry point. Reads a config (if there is) and runs the whole pipeline in order. |
| `configs/` | Experiment settings in YAML. `base.yaml` has shared values (window size, epochs, GRU or LSTM). Each `failures_Xpct.yaml` overrides only the failure ratio. |
| `data/raw/` | Original Backblaze CSVs, never modified. |
| `data/processed/` | Cleaned data and windowed arrays ready for training. |
| `src/data/` | Everything that prepares data. |
| `src/models/` | The model classes. |
| `src/train/` | Training scripts: build a model, fit it, save it. |
| `src/evaluate/` | Metrics, model comparison and plots. |
| `src/config.py` | Loads the YAML configs on top of defaults held in code. |
| `src/predict.py` | Scores new data with a trained model. |
| `saved_models/` | Trained models and the fitted scaler. |
| `results/plots/` | Figures (ROC curves, error distributions, performance vs failure %). |
| `results/tables/` | Metric tables (CSV), one per run. |
| `notebooks/` | Exploration only, not part of the pipeline. |
| `tests/` | Small checks for windowing, failure mixing and models. |

Notes:
- `__init__.py` files make the `src/` folders importable packages.
- `.gitkeep` files keep empty folders in Git; delete them once a folder has real files.
- **Gitignore:** Adding `data/raw/`, `data/processed/` and `saved_models/` to `.gitignore` so large files are not committed.

## Models

All three models share the same interface (`AnomalyDetector` in `src/models/base.py`), so the comparison code can loop over them without special cases:

```
fit(train_windows)
score(windows)       -> anomaly score per window (higher = more anomalous)
predict(windows)     -> 0 or 1
save(path) / load(path)
```

**Classes for the different models**
- **`RNNAutoencoder`** (`autoencoder.py`): encoder RNN, small bottleneck, decoder RNN. `model_type` is `"lstm"` or `"gru"`. 
- **`IsolationForestDetector`** (`isolation_forest.py`)
- **`OneClassSVMDetector`** (`one_class_svm.py`)
- **Scaler**: fitted on training data only, saved to `saved_models/`, reused for test data and new disks.

Everything outside the models is plain functions.

## Functions per file 

### `main.py`
- `parse_args()`
- `run_pipeline(config)`
- `main()`

### `src/config.py`
- `load_config(path=None)`

### `src/predict.py`
- `load_trained_model(model_name)`
- `predict_windows(model, windows)`
- `predict_disk(model, disk_dataframe)`

### `src/data/load_backblaze.py`
- `list_csv_files(raw_dir)`
- `load_csv(path)`
- `load_backblaze(raw_dir)`
- `build_disk_series(df)`

### `src/data/clean.py`
- `select_features(df)`
- `drop_sparse_columns(df, max_missing)`
- `drop_constant_columns(df)`
- `handle_missing_values(df)`
- `sort_by_date(df)`
- `fit_scaler(train_df)`
- `apply_scaler(df, scaler)`
- `save_scaler(scaler, path)` / `load_scaler(path)`
- `clean_data(df, config)`

### `src/data/add_failures.py`
- `split_healthy_and_failing(df)`
- `split_disks_train_test(df, test_size)`
- `build_train_set(healthy_df, failing_df, failure_ratio)`
- `build_test_set(healthy_df, failing_df)`

### `src/data/windows.py`
- `make_windows(disk_df, window_size, stride)`
- `label_windows(windows, failure_dates, horizon_days)`
- `build_windows_for_all_disks(df, window_size, stride)`
- `flatten_windows(windows)`
- `save_windows(windows, labels, path)` / `load_windows(path)`

### `src/models/base.py`
- class `AnomalyDetector`: `fit`, `score`, `predict`, `save`, `load`

### `src/models/autoencoder.py`
- class `RNNAutoencoder`: `__init__(window_size, n_features, model_type, latent_dim)`, `build_model`, `fit`, `set_threshold`, `reconstruct`, `score`, `predict`, `save`, `load`

### `src/models/isolation_forest.py`
- class `IsolationForestDetector`: `__init__(**params)`, `fit`, `score`, `predict`, `save`, `load`

### `src/models/one_class_svm.py`
- class `OneClassSVMDetector`: `__init__(**params)`, `fit`, `score`, `predict`, `save`, `load`

### `src/train/train_autoencoder.py`
- `train_autoencoder(config)`
- `plot_training_history(history)`
- `main()`

### `src/train/train_baselines.py`
- `train_isolation_forest(config)`
- `train_one_class_svm(config)`
- `main()`

### `src/evaluate/metrics.py`
- `compute_precision_recall_f1(y_true, y_pred)`
- `compute_roc_auc(y_true, scores)`
- `compute_all_metrics(y_true, scores, y_pred)`

### `src/evaluate/compare_models.py`
- `evaluate_model(model, test_windows, test_labels)`
- `compare_models(models, test_windows, test_labels)`
- `compare_failure_levels(results_per_level)`
- `save_results_table(table, path)`

### `src/evaluate/plots.py`
- `plot_roc_curves(results)`
- `plot_error_distribution(scores, labels, threshold)`
- `plot_performance_vs_failure_ratio(results)`
- `plot_gru_vs_lstm(results)`
- `plot_loss_curve(history)`

### `tests/test_windows.py`
- `test_window_shape()`, `test_stride()`, `test_window_labels()`

### `tests/test_add_failures.py`
- `test_failure_ratio()`, `test_no_disk_in_both_sets()`

### `tests/test_models.py`
- `test_fit_and_score_shapes()`, `test_predict_returns_binary()`, `test_save_and_load()`

## Running

```
python main.py                                       # defaults
python main.py --config configs/failures_5pct.yaml   # with configs for the experiments
```


