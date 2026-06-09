# MLOps Rolling Mean Signal Pipeline

**Primetrade.ai — ML Engineering Internship | Task 0 Technical Assessment**

A minimal, reproducible MLOps-style batch job that loads OHLCV market data, computes a rolling mean on the `close` price, generates a binary trading signal, and writes structured metrics + logs — runnable both locally and in Docker.

---

## Project Structure

```
mlops-task/
├── run.py            # Main pipeline script
├── config.yaml       # Experiment configuration (seed, window, version)
├── data.csv          # 10,000-row OHLCV dataset (BTC/USD, 1-min bars)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Docker build spec
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md         # This file
```

---

## Local Run Instructions

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

All arguments are optional and default to the names above. Custom paths example:

```bash
python run.py --input /data/my_ohlcv.csv --config my_config.yaml --output out/metrics.json --log-file out/run.log
```

### Expected output (stdout)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 53,
  "seed": 42,
  "status": "success"
}
```

Exit code `0` on success, non-zero on failure.

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

The container bundles `data.csv` and `config.yaml`, runs the pipeline, prints the metrics JSON to stdout, and exits.

### Mount custom files (optional)

```bash
docker run --rm \
  -v $(pwd)/data.csv:/app/data.csv \
  -v $(pwd)/config.yaml:/app/config.yaml \
  mlops-task
```

---

## Configuration (`config.yaml`)

| Field     | Type   | Description                                    |
|-----------|--------|------------------------------------------------|
| `seed`    | int    | Random seed for reproducibility (e.g. `42`)    |
| `window`  | int    | Rolling mean window size in rows (e.g. `5`)    |
| `version` | string | Pipeline version tag for output tracking       |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Pipeline Steps

1. **Load & validate config** — parses YAML, checks required fields, sets `numpy.random.seed(seed)`
2. **Load & validate dataset** — reads CSV, checks file existence, non-emptiness, and presence of `close` column
3. **Rolling mean** — computes `close.rolling(window=window, min_periods=window).mean()`; the first `window-1` rows produce NaN and are excluded from signal computation
4. **Signal generation** — `signal = 1 if close > rolling_mean else 0` (over valid rows only)
5. **Metrics + timing** — computes `rows_processed`, `signal_rate` (mean of signal over valid rows), `latency_ms`

---

## Output Files

### `metrics.json` — Success

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 53,
  "seed": 42,
  "status": "success"
}
```

### `metrics.json` — Error

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: ['open', 'high']"
}
```

> The metrics file is **always** written — in both success and error cases.

---

## Error Handling

The pipeline handles and reports these cases gracefully (writes error JSON, logs the exception, exits non-zero):

- Config file not found
- Missing required config fields (`seed`, `window`, `version`)
- Input CSV not found or empty
- Invalid CSV format
- Missing `close` column

---

## Reproducibility

Results are deterministic given the same `seed` and `window`:

- `numpy.random.seed(seed)` is set before any computation
- `pandas.rolling()` with fixed `min_periods` produces identical output on identical input
- No stochastic steps in the pipeline

---

## Logging (`run.log`)

Logs are written to both the log file and stdout. Each entry includes a UTC timestamp and log level. A complete run captures:

- Job start
- Config loaded (seed / window / version)
- Rows loaded and column names
- Rolling mean computation + NaN row count
- Signal counts (1s vs 0s)
- Metrics summary
- Job end + status
- Any exceptions with full tracebacks
