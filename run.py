"""
MLOps Batch Job - Rolling Mean Signal Pipeline
Primetrade.ai Technical Assessment - Task 0
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to both file and stdout."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, payload: dict) -> None:
    """Write metrics JSON to output file and print to stdout."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate YAML config file."""
    required_fields = {"seed", "window", "version"}

    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    missing = required_fields - set(config.keys())
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(config['seed']).__name__}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"Config 'version' must be a string, got: {type(config['version']).__name__}")

    logger.info(f"Config loaded — seed={config['seed']}, window={config['window']}, version={config['version']}")
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate the CSV dataset."""
    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if Path(input_path).stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")

    if df.empty:
        raise ValueError("Dataset contains no rows after parsing.")

    if "close" not in df.columns:
        raise ValueError(f"Required column 'close' not found. Available columns: {list(df.columns)}")

    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only null values.")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """Compute rolling mean of 'close' column.

    NaN values are produced for the first (window-1) rows.
    These rows are excluded from signal computation.
    """
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    nan_count = rolling_mean.isna().sum()
    logger.info(f"Rolling mean computed (window={window}) — {nan_count} leading NaN rows excluded from signal")
    return rolling_mean


def compute_signal(close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """Generate binary signal: 1 if close > rolling_mean, else 0.

    Rows where rolling_mean is NaN (first window-1 rows) are excluded.
    """
    valid_mask = rolling_mean.notna()
    signal = pd.Series(0, index=close.index)
    signal[valid_mask] = (close[valid_mask] > rolling_mean[valid_mask]).astype(int)

    valid_count = valid_mask.sum()
    signal_sum = signal[valid_mask].sum()
    logger.info(
        f"Signal generated — valid rows: {valid_count}, "
        f"signal=1 count: {signal_sum}, signal=0 count: {valid_count - signal_sum}"
    )
    return signal, valid_mask


def main():
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input",   default="data.csv",     help="Path to input CSV file")
    parser.add_argument("--config",  default="config.yaml",  help="Path to YAML config file")
    parser.add_argument("--output",  default="metrics.json", help="Path to output metrics JSON")
    parser.add_argument("--log-file", default="run.log",     help="Path to log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("MLOps Pipeline Job STARTED")
    logger.info(f"Input:   {args.input}")
    logger.info(f"Config:  {args.config}")
    logger.info(f"Output:  {args.output}")
    logger.info(f"Log:     {args.log_file}")
    logger.info("=" * 60)

    version = "v1"  # fallback before config is loaded

    try:
        # --- Step 1: Load + validate config ---
        logger.info("Step 1/4 — Loading and validating config ...")
        config = load_config(args.config, logger)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        # Set random seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set: numpy.random.seed({seed})")

        # --- Step 2: Load + validate dataset ---
        logger.info("Step 2/4 — Loading and validating dataset ...")
        df = load_dataset(args.input, logger)
        rows_loaded = len(df)

        # --- Step 3: Rolling mean ---
        logger.info("Step 3/4 — Computing rolling mean ...")
        rolling_mean = compute_rolling_mean(df, window, logger)

        # --- Step 4: Signal generation + metrics ---
        logger.info("Step 4/4 — Generating signals and computing metrics ...")
        signal, valid_mask = compute_signal(df["close"], rolling_mean, logger)

        rows_processed = rows_loaded
        valid_rows = int(valid_mask.sum())
        signal_rate = float(signal[valid_mask].mean())

        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        write_metrics(args.output, metrics)

        logger.info("-" * 60)
        logger.info(f"METRICS SUMMARY:")
        logger.info(f"  rows_processed : {rows_processed}")
        logger.info(f"  valid_rows     : {valid_rows}")
        logger.info(f"  signal_rate    : {round(signal_rate, 4)}")
        logger.info(f"  latency_ms     : {latency_ms}")
        logger.info(f"  seed           : {seed}")
        logger.info(f"  status         : success")
        logger.info("-" * 60)
        logger.info("MLOps Pipeline Job COMPLETED — status: success")
        logger.info("=" * 60)

        sys.exit(0)

    except Exception as exc:
        latency_ms = int((time.time() - start_time) * 1000)
        error_message = str(exc)

        logger.error(f"Pipeline FAILED: {error_message}", exc_info=True)

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": error_message
        }

        try:
            write_metrics(args.output, error_metrics)
        except Exception as write_err:
            logger.error(f"Could not write error metrics: {write_err}")

        logger.info("MLOps Pipeline Job COMPLETED — status: error")
        logger.info("=" * 60)

        sys.exit(1)


if __name__ == "__main__":
    main()
