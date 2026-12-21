"""Unit and end-to-end CLI tests for Phase 2 features (--step predict, split-conformal, --step drift)."""

import math
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from src.config import AppConfig
from src.mlops.registry import ModelRegistry
from src.use_cases.forecast_service import ForecastService
from src.use_cases.pipeline_orchestrator import AquaTradePipeline


def _build_raw_dataset(
    sample_raw_df: pd.DataFrame,
    periods: int = 48,
    drift_after_month: int | None = None,
    drift_multiplier: float = 1.0,
    trend_slope: float = 8.0,
) -> pd.DataFrame:
    template = sample_raw_df[(sample_raw_df.YEAR_ID == 2020) & (sample_raw_df.TIMEPERIOD_ID == 1)]
    frames = []
    for idx, dt in enumerate(pd.date_range("2020-01-01", periods=periods, freq="MS")):
        frame = template.copy()
        frame["YEAR_ID"] = dt.year
        frame["TIMEPERIOD_ID"] = dt.month
        mult = (
            drift_multiplier
            if (drift_after_month is not None and idx >= drift_after_month)
            else 1.0
        )
        frame["AMOUNT"] = (frame["AMOUNT"] + (idx % 12) * 35.0 + idx * trend_slope) * mult
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_split_conformal_exact_quantile_and_empirical_coverage():
    # Pooled split-conformal without calibration_steps
    residuals = [-10.0, 20.0, -30.0, 40.0, -50.0, 60.0, -70.0, 80.0, -90.0, 100.0]
    preds = np.array([500.0, 510.0, 520.0])
    lower, upper, method = ForecastService.compute_prediction_intervals(
        predictions=preds,
        confidence_level=0.80,
        calibration_residuals=residuals,
    )
    assert method == "split_conformal"
    n = len(residuals)
    q_level = min(1.0, math.ceil((n + 1) * 0.80) / n)
    expected_q = float(np.quantile(np.abs(residuals), q_level, method="higher"))
    np.testing.assert_allclose(upper - preds, expected_q)
    np.testing.assert_allclose(preds - lower, expected_q)

    # Empirical coverage check on i.i.d. residual draws
    rng = np.random.RandomState(42)
    cal_residuals = rng.normal(0.0, 25.0, size=200).tolist()
    test_true = 1000.0 + rng.normal(0.0, 25.0, size=400)
    test_preds = np.full(400, 1000.0)
    low, high, method_cov = ForecastService.compute_prediction_intervals(
        predictions=test_preds,
        confidence_level=0.90,
        calibration_residuals=cal_residuals,
    )
    assert method_cov == "split_conformal"
    empirical_coverage = float(np.mean((test_true >= low) & (test_true <= high)))
    assert empirical_coverage >= 0.85


def test_predict_with_model_anchor_parity_and_conformal_vs_fallback(
    temp_dir, synthetic_time_series
):
    forecaster = ForecastService(
        test_split_months=12,
        min_series_length=24,
        confidence_level=0.95,
        candidate_models=["LinearTrend"],
    )
    train_result, model_obj = forecaster.run_tournament(
        time_series_df=synthetic_time_series,
        series_id="Salmon__export_vlu__World",
        commodity_desc="Salmon",
        target_metric="export_vlu",
        horizon_months=6,
    )
    assert train_result.evaluation_protocol["interval_method"] == "split_conformal"

    registry = ModelRegistry(temp_dir / "models")
    registry.register_model(
        model_object=model_obj,
        series_id=train_result.series_id,
        commodity_desc=train_result.commodity_desc,
        target_metric=train_result.target_metric,
        champion_model_name=train_result.champion_model,
        metrics=train_result.evaluation.to_dict(),
        feature_columns=train_result.feature_columns,
        anchor_date=train_result.anchor_date,
        calibration_residuals=train_result.calibration_residuals,
        calibration_steps=train_result.calibration_steps,
        geography_desc=train_result.geography_desc,
        confidence_level=0.95,
    )
    loaded_model, meta = registry.load_model(train_result.series_id)

    # Full history inference matches run_tournament exactly
    pred_full = forecaster.predict_with_model(
        loaded_model, meta, synthetic_time_series, horizon_months=6
    )
    assert pred_full.evaluation_protocol["mode"] == "batch_inference"
    assert pred_full.evaluation_protocol["interval_method"] == "split_conformal"
    assert [p.predicted_value for p in pred_full.predictions] == [
        p.predicted_value for p in train_result.predictions
    ]
    assert [p.lower_bound for p in pred_full.predictions] == [
        p.lower_bound for p in train_result.predictions
    ]
    assert [p.upper_bound for p in pred_full.predictions] == [
        p.upper_bound for p in train_result.predictions
    ]

    # Truncated recent slice (last 18 months) produces IDENTICAL predictions thanks to anchor_date
    recent_df = synthetic_time_series.tail(18).reset_index(drop=True)
    pred_slice = forecaster.predict_with_model(loaded_model, meta, recent_df, horizon_months=6)
    assert [p.predicted_value for p in pred_slice.predictions] == [
        p.predicted_value for p in train_result.predictions
    ]
    assert [p.upper_bound for p in pred_slice.predictions] == [
        p.upper_bound for p in train_result.predictions
    ]

    # Legacy metadata without calibration_residuals falls back cleanly to z * sigma * sqrt(step_i)
    legacy_meta = dict(meta)
    legacy_meta["calibration_residuals"] = None
    legacy_meta["calibration_steps"] = None
    pred_fallback = forecaster.predict_with_model(
        loaded_model, legacy_meta, recent_df, horizon_months=4
    )
    assert pred_fallback.evaluation_protocol["interval_method"] == "heuristic_sqrt_h"
    z = NormalDist().inv_cdf((1 + 0.95) / 2)
    base_sigma = max(meta["metrics"]["rmse"], meta["metrics"]["mae"] * 1.25, 0.1)
    for step_i, pt in enumerate(pred_fallback.predictions, start=1):
        assert pt.upper_bound == pytest.approx(
            round(pt.predicted_value + z * base_sigma * np.sqrt(step_i), 2), abs=0.02
        )


def test_rolling_window_drift_and_retrain_policy(temp_dir, sample_raw_df):
    # 1. Stable stationary dataset: retrain_on_drift should NOT trigger retraining
    stable_raw = _build_raw_dataset(sample_raw_df, periods=48, trend_slope=0.0)
    stable_csv = temp_dir / "stable.csv"
    stable_raw.to_csv(stable_csv, index=False)

    cfg = AppConfig(
        base_dir=temp_dir,
        raw_data_path=stable_csv,
        processed_db_path=temp_dir / "stable.duckdb",
        models_dir=temp_dir / "models_stable",
        experiments_dir=temp_dir / "exp_stable",
        reports_dir=temp_dir / "rep_stable",
        default_top_n_commodities=1,
        default_target_metrics=["export_vlu"],
        default_forecast_horizon=3,
        min_series_length_for_forecast=36,
        default_test_split_months=12,
        drift_recent_window_months=12,
        drift_reference_window_months=12,
    )
    pipeline = AquaTradePipeline(cfg)
    df_stable = pipeline.run_etl()
    pipeline.run_persistence(df_stable)

    # Reads directly from DuckDB when df_transformed is None
    report_stable = pipeline.run_drift_check(retrain_on_drift=True)
    assert report_stable.baseline_period == "2022-01-01..2022-12-01"
    assert report_stable.target_period == "2023-01-01..2023-12-01"
    assert report_stable.baseline_rows == 24
    assert report_stable.target_rows == 24
    assert report_stable.overall_status != "SIGNIFICANT_DRIFT"
    assert report_stable.retrain_triggered is False
    assert pipeline.registry.list_models() == {}

    # 2. Shifted dataset: SIGNIFICANT_DRIFT triggers automated retraining
    drifted_raw = _build_raw_dataset(
        sample_raw_df, periods=48, drift_after_month=36, drift_multiplier=8.0
    )
    drifted_csv = temp_dir / "drifted.csv"
    drifted_raw.to_csv(drifted_csv, index=False)

    cfg_drift = AppConfig(
        base_dir=temp_dir,
        raw_data_path=drifted_csv,
        processed_db_path=temp_dir / "drifted.duckdb",
        models_dir=temp_dir / "models_drifted",
        experiments_dir=temp_dir / "exp_drifted",
        reports_dir=temp_dir / "rep_drifted",
        default_top_n_commodities=1,
        default_target_metrics=["export_vlu"],
        default_forecast_horizon=3,
        min_series_length_for_forecast=36,
        default_test_split_months=12,
        drift_recent_window_months=12,
        drift_reference_window_months=12,
    )
    pipeline_drift = AquaTradePipeline(cfg_drift)
    df_drifted = pipeline_drift.run_etl()
    pipeline_drift.run_persistence(df_drifted)

    report_drift = pipeline_drift.run_drift_check(retrain_on_drift=True)
    assert report_drift.overall_status == "SIGNIFICANT_DRIFT"
    assert report_drift.retrain_triggered is True
    assert len(pipeline_drift.registry.list_models()) == 1
    assert len(pipeline_drift.repository.get_forecasts()) == 3


def test_cli_end_to_end_predict_and_drift(temp_dir, sample_raw_df):
    repo_root = Path(__file__).resolve().parent.parent
    raw_df = _build_raw_dataset(
        sample_raw_df, periods=48, drift_after_month=36, drift_multiplier=10.0
    )
    csv_path = temp_dir / "cli_raw.csv"
    raw_df.to_csv(csv_path, index=False)
    db_path = temp_dir / "cli.duckdb"
    models_dir = temp_dir / "cli_models"
    reports_dir = temp_dir / "cli_reports"

    def run_cli(*extra_args: str) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, str(repo_root / "main.py"), *extra_args]
        return subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=True)

    # --help smoke test
    help_res = run_cli("--help")
    assert "predict" in help_res.stdout
    assert "drift" in help_res.stdout
    assert "--retrain-on-drift" in help_res.stdout

    # 1. ETL
    run_cli("--step", "etl", "--raw-path", str(csv_path), "--db-path", str(db_path))

    # 2. Forecast (train & register)
    run_cli(
        "--step",
        "forecast",
        "--db-path",
        str(db_path),
        "--models-dir",
        str(models_dir),
        "--reports-dir",
        str(reports_dir),
        "--top-n",
        "1",
        "--horizon",
        "3",
    )
    registry = ModelRegistry(models_dir)
    registered_ids = list(registry.list_models().keys())
    assert len(registered_ids) == 2

    # 3. Predict (batch inference for single series + all series, idempotent DB upsert)
    single_id = registered_ids[0]
    predict_res = run_cli(
        "--step",
        "predict",
        "--db-path",
        str(db_path),
        "--models-dir",
        str(models_dir),
        "--reports-dir",
        str(reports_dir),
        "--series-id",
        single_id,
        "--horizon",
        "3",
    )
    assert "Lower conformal" in predict_res.stdout

    # Repeated predict does not duplicate forecast rows
    run_cli(
        "--step",
        "predict",
        "--db-path",
        str(db_path),
        "--models-dir",
        str(models_dir),
        "--reports-dir",
        str(reports_dir),
        "--horizon",
        "3",
    )
    cfg = AppConfig(
        base_dir=temp_dir, processed_db_path=db_path, models_dir=models_dir, reports_dir=reports_dir
    )
    pipeline = AquaTradePipeline(cfg)
    assert len(pipeline.repository.get_forecasts()) == 6  # 2 series * 3 horizon months, no dups

    # 4. Drift with --retrain-on-drift triggers retraining and registers new versions
    drift_res = run_cli(
        "--step",
        "drift",
        "--db-path",
        str(db_path),
        "--models-dir",
        str(models_dir),
        "--reports-dir",
        str(reports_dir),
        "--top-n",
        "1",
        "--horizon",
        "3",
        "--drift-window",
        "12",
        "--drift-reference-window",
        "12",
        "--retrain-on-drift",
    )
    assert "SIGNIFICANT_DRIFT" in drift_res.stdout
    assert "triggering automated retraining" in drift_res.stdout

    updated_models = registry.list_models()
    for s_id in registered_ids:
        assert len(updated_models[s_id]["versions"]) == 2
