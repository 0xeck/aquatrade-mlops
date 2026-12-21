"""Regression tests for Phase 1 critical bug fixes (P0, P1, P2)."""

import logging
import os
from datetime import date
from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import AppConfig
from src.domain.models import ForecastPoint, ForecastResult, ModelEvaluation
from src.infrastructure.db.duckdb_client import DuckDBClient
from src.infrastructure.repositories.trade_repository import DuckDBTradeRepository
from src.mlops.registry import ModelRegistry
from src.mlops.storage import write_joblib
from src.use_cases.etl_pipeline import ETLService
from src.use_cases.forecast_service import FeatureEngineer, ForecastService
from src.use_cases.pipeline_orchestrator import AquaTradePipeline


def _build_double_count_facts() -> pd.DataFrame:
    """Fact dataset with World, Unknown, and country rows to expose ~2x double-counting."""
    return pd.DataFrame(
        [
            # Commodity A: Canada=100, Norway=50, World=150 (aggregate), Unknown=999
            {
                "date": pd.Timestamp("2020-01-01"),
                "GEOGRAPHY_CODE": 1,
                "GEOGRAPHY_DESC": "World",
                "HS_CODE": 302110000.0,
                "COMMODITY_DESC": "Salmon",
                "import_qty": 15.0,
                "import_vlu": 150.0,
                "export_qty": 30.0,
                "export_vlu": 300.0,
                "import_unit_price": 10.0,
                "export_unit_price": 10.0,
                "trade_balance_vlu": 150.0,
                "trade_balance_qty": 15.0,
            },
            {
                "date": pd.Timestamp("2020-01-01"),
                "GEOGRAPHY_CODE": 9999,
                "GEOGRAPHY_DESC": "Unknown",
                "HS_CODE": 302110000.0,
                "COMMODITY_DESC": "Salmon",
                "import_qty": 99.0,
                "import_vlu": 999.0,
                "export_qty": 99.0,
                "export_vlu": 999.0,
                "import_unit_price": 10.09,
                "export_unit_price": 10.09,
                "trade_balance_vlu": 0.0,
                "trade_balance_qty": 0.0,
            },
            {
                "date": pd.Timestamp("2020-01-01"),
                "GEOGRAPHY_CODE": 1220,
                "GEOGRAPHY_DESC": "Canada",
                "HS_CODE": 302110000.0,
                "COMMODITY_DESC": "Salmon",
                "import_qty": 10.0,
                "import_vlu": 100.0,
                "export_qty": 20.0,
                "export_vlu": 200.0,
                "import_unit_price": 10.0,
                "export_unit_price": 10.0,
                "trade_balance_vlu": 100.0,
                "trade_balance_qty": 10.0,
            },
            {
                "date": pd.Timestamp("2020-01-01"),
                "GEOGRAPHY_CODE": 4039,
                "GEOGRAPHY_DESC": "Norway",
                "HS_CODE": 302110000.0,
                "COMMODITY_DESC": "Salmon",
                "import_qty": 5.0,
                "import_vlu": 50.0,
                "export_qty": 10.0,
                "export_vlu": 100.0,
                "import_unit_price": 10.0,
                "export_unit_price": 10.0,
                "trade_balance_vlu": 50.0,
                "trade_balance_qty": 5.0,
            },
            # Commodity B: Trout has huge World row (10000) but small country row (10)
            {
                "date": pd.Timestamp("2020-01-01"),
                "GEOGRAPHY_CODE": 1,
                "GEOGRAPHY_DESC": "World",
                "HS_CODE": 302110001.0,
                "COMMODITY_DESC": "Trout",
                "import_qty": 500.0,
                "import_vlu": 10000.0,
                "export_qty": 500.0,
                "export_vlu": 10000.0,
                "import_unit_price": 20.0,
                "export_unit_price": 20.0,
                "trade_balance_vlu": 0.0,
                "trade_balance_qty": 0.0,
            },
            {
                "date": pd.Timestamp("2020-01-01"),
                "GEOGRAPHY_CODE": 1220,
                "GEOGRAPHY_DESC": "Canada",
                "HS_CODE": 302110001.0,
                "COMMODITY_DESC": "Trout",
                "import_qty": 1.0,
                "import_vlu": 10.0,
                "export_qty": 1.0,
                "export_vlu": 10.0,
                "import_unit_price": 10.0,
                "export_unit_price": 10.0,
                "trade_balance_vlu": 0.0,
                "trade_balance_qty": 0.0,
            },
        ]
    )


def test_p0_aggregate_geographies_excluded_from_aggregates_but_preserved_in_series(temp_dir):
    client = DuckDBClient(temp_dir / "dedup.duckdb")
    repo = DuckDBTradeRepository(client)
    repo.save_facts(_build_double_count_facts())

    # 1. Summary stats exclude World & Unknown
    stats = repo.get_summary_stats()
    assert stats["total_records"] == 3  # Canada/Salmon, Norway/Salmon, Canada/Trout
    assert stats["total_geographies"] == 2  # Canada, Norway
    assert stats["total_import_usd"] == pytest.approx(160.0)
    assert stats["total_export_usd"] == pytest.approx(310.0)

    # 2. Top commodities rank by country-level totals (Salmon=450 > Trout=20), NOT inflated World row
    top = repo.get_top_commodities(n=2)
    assert top == ["Salmon", "Trout"]

    # 3. Monthly commodity summary view excludes World & Unknown
    summary_df = client.execute_query(
        "SELECT * FROM v_monthly_commodity_summary ORDER BY commodity_desc ASC"
    )
    salmon_row = summary_df[summary_df["commodity_desc"] == "Salmon"].iloc[0]
    assert salmon_row["total_import_vlu"] == pytest.approx(150.0)
    assert salmon_row["total_export_vlu"] == pytest.approx(300.0)
    trout_row = summary_df[summary_df["commodity_desc"] == "Trout"].iloc[0]
    assert trout_row["total_import_vlu"] == pytest.approx(10.0)
    assert trout_row["total_export_vlu"] == pytest.approx(10.0)

    # 4. Explicit 'World' and country-level series queries remain intact
    world_ts = repo.get_time_series("Salmon", geography_desc="World", metric="export_vlu")
    assert len(world_ts) == 1
    assert world_ts["value"].iloc[0] == pytest.approx(300.0)

    canada_ts = repo.get_time_series("Salmon", geography_desc="Canada", metric="export_vlu")
    assert len(canada_ts) == 1
    assert canada_ts["value"].iloc[0] == pytest.approx(200.0)


def test_p0_drift_check_excludes_world_and_unknown(temp_dir):
    dates = pd.date_range("2020-01-01", periods=48, freq="MS")
    rows = []
    for idx, dt in enumerate(dates):
        # Stable country-level distribution across both rolling 24m windows
        rows.append(
            {
                "date": dt,
                "GEOGRAPHY_DESC": "Canada",
                "import_qty": 100.0 + (idx % 6),
                "import_vlu": 500.0 + (idx % 6) * 10.0,
                "export_qty": 80.0 + (idx % 6),
                "export_vlu": 400.0 + (idx % 6) * 10.0,
                "import_unit_price": 5.0,
                "export_unit_price": 5.0,
            }
        )
        # Massive shift ONLY in 'World' and 'Unknown' aggregate rows in the recent 24 months
        world_mult = 1.0 if idx < 24 else 1000.0
        for agg_geo in ("World", "Unknown"):
            rows.append(
                {
                    "date": dt,
                    "GEOGRAPHY_DESC": agg_geo,
                    "import_qty": 100.0 * world_mult,
                    "import_vlu": 500.0 * world_mult,
                    "export_qty": 80.0 * world_mult,
                    "export_vlu": 400.0 * world_mult,
                    "import_unit_price": 5.0,
                    "export_unit_price": 5.0,
                }
            )

    df = pd.DataFrame(rows)
    pipeline = AquaTradePipeline(AppConfig(base_dir=temp_dir))
    report = pipeline.run_drift_check(df)
    assert report.overall_status == "STABLE"
    assert report.baseline_rows == 24
    assert report.target_rows == 24
    for metric in report.metrics:
        assert metric.psi_score == pytest.approx(0.0)


def test_p1_save_forecasts_is_idempotent_and_upgrades_legacy_table(temp_dir):
    client = DuckDBClient(temp_dir / "idempotent.duckdb")
    # Simulate legacy table without run_id column
    client.execute_statement(
        """
        CREATE TABLE fact_forecasts (
            series_id VARCHAR,
            commodity_desc VARCHAR,
            geography_desc VARCHAR,
            target_metric VARCHAR,
            champion_model VARCHAR,
            horizon_months INTEGER,
            forecast_date DATE,
            predicted_value DOUBLE,
            lower_bound DOUBLE,
            upper_bound DOUBLE,
            model_mae DOUBLE,
            model_mape DOUBLE,
            model_rmse DOUBLE,
            created_at TIMESTAMP
        );
        """
    )
    repo = DuckDBTradeRepository(client)

    eval_1 = ModelEvaluation("RidgeRegression", 5.0, 7.0, 0.05, 0.04, 0.9, 12)
    res_run1 = ForecastResult(
        series_id="Salmon__export_vlu__World",
        commodity_desc="Salmon",
        geography_desc="World",
        target_metric="export_vlu",
        champion_model="RidgeRegression",
        horizon_months=2,
        evaluation=eval_1,
        predictions=[
            ForecastPoint(date(2025, 1, 1), 1000.0, 900.0, 1100.0),
            ForecastPoint(date(2025, 2, 1), 1050.0, 920.0, 1180.0),
        ],
    )
    repo.save_forecasts([res_run1], run_id="run_001")

    # Save overlapping dates again with updated predictions and a new month
    res_run2 = ForecastResult(
        series_id="Salmon__export_vlu__World",
        commodity_desc="Salmon",
        geography_desc="World",
        target_metric="export_vlu",
        champion_model="GradientBoosting",
        horizon_months=2,
        evaluation=eval_1,
        predictions=[
            ForecastPoint(date(2025, 1, 1), 1200.0, 1100.0, 1300.0),
            ForecastPoint(date(2025, 2, 1), 1250.0, 1120.0, 1380.0),
            ForecastPoint(date(2025, 3, 1), 1300.0, 1150.0, 1450.0),
        ],
    )
    repo.save_forecasts([res_run2], run_id="run_002")
    # Repeat identical save a third time
    repo.save_forecasts([res_run2], run_id="run_003")

    df_fc = repo.get_forecasts(commodity_desc="Salmon")
    assert len(df_fc) == 3  # No duplicate (series_id, forecast_date) rows
    assert set(df_fc["run_id"].tolist()) == {"run_003"}
    assert df_fc.loc[df_fc["forecast_date"] == pd.Timestamp("2025-01-01"), "predicted_value"].iloc[
        0
    ] == pytest.approx(1200.0)


def test_p1_uncertainty_fallback_uses_sqrt_step_i():
    preds = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    lower, upper, method = ForecastService.compute_prediction_intervals(
        predictions=preds,
        confidence_level=0.95,
        calibration_residuals=None,
        fallback_rmse=50.0,
        fallback_mae=30.0,
    )
    assert method == "heuristic_sqrt_h"
    z = NormalDist().inv_cdf((1 + 0.95) / 2)
    base_sigma = max(50.0, 30.0 * 1.25, 0.1)

    for step_i in range(1, 5):
        expected_half = z * base_sigma * np.sqrt(step_i)
        assert upper[step_i - 1] == pytest.approx(1000.0 + expected_half)
        assert lower[step_i - 1] == pytest.approx(max(0.0, 1000.0 - expected_half))


def test_p2_anchor_date_and_residuals_persisted_and_align_trend(temp_dir, synthetic_time_series):
    forecaster = ForecastService(
        test_split_months=12,
        min_series_length=24,
        candidate_models=["LinearTrend"],
    )
    result, model_obj = forecaster.run_tournament(
        time_series_df=synthetic_time_series,
        series_id="Test__export_vlu__World",
        commodity_desc="Test",
        target_metric="export_vlu",
        horizon_months=6,
    )
    assert result.anchor_date == "2010-01-01"
    assert len(result.calibration_residuals) == 12
    assert len(result.calibration_steps) == 12

    registry = ModelRegistry(temp_dir / "models")
    registry.register_model(
        model_object=model_obj,
        series_id=result.series_id,
        commodity_desc=result.commodity_desc,
        target_metric=result.target_metric,
        champion_model_name=result.champion_model,
        metrics=result.evaluation.to_dict(),
        feature_columns=result.feature_columns,
        anchor_date=result.anchor_date,
        calibration_residuals=result.calibration_residuals,
        calibration_steps=result.calibration_steps,
    )
    loaded_model, meta = registry.load_model(result.series_id)
    assert meta["anchor_date"] == "2010-01-01"
    assert len(meta["calibration_residuals"]) == 12

    # Slicing to the last 18 months with anchor_date produces identical trend & predictions
    full_series = synthetic_time_series.set_index("date")["value"]
    recent_slice = full_series.tail(18)
    anchor_ts = pd.Timestamp(meta["anchor_date"])

    full_preds = ForecastService._recursive_forecast(
        loaded_model, full_series, 6, anchor_date=anchor_ts
    )
    slice_preds = ForecastService._recursive_forecast(
        loaded_model, recent_slice, 6, anchor_date=anchor_ts
    )
    np.testing.assert_allclose(slice_preds, full_preds, rtol=1e-10, atol=1e-10)

    # Without anchor_date, the recent slice trend starts at 0 instead of 30
    feats_with_anchor = FeatureEngineer.create_features(recent_slice, anchor_date=anchor_ts)
    assert feats_with_anchor["trend"].iloc[0] == 30


def test_p2_atomic_joblib_dump_cleans_up_temp_files(tmp_path: Path, monkeypatch):
    target = tmp_path / "artifact.joblib"
    replace_calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replace_calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    write_joblib(target, {"ok": 123})

    assert target.exists()
    assert len(replace_calls) == 1
    assert replace_calls[0][0].parent == tmp_path
    assert replace_calls[0][1] == target
    assert list(tmp_path.glob(".tmp_*.joblib")) == []

    # Failed serialization must not leave target or temp files behind
    failing_target = tmp_path / "broken.joblib"

    def fail_dump(obj, filename):
        Path(filename).write_bytes(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(joblib, "dump", fail_dump)
    with pytest.raises(RuntimeError, match="disk full"):
        write_joblib(failing_target, {"bad": True})

    assert not failing_target.exists()
    assert list(tmp_path.glob(".tmp_*.joblib")) == []


def test_p2_etl_logs_warning_for_dropped_invalid_dates(sample_raw_df, caplog):
    corrupt_df = sample_raw_df.copy()
    corrupt_df.loc[0, "TIMEPERIOD_ID"] = 99
    corrupt_df["YEAR_ID"] = corrupt_df["YEAR_ID"].astype(object)
    corrupt_df.loc[1, "YEAR_ID"] = "invalid"

    etl = ETLService()
    with caplog.at_level(logging.WARNING):
        etl.transform(corrupt_df)

    assert etl.last_dropped_invalid_dates == 2
    assert any("Dropped 2 raw trade record(s)" in rec.message for rec in caplog.records)


def test_p2_custom_fact_table_views_do_not_clobber_default_views(temp_dir):
    client = DuckDBClient(temp_dir / "multi_fact.duckdb")
    default_repo = DuckDBTradeRepository(client)
    custom_repo = DuckDBTradeRepository(
        client,
        fact_table_name="alt_fact_trade",
        dim_commodity_table_name="alt_dim_commodity",
        dim_geography_table_name="alt_dim_geography",
        fact_forecast_table_name="alt_fact_forecasts",
    )

    facts_default = _build_double_count_facts()
    facts_custom = facts_default.copy()
    facts_custom["export_vlu"] = facts_custom["export_vlu"] * 10.0

    default_repo.save_facts(facts_default)
    custom_repo.save_facts(facts_custom)

    # Both sets of views coexist and reflect their own fact tables
    default_partners = default_repo.get_top_trading_partners(n=5)
    custom_partners = custom_repo.get_top_trading_partners(n=5)

    default_canada = default_partners[default_partners["geography_desc"] == "Canada"][
        "total_export_value"
    ].iloc[0]
    custom_canada = custom_partners[custom_partners["geography_desc"] == "Canada"][
        "total_export_value"
    ].iloc[0]

    assert default_canada == pytest.approx(210.0)
    assert custom_canada == pytest.approx(2100.0)
    assert custom_repo.monthly_summary_view_name == "v_alt_fact_trade_monthly_commodity_summary"
    assert custom_repo.top_partners_view_name == "v_alt_fact_trade_top_trading_partners"
