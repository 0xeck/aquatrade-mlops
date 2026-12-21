"""AquaTrade MLOps - Main Execution Entrypoint and CLI."""

import argparse
from pathlib import Path

from src.config import config, AppConfig
from src.use_cases.pipeline_orchestrator import AquaTradePipeline
from src.mlops.registry import ModelRegistry
from src.mlops.tracker import ExperimentTracker


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(
        description="AquaTrade MLOps: End-to-end Aquaculture Trade Data & Forecasting System."
    )
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=[
            "all",
            "etl",
            "inspect",
            "forecast",
            "predict",
            "drift",
            "stats",
            "models",
            "runs",
        ],
        help="Pipeline step to execute (default: all / autopilot mode)",
    )
    parser.add_argument(
        "--top-n",
        type=positive_int,
        default=config.default_top_n_commodities,
        help="Number of top commodities to model and forecast (default: 5)",
    )
    parser.add_argument(
        "--horizon",
        type=positive_int,
        default=config.default_forecast_horizon,
        help="Forecasting horizon in months (default: 12)",
    )
    parser.add_argument(
        "--raw-path",
        type=str,
        default=str(config.raw_data_path),
        help="Path to raw CSV dataset",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=str(config.processed_db_path),
        help="Path to DuckDB database file",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(config.models_dir),
        help="Directory for registered model artifacts",
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=str(config.reports_dir),
        help="Directory for JSON forecast and prediction reports",
    )
    parser.add_argument(
        "--series-id",
        type=str,
        default=None,
        help="Optional registered series_id to target with --step predict",
    )
    parser.add_argument(
        "--drift-window",
        type=positive_int,
        default=config.drift_recent_window_months,
        help="Recent rolling window length in months for --step drift (default: 24)",
    )
    parser.add_argument(
        "--drift-reference-window",
        type=positive_int,
        default=config.drift_reference_window_months,
        help="Preceding reference window length in months for --step drift (default: 24)",
    )
    parser.add_argument(
        "--retrain-on-drift",
        action="store_true",
        help="Trigger automated retraining during --step drift if SIGNIFICANT_DRIFT is detected",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    custom_config = AppConfig(
        raw_data_path=Path(args.raw_path),
        processed_db_path=Path(args.db_path),
        models_dir=Path(args.models_dir),
        reports_dir=Path(args.reports_dir),
        default_forecast_horizon=args.horizon,
        default_top_n_commodities=args.top_n,
        drift_recent_window_months=args.drift_window,
        drift_reference_window_months=args.drift_reference_window,
    )
    custom_config.resolve_paths()

    pipeline = AquaTradePipeline(custom_config)

    if args.step == "all":
        pipeline.run_autopilot()

    elif args.step == "etl":
        df_transformed = pipeline.run_etl()
        pipeline.run_persistence(df_transformed)
        print(f"ETL completed successfully. Saved {len(df_transformed):,} rows into DuckDB.")

    elif args.step == "inspect":
        df_transformed = pipeline.run_etl()
        pipeline.run_inspection(df_transformed)

    elif args.step == "forecast":
        pipeline.run_forecasting(
            top_n=args.top_n,
            horizon_months=args.horizon,
        )

    elif args.step == "predict":
        target_series = [args.series_id] if args.series_id else None
        pipeline.run_prediction(
            series_ids=target_series,
            horizon_months=args.horizon,
        )

    elif args.step == "drift":
        pipeline.run_drift_check(
            recent_window_months=args.drift_window,
            reference_window_months=args.drift_reference_window,
            retrain_on_drift=args.retrain_on_drift,
        )

    elif args.step == "stats":
        stats = pipeline.repository.get_summary_stats()
        pipeline.reporter.print_summary_stats(stats)
        print("\nTop 5 Trading Partners (USD Volume):")
        partners = pipeline.repository.get_top_trading_partners(n=5)
        print(partners.to_string(index=False))

    elif args.step == "models":
        registry = ModelRegistry(custom_config.models_dir)
        models = registry.list_models()
        print("\n" + "=" * 60)
        print("[MODELS] REGISTERED ML MODELS")
        print("=" * 60)
        if not models:
            print("No models registered yet. Run 'python main.py --step forecast' first.")
        else:
            for s_id, data in models.items():
                print(f"Series: {s_id}")
                print(f" - Commodity: {data.get('commodity_desc')}")
                print(f" - Latest Version: {data.get('latest_version')}")
                ver_meta = data.get("versions", {}).get(data.get("latest_version"), {})
                print(f" - Champion Model: {ver_meta.get('champion_model_name')}")
                print(f" - Metrics: {ver_meta.get('metrics')}")
                print("-" * 60)

    elif args.step == "runs":
        tracker = ExperimentTracker(custom_config.experiments_dir)
        runs = tracker.get_runs()
        print("\n" + "=" * 60)
        print("[RUNS] EXPERIMENT RUNS HISTORY")
        print("=" * 60)
        if not runs:
            print("No experiment runs found.")
        else:
            for r in runs:
                print(
                    f"Run ID: {r.get('run_id')} | Status: {r.get('status')} | Start: {r.get('start_time')}"
                )
                print(f" - Experiment: {r.get('experiment_name')}")
                print(f" - Metrics: {r.get('metrics')}")
                print("-" * 60)


if __name__ == "__main__":
    main()
