"""ML-based time-series forecasting service with automated model selection and backtesting."""

import math
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statistics import NormalDist

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.domain.models import ForecastPoint, ModelEvaluation, ForecastResult
from src.domain.exceptions import InsufficientDataError, ModelTrainingError

BASELINE_MODELS: Tuple[str, ...] = ("Naive", "SeasonalNaive", "MovingAverage")
ML_MODELS: Tuple[str, ...] = (
    "LinearTrend",
    "RidgeRegression",
    "RandomForest",
    "GradientBoosting",
)
KNOWN_CANDIDATE_MODELS: Tuple[str, ...] = BASELINE_MODELS + ML_MODELS


class FeatureEngineer:
    """Creates lag, rolling, seasonal, and trend features for time-series forecasting."""

    DEFAULT_LAGS: Tuple[int, ...] = (1, 2, 3, 6, 12)
    DEFAULT_ROLLING_WINDOWS: Tuple[int, ...] = (3, 6, 12)

    @classmethod
    def get_feature_columns(
        cls,
        lags: Tuple[int, ...] = DEFAULT_LAGS,
        rolling_windows: Tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    ) -> List[str]:
        """Returns the exact ordered list of engineered model feature column names."""
        columns = ["trend", "month_sin", "month_cos", "quarter"]
        for lag in lags:
            columns.append(f"lag_{lag}")
        for w in rolling_windows:
            columns.extend(
                [
                    f"rolling_mean_{w}",
                    f"rolling_std_{w}",
                    f"rolling_min_{w}",
                    f"rolling_max_{w}",
                ]
            )
        return columns

    @staticmethod
    def create_features(
        series: pd.Series,
        lags: Tuple[int, ...] = DEFAULT_LAGS,
        rolling_windows: Tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
        anchor_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        df = pd.DataFrame({"target": series.values}, index=series.index)

        # Time Trend: month offset relative to anchor_date (defaults to series start)
        if anchor_date is not None:
            anchor = pd.Timestamp(anchor_date)
            df["trend"] = (df.index.year - anchor.year) * 12 + (df.index.month - anchor.month)
        else:
            df["trend"] = np.arange(len(df))

        # Calendar / Cyclical Seasonality
        months = df.index.month
        df["month_sin"] = np.sin(2 * np.pi * months / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * months / 12.0)
        df["quarter"] = df.index.quarter

        # Lag Features
        for lag in lags:
            df[f"lag_{lag}"] = df["target"].shift(lag)

        # Rolling Window Statistics
        for w in rolling_windows:
            df[f"rolling_mean_{w}"] = df["target"].shift(1).rolling(window=w, min_periods=1).mean()
            df[f"rolling_std_{w}"] = (
                df["target"].shift(1).rolling(window=w, min_periods=1).std().fillna(0)
            )
            df[f"rolling_min_{w}"] = df["target"].shift(1).rolling(window=w, min_periods=1).min()
            df[f"rolling_max_{w}"] = df["target"].shift(1).rolling(window=w, min_periods=1).max()

        return df


class ForecastService:
    """Manages model training, tournament evaluation, backtesting, and recursive inference."""

    def __init__(
        self,
        test_split_months: int = 24,
        min_series_length: int = 36,
        confidence_level: float = 0.95,
        candidate_models: Optional[List[str]] = None,
    ):
        if test_split_months < 1 or min_series_length < 1 or not 0 < confidence_level < 1:
            raise ValueError("Invalid evaluation configuration.")
        if candidate_models is not None:
            if not candidate_models:
                raise ValueError("candidate_models must be non-empty when specified.")
            unknown = [m for m in candidate_models if m not in KNOWN_CANDIDATE_MODELS]
            if unknown:
                raise ValueError(f"Unsupported candidate model(s): {unknown}")
            self.candidate_models: Optional[List[str]] = list(dict.fromkeys(candidate_models))
        else:
            self.candidate_models = None
        self.test_split_months = test_split_months
        self.min_series_length = min_series_length
        self.confidence_level = confidence_level

    def _get_candidate_models(self) -> Dict[str, Any]:
        """Returns initialized candidate ML forecasting estimators."""
        all_ml = {
            "LinearTrend": LinearRegression(),
            "RidgeRegression": make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=42)),
            "RandomForest": RandomForestRegressor(n_estimators=60, max_depth=6, random_state=42),
            "GradientBoosting": GradientBoostingRegressor(
                n_estimators=50, max_depth=4, random_state=42
            ),
        }
        if self.candidate_models is None:
            return all_ml
        return {name: all_ml[name] for name in self.candidate_models if name in all_ml}

    def _calculate_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str
    ) -> ModelEvaluation:
        """Calculates standard regression and percentage metrics."""
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        if y_true.shape != y_pred.shape or not y_true.size:
            raise ValueError("Metrics require matching nonempty arrays.")
        if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
            raise ValueError("Metrics require finite observations and predictions.")
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        denominator = float(np.abs(y_true).sum())
        # Undefined percentages are explicit NaN, never epsilon-adjusted scores.
        wape = float(np.abs(y_true - y_pred).sum() / denominator) if denominator else float("nan")
        nonzero = y_true != 0
        mape = (
            float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])))
            if nonzero.any()
            else float("nan")
        )
        r2 = (
            float(r2_score(y_true, y_pred))
            if len(y_true) > 1 and np.var(y_true) > 0
            else float("nan")
        )

        if not np.isfinite([mae, rmse]).all():
            raise ValueError(
                "Metric arithmetic overflowed; rescale target units before evaluation."
            )

        return ModelEvaluation(
            model_name=model_name,
            mae=mae,
            rmse=rmse,
            mape=mape,
            wape=wape,
            r2=r2,
            test_samples=len(y_true),
        )

    def _forecast_baseline(
        self, train_series: pd.Series, horizon: int, strategy: str = "Naive"
    ) -> np.ndarray:
        """Generates baseline benchmark forecasts."""
        vals = train_series.values
        if len(vals) == 0:
            return np.zeros(horizon)

        if strategy == "Naive":
            return np.full(horizon, vals[-1])
        elif strategy == "SeasonalNaive":
            if len(vals) >= 12:
                last_12 = vals[-12:]
                reps = int(np.ceil(horizon / 12.0))
                return np.tile(last_12, reps)[:horizon]
            return np.full(horizon, vals[-1])
        elif strategy == "MovingAverage":
            k = min(6, len(vals))
            return np.full(horizon, float(np.mean(vals[-k:])))
        return np.full(horizon, vals[-1])

    @staticmethod
    def _fit(estimator, history, anchor_date: Optional[pd.Timestamp] = None):
        resolved_anchor = pd.Timestamp(anchor_date) if anchor_date is not None else history.index[0]
        features = FeatureEngineer.create_features(history, anchor_date=resolved_anchor).dropna()
        model = clone(estimator)
        model.fit(features.drop(columns="target"), features["target"])
        return model

    @staticmethod
    def _recursive_forecast(model, history, horizon, anchor_date: Optional[pd.Timestamp] = None):
        resolved_anchor = pd.Timestamp(anchor_date) if anchor_date is not None else history.index[0]
        extended = history.copy()
        predictions = []
        for _ in range(horizon):
            extended.loc[extended.index[-1] + pd.offsets.MonthBegin(1)] = np.nan
            features = (
                FeatureEngineer.create_features(extended, anchor_date=resolved_anchor)
                .drop(columns="target")
                .iloc[-1:]
            )
            value = float(model.predict(features)[0])
            if not np.isfinite(value):
                raise ValueError("Model produced a nonfinite forecast.")
            value = max(0.0, value)
            extended.iloc[-1] = value
            predictions.append(value)
        return np.asarray(predictions)

    @staticmethod
    def compute_prediction_intervals(
        predictions: np.ndarray,
        confidence_level: float = 0.95,
        calibration_residuals: Optional[List[float]] = None,
        calibration_steps: Optional[List[int]] = None,
        fallback_rmse: Optional[float] = None,
        fallback_mae: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Computes split-conformal prediction intervals with clean fallback to z * sigma * sqrt(h)."""
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be strictly between 0 and 1.")

        preds = np.asarray(predictions, dtype=float)
        horizon = len(preds)
        if horizon == 0:
            return np.array([], dtype=float), np.array([], dtype=float), "empty"

        future_steps = np.arange(1, horizon + 1, dtype=float)

        if calibration_residuals is not None and len(calibration_residuals) > 0:
            raw_res = np.asarray(calibration_residuals, dtype=float)
            finite_mask = np.isfinite(raw_res)
            abs_res = np.abs(raw_res[finite_mask])
            n = len(abs_res)
            if n >= 1:
                q_level = min(1.0, math.ceil((n + 1) * confidence_level) / n)
                use_step_norm = False
                if calibration_steps is not None and len(calibration_steps) == len(raw_res):
                    steps_arr = np.asarray(calibration_steps, dtype=float)[finite_mask]
                    if np.isfinite(steps_arr).all() and (steps_arr >= 1).all():
                        use_step_norm = True
                        normalized_scores = abs_res / np.sqrt(steps_arr)
                        q_score = float(np.quantile(normalized_scores, q_level, method="higher"))
                        half_widths = q_score * np.sqrt(future_steps)
                if not use_step_norm:
                    q_hat = float(np.quantile(abs_res, q_level, method="higher"))
                    half_widths = np.full(horizon, q_hat, dtype=float)

                lower = np.maximum(0.0, preds - half_widths)
                upper = np.maximum(0.0, preds + half_widths)
                return lower, upper, "split_conformal"

        # Parametric random-walk fallback when calibration residuals are unavailable
        z = NormalDist().inv_cdf((1 + confidence_level) / 2)
        rmse_val = (
            float(fallback_rmse)
            if fallback_rmse is not None and np.isfinite(fallback_rmse)
            else 0.0
        )
        mae_val = (
            float(fallback_mae) if fallback_mae is not None and np.isfinite(fallback_mae) else 0.0
        )
        base_sigma = max(rmse_val, mae_val * 1.25, 0.1)
        half_widths = z * base_sigma * np.sqrt(future_steps)
        lower = np.maximum(0.0, preds - half_widths)
        upper = np.maximum(0.0, preds + half_widths)
        return lower, upper, "heuristic_sqrt_h"

    @staticmethod
    def _validate_monthly_series(time_series_df: pd.DataFrame) -> pd.Series:
        """Validates a monthly DataFrame and returns a clean float target Series indexed by date."""
        ts = time_series_df.copy()
        ts["date"] = pd.to_datetime(ts["date"], errors="raise")
        if ts["date"].isna().any() or not ts["date"].dt.is_month_start.all():
            raise ValueError("Dates must be valid month starts.")
        ts = ts.sort_values("date").set_index("date")
        target_series = ts["value"].astype(float)
        expected = pd.date_range(ts.index.min(), ts.index.max(), freq="MS") if len(ts) else []
        if ts.index.has_duplicates or not ts.index.equals(pd.DatetimeIndex(expected)):
            raise ValueError(
                "Series must have unique, consecutive monthly observations; missing months are not zeros."
            )
        if not np.isfinite(target_series).all() or (target_series < 0).any():
            raise ValueError(
                "Targets must be finite and nonnegative; missing values require an explicit data policy."
            )
        return target_series

    def predict_with_model(
        self,
        model_object: Any,
        model_metadata: Dict[str, Any],
        time_series_df: pd.DataFrame,
        horizon_months: int = 12,
    ) -> ForecastResult:
        """Generates multi-step forecasts using a loaded model artifact and persisted metadata."""
        if not isinstance(horizon_months, int) or horizon_months < 1:
            raise ValueError("horizon_months must be a positive integer.")

        target_series = self._validate_monthly_series(time_series_df)
        is_baseline = isinstance(model_object, dict) and model_object.get("type") == "baseline"
        min_required = 1 if is_baseline else max(FeatureEngineer.DEFAULT_LAGS)
        if len(target_series) < min_required:
            raise InsufficientDataError(
                f"Inference requires at least {min_required} consecutive monthly observations; "
                f"received {len(target_series)}."
            )

        series_id = str(model_metadata.get("series_id", "unknown"))
        commodity_desc = str(model_metadata.get("commodity_desc", "unknown"))
        target_metric = str(model_metadata.get("target_metric", "unknown"))
        parts = series_id.split("__")
        inferred_geo = parts[2] if len(parts) >= 3 else "World"
        geography_desc = str(model_metadata.get("geography_desc") or inferred_geo)
        champion_name = str(model_metadata.get("champion_model_name", "unknown"))

        anchor_raw = model_metadata.get("anchor_date")
        anchor_ts = pd.Timestamp(anchor_raw) if anchor_raw else target_series.index[0]
        anchor_iso = anchor_ts.date().isoformat()

        future_dates = pd.date_range(
            target_series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon_months, freq="MS"
        ).date

        if is_baseline:
            strategy = str(model_object.get("strategy", champion_name))
            future_preds = self._forecast_baseline(target_series, horizon_months, strategy)
            feature_columns = list(model_metadata.get("feature_columns") or ["target"])
        else:
            future_preds = self._recursive_forecast(
                model_object, target_series, horizon_months, anchor_date=anchor_ts
            )
            feature_columns = list(
                model_metadata.get("feature_columns") or FeatureEngineer.get_feature_columns()
            )

        metrics = model_metadata.get("metrics") or {}

        def _metric_float(key: str, default: float = float("nan")) -> float:
            val = metrics.get(key)
            return float(val) if val is not None else default

        evaluation = ModelEvaluation(
            model_name=champion_name,
            mae=_metric_float("mae"),
            rmse=_metric_float("rmse"),
            mape=_metric_float("mape"),
            wape=_metric_float("wape"),
            r2=_metric_float("r2"),
            test_samples=int(metrics.get("test_samples") or 0),
        )

        calibration_residuals = model_metadata.get("calibration_residuals")
        calibration_steps = model_metadata.get("calibration_steps")
        conf_level = model_metadata.get("confidence_level")
        resolved_conf = float(conf_level) if conf_level is not None else self.confidence_level

        lower_bounds, upper_bounds, interval_method = self.compute_prediction_intervals(
            predictions=future_preds,
            confidence_level=resolved_conf,
            calibration_residuals=calibration_residuals,
            calibration_steps=calibration_steps,
            fallback_rmse=metrics.get("rmse"),
            fallback_mae=metrics.get("mae"),
        )

        forecast_points = [
            ForecastPoint(
                date=f_date,
                predicted_value=round(float(f_val), 2),
                lower_bound=round(float(low), 2),
                upper_bound=round(float(high), 2),
            )
            for f_date, f_val, low, high in zip(
                future_dates, future_preds, lower_bounds, upper_bounds
            )
        ]

        uncertainty_label = (
            "split-conformal calibrated intervals from walk-forward residuals"
            if interval_method == "split_conformal"
            else "uncalibrated heuristic bands (z * sigma * sqrt(h))"
        )

        return ForecastResult(
            series_id=series_id,
            commodity_desc=commodity_desc,
            geography_desc=geography_desc,
            target_metric=target_metric,
            champion_model=champion_name,
            horizon_months=horizon_months,
            evaluation=evaluation,
            predictions=forecast_points,
            evaluation_protocol={
                "mode": "batch_inference",
                "model_version": model_metadata.get("version"),
                "anchor_date": anchor_iso,
                "confidence_level": resolved_conf,
                "uncertainty": uncertainty_label,
                "interval_method": interval_method,
            },
            feature_columns=feature_columns,
            anchor_date=anchor_iso,
            calibration_residuals=list(calibration_residuals) if calibration_residuals else [],
            calibration_steps=list(calibration_steps) if calibration_steps else [],
        )

    def run_tournament(
        self,
        time_series_df: pd.DataFrame,
        series_id: str,
        commodity_desc: str,
        target_metric: str,
        horizon_months: int = 12,
        geography_desc: str = "World",
    ) -> Tuple[ForecastResult, Any]:
        """Conducts a model tournament over backtest split and generates future forecasts."""
        if not isinstance(horizon_months, int) or horizon_months < 1:
            raise ValueError("horizon_months must be a positive integer.")
        if self.test_split_months < horizon_months:
            raise InsufficientDataError(
                "Evaluation window must contain at least one full forecast horizon."
            )
        target_series = self._validate_monthly_series(time_series_df)
        if len(target_series) < self.min_series_length:
            raise InsufficientDataError(
                f"Series '{series_id}' has {len(target_series)} points, minimum is {self.min_series_length}."
            )
        # Right-aligned, nonoverlapping full horizons; never shorten the requested horizon.
        blocks = min(
            self.test_split_months // horizon_months, (len(target_series) - 12) // horizon_months
        )
        if blocks < 1:
            raise InsufficientDataError(
                "Need at least 12 training months and one full evaluation horizon."
            )
        origins = list(
            range(len(target_series) - blocks * horizon_months, len(target_series), horizon_months)
        )
        candidate_models = self._get_candidate_models()
        ml_allowed = origins[0] - 12 > 10
        if self.candidate_models is None:
            baselines = list(BASELINE_MODELS)
            names = baselines + (list(candidate_models) if ml_allowed else [])
        else:
            baselines = [name for name in self.candidate_models if name in BASELINE_MODELS]
            names = [
                name
                for name in self.candidate_models
                if name in baselines or (ml_allowed and name in candidate_models)
            ]
        if not names:
            raise InsufficientDataError(
                "No configured candidate models are eligible for the available training history."
            )
        anchor_ts = target_series.index[0]
        anchor_date_iso = anchor_ts.date().isoformat()
        actuals = np.concatenate(
            [target_series.iloc[o : o + horizon_months].values for o in origins]
        )
        candidate_evals = []
        candidate_predictions: Dict[str, np.ndarray] = {}
        for name in names:
            predictions = []
            for origin in origins:
                history = target_series.iloc[:origin]
                try:
                    if name in baselines:
                        pred = self._forecast_baseline(history, horizon_months, name)
                    else:
                        model = self._fit(candidate_models[name], history, anchor_date=anchor_ts)
                        pred = self._recursive_forecast(
                            model, history, horizon_months, anchor_date=anchor_ts
                        )
                    predictions.extend(pred)
                except Exception as exc:
                    raise ModelTrainingError(
                        f"Candidate {name} failed at origin {history.index[-1]}."
                    ) from exc
            preds_array = np.asarray(predictions, dtype=float)
            candidate_predictions[name] = preds_array
            candidate_evals.append(self._calculate_metrics(actuals, preds_array, name))
        # WAPE and MAE give identical rankings within a series; MAE also handles all-zero targets.
        candidate_evals.sort(key=lambda evaluation: evaluation.mae)
        champion_eval = candidate_evals[0]
        champion_name = champion_eval.model_name
        champion_backtest_preds = candidate_predictions[champion_name]
        calibration_residuals = [float(r) for r in (actuals - champion_backtest_preds)]
        calibration_steps = [int((i % horizon_months) + 1) for i in range(len(actuals))]

        future_dates = pd.date_range(
            target_series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon_months, freq="MS"
        ).date
        if champion_name in baselines:
            future_preds = self._forecast_baseline(target_series, horizon_months, champion_name)
            champion_model_obj = {"type": "baseline", "strategy": champion_name}
            feature_columns = ["target"]
        else:
            champion_model_obj = self._fit(
                candidate_models[champion_name], target_series, anchor_date=anchor_ts
            )
            future_preds = self._recursive_forecast(
                champion_model_obj, target_series, horizon_months, anchor_date=anchor_ts
            )
            fitted_features = getattr(champion_model_obj, "feature_names_in_", None)
            feature_columns = (
                [str(col) for col in fitted_features]
                if fitted_features is not None
                else FeatureEngineer.get_feature_columns()
            )

        # Compute split-conformal intervals calibrated from walk-forward backtest residuals
        lower_bounds, upper_bounds, interval_method = self.compute_prediction_intervals(
            predictions=future_preds,
            confidence_level=self.confidence_level,
            calibration_residuals=calibration_residuals,
            calibration_steps=calibration_steps,
            fallback_rmse=champion_eval.rmse,
            fallback_mae=champion_eval.mae,
        )

        forecast_points = [
            ForecastPoint(
                date=f_date,
                predicted_value=round(float(f_val), 2),
                lower_bound=round(float(low), 2),
                upper_bound=round(float(high), 2),
            )
            for f_date, f_val, low, high in zip(
                future_dates, future_preds, lower_bounds, upper_bounds
            )
        ]

        uncertainty_label = (
            "split-conformal calibrated intervals from walk-forward residuals"
            if interval_method == "split_conformal"
            else "uncalibrated heuristic bands (z * sigma * sqrt(h))"
        )

        result = ForecastResult(
            series_id=series_id,
            commodity_desc=commodity_desc,
            geography_desc=geography_desc,
            target_metric=target_metric,
            champion_model=champion_name,
            horizon_months=horizon_months,
            evaluation=champion_eval,
            predictions=forecast_points,
            candidate_evaluations=candidate_evals,
            evaluation_protocol={
                "strategy": "expanding-window, nonoverlapping full horizons",
                "horizon_months": horizon_months,
                "origins": [target_series.index[o - 1].isoformat() for o in origins],
                "selection_metric": "MAE (same ranking as WAPE when defined)",
                "score_role": "selection validation, not independent test performance",
                "uncertainty": uncertainty_label,
                "interval_method": interval_method,
                "anchor_date": anchor_date_iso,
            },
            feature_columns=feature_columns,
            anchor_date=anchor_date_iso,
            calibration_residuals=calibration_residuals,
            calibration_steps=calibration_steps,
        )

        return result, champion_model_obj
