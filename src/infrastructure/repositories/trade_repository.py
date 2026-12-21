"""Repository pattern implementation for AquaTrade analytical data access."""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Optional, Dict, Any
import uuid
import pandas as pd

from src.domain.exceptions import RepositoryError
from src.infrastructure.db.duckdb_client import DuckDBClient
from src.domain.models import ForecastResult


class ITradeRepository(ABC):
    """Abstract interface defining trade data repository operations."""

    @abstractmethod
    def save_facts(self, df: pd.DataFrame) -> None:
        pass

    @abstractmethod
    def get_all_facts(self) -> pd.DataFrame:
        pass

    @abstractmethod
    def get_time_series(
        self, commodity_desc: str, geography_desc: str = "World", metric: str = "export_vlu"
    ) -> pd.DataFrame:
        pass

    @abstractmethod
    def get_top_commodities(self, n: int = 10) -> List[str]:
        pass

    @abstractmethod
    def get_top_trading_partners(self, n: int = 10) -> pd.DataFrame:
        pass

    @abstractmethod
    def save_forecasts(self, results: List[ForecastResult], run_id: Optional[str] = None) -> None:
        pass

    @abstractmethod
    def get_forecasts(self, commodity_desc: Optional[str] = None) -> pd.DataFrame:
        pass

    @abstractmethod
    def get_summary_stats(self) -> Dict[str, Any]:
        pass


class DuckDBTradeRepository(ITradeRepository):
    """DuckDB implementation of the Trade repository."""

    def __init__(
        self,
        db_client: DuckDBClient,
        fact_table_name: str = "fact_trade",
        dim_commodity_table_name: str = "dim_commodity",
        dim_geography_table_name: str = "dim_geography",
        fact_forecast_table_name: str = "fact_forecasts",
        monthly_summary_view_name: Optional[str] = None,
        top_partners_view_name: Optional[str] = None,
    ):
        self.client = db_client
        self.fact_table_name = DuckDBClient.validate_identifier(fact_table_name)
        self.dim_commodity_table_name = DuckDBClient.validate_identifier(dim_commodity_table_name)
        self.dim_geography_table_name = DuckDBClient.validate_identifier(dim_geography_table_name)
        self.fact_forecast_table_name = DuckDBClient.validate_identifier(fact_forecast_table_name)
        default_monthly_view, default_partners_view = DuckDBClient.default_view_names(
            self.fact_table_name
        )
        self.monthly_summary_view_name = DuckDBClient.validate_identifier(
            monthly_summary_view_name or default_monthly_view
        )
        self.top_partners_view_name = DuckDBClient.validate_identifier(
            top_partners_view_name or default_partners_view
        )

    def save_facts(self, df: pd.DataFrame) -> None:
        """Persists transformed fact data into the configured fact table."""
        self.client.save_dataframe(df, self.fact_table_name, mode="overwrite")
        self.client.initialize_star_schema(
            fact_table_name=self.fact_table_name,
            dim_commodity_table_name=self.dim_commodity_table_name,
            dim_geography_table_name=self.dim_geography_table_name,
            fact_forecast_table_name=self.fact_forecast_table_name,
            monthly_summary_view_name=self.monthly_summary_view_name,
            top_partners_view_name=self.top_partners_view_name,
        )

    def get_all_facts(self) -> pd.DataFrame:
        """Retrieves all rows from the configured fact table."""
        df = self.client.execute_query(f"SELECT * FROM {self.fact_table_name} ORDER BY date ASC;")
        if not df.empty and "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df

    def get_time_series(
        self, commodity_desc: str, geography_desc: str = "World", metric: str = "export_vlu"
    ) -> pd.DataFrame:
        """Retrieves a clean monthly time series for a specific commodity, geography, and metric."""
        allowed = {
            "import_qty",
            "import_vlu",
            "export_qty",
            "export_vlu",
            "import_unit_price",
            "export_unit_price",
            "trade_balance_vlu",
            "trade_balance_qty",
        }
        if metric not in allowed:
            raise ValueError(f"Unsupported metric: {metric}")
        query = f"""
            SELECT 
                date,
                {metric} AS value
            FROM {self.fact_table_name}
            WHERE COMMODITY_DESC = ?
              AND GEOGRAPHY_DESC = ?
              AND date IS NOT NULL
            ORDER BY date ASC;
        """
        df = self.client.execute_query(query, [commodity_desc, geography_desc])
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()
            # Ensure full monthly frequency (preserve missing observations for explicit validation)
            full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq="MS")
            df = df.reindex(full_idx)
            df.index.name = "date"
            df = df.reset_index()
        return df

    def get_top_commodities(self, n: int = 10) -> List[str]:
        """Returns top N commodities ranked by combined country-level trade value (excluding aggregates)."""
        query = f"""
            SELECT 
                COMMODITY_DESC,
                SUM(COALESCE(export_vlu, 0) + COALESCE(import_vlu, 0)) AS total_val
            FROM {self.fact_table_name}
            WHERE COMMODITY_DESC IS NOT NULL
              AND GEOGRAPHY_DESC NOT IN ('World', 'Unknown')
            GROUP BY COMMODITY_DESC
            ORDER BY total_val DESC, COMMODITY_DESC ASC
            LIMIT ?;
        """
        df = self.client.execute_query(query, [n])
        return df["COMMODITY_DESC"].tolist() if not df.empty else []

    def get_top_trading_partners(self, n: int = 10) -> pd.DataFrame:
        """Returns top N trading partner countries by trade volume in USD."""
        query = f"SELECT * FROM {self.top_partners_view_name} LIMIT ?;"
        return self.client.execute_query(query, [n])

    def save_forecasts(self, results: List[ForecastResult], run_id: Optional[str] = None) -> None:
        """Idempotently upserts generated forecasts by (series_id, forecast_date) with run_id."""
        resolved_run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        now = datetime.now()
        records = []
        for res in results:
            for pred in res.predictions:
                records.append(
                    {
                        "run_id": resolved_run_id,
                        "series_id": res.series_id,
                        "commodity_desc": res.commodity_desc,
                        "geography_desc": res.geography_desc,
                        "target_metric": res.target_metric,
                        "champion_model": res.champion_model,
                        "horizon_months": res.horizon_months,
                        "forecast_date": pred.date,
                        "predicted_value": float(pred.predicted_value),
                        "lower_bound": float(pred.lower_bound),
                        "upper_bound": float(pred.upper_bound),
                        "model_mae": float(res.evaluation.mae),
                        "model_mape": float(res.evaluation.mape),
                        "model_rmse": float(res.evaluation.rmse),
                        "created_at": now,
                    }
                )

        if not records:
            return

        df_forecast = pd.DataFrame(records).drop_duplicates(
            subset=["series_id", "forecast_date"], keep="last"
        )
        columns = [
            "run_id",
            "series_id",
            "commodity_desc",
            "geography_desc",
            "target_metric",
            "champion_model",
            "horizon_months",
            "forecast_date",
            "predicted_value",
            "lower_bound",
            "upper_bound",
            "model_mae",
            "model_mape",
            "model_rmse",
            "created_at",
        ]
        col_list = ", ".join(columns)
        table = self.fact_forecast_table_name

        with self.client.get_connection() as conn:
            try:
                conn.register("df_forecast", df_forecast)
                conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS {table} (
                        run_id VARCHAR,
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
                """)
                conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS run_id VARCHAR;")
                conn.execute("BEGIN TRANSACTION;")
                conn.execute(
                    f"""
                    DELETE FROM {table}
                    WHERE (series_id, CAST(forecast_date AS DATE)) IN (
                        SELECT series_id, CAST(forecast_date AS DATE) FROM df_forecast
                    );
                    """
                )
                conn.execute(
                    f"INSERT INTO {table} ({col_list}) SELECT {col_list} FROM df_forecast;"
                )
                conn.execute("COMMIT;")
            except Exception as e:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise RepositoryError(
                    f"Failed to upsert forecasts into table '{table}': {e}"
                ) from e

    def get_forecasts(self, commodity_desc: Optional[str] = None) -> pd.DataFrame:
        """Retrieves stored forecast predictions."""
        if commodity_desc:
            query = (
                f"SELECT * FROM {self.fact_forecast_table_name} "
                "WHERE commodity_desc = ? ORDER BY forecast_date ASC"
            )
            return self.client.execute_query(query, [commodity_desc])
        return self.client.execute_query(
            f"SELECT * FROM {self.fact_forecast_table_name} ORDER BY forecast_date ASC"
        )

    def get_summary_stats(self) -> Dict[str, Any]:
        """Calculates global summary figures from DuckDB excluding aggregate geography rows."""
        query = f"""
            SELECT
                COUNT(*) AS total_records,
                MIN(date) AS min_date,
                MAX(date) AS max_date,
                SUM(export_vlu) AS total_export_usd,
                SUM(import_vlu) AS total_import_usd,
                COUNT(DISTINCT COMMODITY_DESC) AS total_commodities,
                COUNT(DISTINCT GEOGRAPHY_DESC) AS total_geographies
            FROM {self.fact_table_name}
            WHERE GEOGRAPHY_DESC NOT IN ('World', 'Unknown');
        """
        df = self.client.execute_query(query)
        if not df.empty:
            row = df.iloc[0].to_dict()
            return row
        return {}
