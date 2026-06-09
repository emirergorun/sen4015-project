"""
log_processor.py
----------------
Log Processing and Feature Engineering Module

Transforms raw :class:`LogEntry` objects (produced by any
``DatabaseLogReader`` subclass) into a normalised Pandas DataFrame
ready for machine-learning consumption.

Steps performed by :class:`LogProcessor`:
    1. Convert entries to a raw DataFrame.
    2. Clean nulls, coerce numeric types, sort by timestamp.
    3. Engineer structural, statistical, and temporal features.

Usage example::

    from log_reader import PostgresLogReader
    from log_processor import LogProcessor

    entries  = PostgresLogReader().read_logs()
    proc     = LogProcessor(window_size=60)
    df       = proc.process(entries)
    features = proc.get_feature_columns()
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from log_reader import LogEntry


class LogProcessor:
    """Clean and engineer features from database log entries.

    Converts a list of :class:`LogEntry` objects into a Pandas DataFrame
    with normalised numeric features suitable for unsupervised anomaly
    detection.  All feature logic is encapsulated here so that
    :class:`AnomalyDetector` remains agnostic about the raw log schema.

    Feature groups produced:
        - **Performance metrics**: ``duration_ms``, ``scan_cost``,
          ``rows_examined`` (raw and log-scaled variants).
        - **Query structure**: ``query_type_code``, ``query_length``,
          ``join_count``, ``subquery_count``, ``has_wildcard``.
        - **Temporal / rate**: ``hour_of_day``, ``requests_per_minute``.

    Attributes:
        window_size: Time window in seconds for rolling rate computation.
    """

    # Maps first SQL keyword → integer code for categorical encoding
    _QUERY_TYPE_MAP: Dict[str, int] = {
        "SELECT": 0,
        "INSERT": 1,
        "UPDATE": 2,
        "DELETE": 3,
        "CREATE": 4,
        "DROP":   5,
        "OTHER":  6,
    }

    def __init__(self, window_size: int = 60) -> None:
        """Initialise the processor.

        Args:
            window_size: Seconds used for the rolling request-rate window.
        """
        self.window_size: int = window_size
        self._df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, entries: List[LogEntry]) -> pd.DataFrame:
        """Run the full processing pipeline on *entries*.

        Sequentially executes conversion → cleaning → feature engineering
        and caches the result in ``self._df``.

        Args:
            entries: Non-empty list of :class:`LogEntry` objects from any
                     ``DatabaseLogReader`` subclass.

        Returns:
            Feature-enriched Pandas DataFrame ready for ML.

        Raises:
            ValueError: When *entries* is empty.
        """
        if not entries:
            raise ValueError("Cannot process an empty list of log entries.")

        df = self._to_dataframe(entries)
        df = self._clean(df)
        df = self._engineer_features(df)
        self._df = df
        return df

    def get_feature_columns(self) -> List[str]:
        """Return the ordered list of ML feature column names.

        This list must be passed to :class:`AnomalyDetector` so the model
        trains on exactly the same columns used for inference.

        Returns:
            List of column name strings.
        """
        return [
            "duration_ms",
            "scan_cost",
            "rows_examined",
            "query_type_code",
            "query_length",
            "join_count",
            "subquery_count",
            "has_wildcard",
            "hour_of_day",
            "requests_per_minute",
            "log_duration",
            "log_scan_cost",
            "log_rows_examined",
        ]

    @property
    def dataframe(self) -> Optional[pd.DataFrame]:
        """The most recently processed DataFrame, or ``None`` if not run yet."""
        return self._df

    # ------------------------------------------------------------------
    # Private pipeline stages
    # ------------------------------------------------------------------

    def _to_dataframe(self, entries: List[LogEntry]) -> pd.DataFrame:
        """Serialise :class:`LogEntry` objects to a raw DataFrame.

        Args:
            entries: Parsed log entries from a reader.

        Returns:
            Raw DataFrame with one row per log entry.
        """
        return pd.DataFrame([
            {
                "timestamp":     e.timestamp,
                "ip_address":    e.ip_address,
                "query":         e.query,
                "duration_ms":   e.duration_ms,
                "scan_cost":     e.scan_cost,
                "db_type":       e.db_type,
                "user":          e.user,
                "rows_examined": e.rows_examined,
            }
            for e in entries
        ])

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop nulls, coerce types, and sort by timestamp.

        Args:
            df: Raw DataFrame from :meth:`_to_dataframe`.

        Returns:
            Cleaned DataFrame sorted chronologically.
        """
        df = df.dropna(subset=["timestamp", "query", "duration_ms"]).copy()
        df["timestamp"]     = pd.to_datetime(df["timestamp"])
        df["duration_ms"]   = pd.to_numeric(df["duration_ms"],   errors="coerce").fillna(0.0)
        df["scan_cost"]     = pd.to_numeric(df["scan_cost"],     errors="coerce").fillna(0.0)
        df["rows_examined"] = pd.to_numeric(df["rows_examined"], errors="coerce").fillna(0).astype(int)
        return df.sort_values("timestamp").reset_index(drop=True)

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive ML features from the cleaned DataFrame.

        Features added
        ~~~~~~~~~~~~~~
        ``query_type_code``
            Integer encoding of the leading SQL keyword (SELECT=0, …).
        ``query_length``
            Character count of the SQL text — longer queries tend to be
            more complex and more likely to trigger full scans.
        ``join_count``
            Number of JOIN clauses; a proxy for query complexity.
        ``subquery_count``
            Additional SELECT keywords beyond the first; detects correlated
            subqueries that execute once per outer row.
        ``has_wildcard``
            1 if the query uses ``SELECT *``; 0 otherwise.
            Wildcard selects fetch all columns, raising I/O cost.
        ``hour_of_day``
            Hour extracted from the timestamp (0–23).  Anomalies arriving
            outside business hours may indicate unauthorised access.
        ``requests_per_minute``
            Inverse of the inter-arrival time between consecutive log
            entries, capped at 1000 to suppress outliers caused by
            log-file gaps.
        ``log_duration`` / ``log_scan_cost`` / ``log_rows_examined``
            Natural-log (log1p) transforms of skewed metrics to reduce
            the influence of extreme values on distance-based models.

        Args:
            df: Cleaned DataFrame.

        Returns:
            DataFrame with all engineered feature columns appended.
        """
        q_upper = df["query"].str.upper()

        df["query_type_code"]   = q_upper.apply(self._encode_query_type)
        df["query_length"]      = df["query"].str.len()
        df["join_count"]        = q_upper.str.count(r'\bJOIN\b')
        df["subquery_count"]    = (q_upper.str.count(r'\bSELECT\b') - 1).clip(lower=0)
        df["has_wildcard"]      = q_upper.str.contains(r'SELECT\s+\*', regex=True).astype(int)
        df["hour_of_day"]       = df["timestamp"].dt.hour

        # Rolling request rate: time between consecutive entries
        time_diff_s = df["timestamp"].diff().dt.total_seconds().fillna(1.0).clip(lower=0.001)
        df["requests_per_minute"] = (60.0 / time_diff_s).clip(upper=1000.0)

        # Log-scaled variants of heavy-tailed performance metrics
        df["log_duration"]      = np.log1p(df["duration_ms"])
        df["log_scan_cost"]     = np.log1p(df["scan_cost"])
        df["log_rows_examined"] = np.log1p(df["rows_examined"])

        return df

    def _encode_query_type(self, query: str) -> int:
        """Map the leading SQL keyword to an integer code.

        Args:
            query: Uppercase SQL query string.

        Returns:
            Integer code from :attr:`_QUERY_TYPE_MAP`; 6 for unknown types.
        """
        for keyword, code in self._QUERY_TYPE_MAP.items():
            if keyword == "OTHER":
                continue
            if query.strip().startswith(keyword):
                return code
        return self._QUERY_TYPE_MAP["OTHER"]
