"""
anomaly_detector.py
-------------------
Anomaly Detection Module

Detects anomalous database queries using the **Isolation Forest** algorithm
(Liu et al., 2008).  Isolation Forest builds an ensemble of random trees that
partition the feature space; anomalies are isolated closer to the root because
they occupy sparse, low-density regions and therefore require fewer splits.

The detector wraps sklearn's ``IsolationForest`` inside a ``Pipeline`` that
first applies ``StandardScaler``, ensuring features with different magnitudes
(milliseconds vs. row counts) are normalised before isolation.

Key design decisions
--------------------
- ``contamination=0.08`` assumes roughly 8 % of log entries are anomalous,
  consistent with reported rates in production RDBMS workload studies.
- ``n_estimators=200`` provides stable anomaly scores at the cost of modest
  extra memory; the default of 100 is sufficient for small datasets.
- ``n_jobs=-1`` parallelises tree construction across all available CPU cores.

References
----------
Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008).
    Isolation Forest. *ICDM 2008*, 413–422.
    https://doi.org/10.1109/ICDM.2008.17

Usage example::

    from anomaly_detector import AnomalyDetector

    detector = AnomalyDetector(contamination=0.08)
    detector.fit(df_train, feature_columns)
    results  = detector.predict(df_new)
    anomalies = detector.get_anomalies(results)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class AnomalyDetector:
    """Unsupervised anomaly detection for RDBMS log workloads.

    Wraps an ``IsolationForest`` + ``StandardScaler`` ``Pipeline`` and
    exposes a clean fit / predict interface aligned with the log-processing
    pipeline.  After prediction each row receives an ``anomaly_label``
    (``-1`` = anomaly, ``1`` = normal), a continuous ``anomaly_score``
    (lower = more anomalous), and a boolean ``is_anomaly`` flag.

    Attributes:
        contamination: Expected fraction of anomalies in the training data.
        n_estimators:  Number of isolation trees in the ensemble.
        random_state:  Seed for reproducible tree construction.
    """

    def __init__(
        self,
        contamination: float = 0.08,
        n_estimators: int = 200,
        random_state: int = 42,
    ) -> None:
        """Initialise the detector with hyper-parameters.

        Args:
            contamination: Proportion of expected anomalies (0.0 – 0.5).
                           Passed directly to ``IsolationForest``.
            n_estimators:  Number of base estimators (trees).
            random_state:  Random seed for reproducibility.
        """
        self.contamination: float = contamination
        self.n_estimators: int = n_estimators
        self.random_state: int = random_state

        self._pipeline: Optional[Pipeline] = None
        self._feature_columns: List[str] = []
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, feature_columns: List[str]) -> "AnomalyDetector":
        """Train the Isolation Forest on the provided feature DataFrame.

        Builds the internal ``Pipeline`` (scaler → detector) and fits it
        on the feature matrix extracted from *df*.

        Args:
            df:              Feature DataFrame produced by ``LogProcessor``.
            feature_columns: Column names to use as ML features; must match
                             ``LogProcessor.get_feature_columns()``.

        Returns:
            ``self`` — enables method chaining.

        Raises:
            ValueError: If any element of *feature_columns* is absent from *df*.
        """
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Feature columns missing from DataFrame: {missing}")

        self._feature_columns = feature_columns
        X = df[feature_columns].values

        self._pipeline = Pipeline([
            ("scaler",   StandardScaler()),
            ("detector", IsolationForest(
                n_estimators=self.n_estimators,
                contamination=self.contamination,
                random_state=self.random_state,
                n_jobs=-1,
            )),
        ])
        self._pipeline.fit(X)
        self._is_fitted = True

        print(
            f"[AnomalyDetector] Model trained — "
            f"{len(df):,} samples | "
            f"{len(feature_columns)} features | "
            f"contamination={self.contamination}"
        )
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign anomaly labels and scores to every row in *df*.

        Columns added to the returned DataFrame:
            - ``anomaly_label``: ``-1`` for anomaly, ``1`` for normal.
            - ``anomaly_score``: Continuous score from ``decision_function``;
              lower (more negative) values indicate stronger anomalies.
            - ``is_anomaly``: Boolean convenience flag.

        Args:
            df: Feature DataFrame; must contain all columns in
                ``self._feature_columns``.

        Returns:
            Copy of *df* with three additional prediction columns.

        Raises:
            RuntimeError: If ``fit()`` has not been called.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before predict().")

        X = df[self._feature_columns].values
        result = df.copy()
        result["anomaly_label"] = self._pipeline.predict(X)
        result["anomaly_score"] = self._pipeline.decision_function(X)
        result["is_anomaly"]    = result["anomaly_label"] == -1
        return result

    def get_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return only the anomalous rows from a prediction result.

        Calls ``predict()`` automatically when the DataFrame has not yet
        been scored (i.e., ``is_anomaly`` column is absent).

        Args:
            df: DataFrame, either raw features or already predicted.

        Returns:
            Filtered DataFrame of anomalous rows sorted by ``anomaly_score``
            ascending (most anomalous entries first).
        """
        if "is_anomaly" not in df.columns:
            df = self.predict(df)
        anomalies = df[df["is_anomaly"]].copy()
        return anomalies.sort_values("anomaly_score").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self, df: pd.DataFrame) -> Dict:
        """Compute a concise detection summary.

        Args:
            df: DataFrame returned by :meth:`predict`.

        Returns:
            Dictionary with the following keys:

            ``total_entries``
                Total rows evaluated.
            ``anomaly_count``
                Number of rows flagged as anomalies.
            ``anomaly_rate``
                Anomaly count as a percentage of total, rounded to 2 dp.
            ``avg_anomaly_score``
                Mean ``anomaly_score`` among flagged rows (lower = worse).
        """
        if "is_anomaly" not in df.columns:
            df = self.predict(df)

        n_total   = len(df)
        n_anomaly = int(df["is_anomaly"].sum())
        avg_score = (
            round(df.loc[df["is_anomaly"], "anomaly_score"].mean(), 4)
            if n_anomaly > 0 else float("nan")
        )
        return {
            "total_entries":    n_total,
            "anomaly_count":    n_anomaly,
            "anomaly_rate":     round(n_anomaly / max(n_total, 1) * 100, 2),
            "avg_anomaly_score": avg_score,
        }
