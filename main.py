"""
main.py
-------
Pipeline Demonstration — SEN 4015 Term Project

Runs the complete RDBMS anomaly detection pipeline end-to-end for all
three supported database engines (PostgreSQL, Oracle, MySQL).

Pipeline stages
---------------
1. **Log Ingestion**   — Read raw logs via a ``DatabaseLogReader`` subclass.
2. **Feature Extraction** — Transform entries into an ML feature DataFrame.
3. **Anomaly Detection** — Train Isolation Forest; label anomalous queries.
4. **Optimisation Advice** — Generate actionable DBA recommendations.

Execution::

    python main.py

No external data files are required; synthetic log data is generated
automatically by each reader class.
"""

from __future__ import annotations

import random
from datetime import datetime
from typing import Type

import numpy as np

from anomaly_detector import AnomalyDetector
from log_processor import LogProcessor
from log_reader import DatabaseLogReader, MySQLLogReader, OracleLogReader, PostgresLogReader
from optimization_advisor import OptimizationAdvisor


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline(
    reader_cls: Type[DatabaseLogReader],
    source: str,
    label: str,
) -> None:
    """Execute the full anomaly-detection pipeline for one database source.

    Args:
        reader_cls: A concrete ``DatabaseLogReader`` subclass to instantiate.
        source:     Log file path or source identifier string.
        label:      Human-readable name shown in console output.
    """
    separator = "─" * 64
    print(f"\n{separator}")
    print(f"  Pipeline: {label}")
    print(separator)

    # -- Stage 1: Log Ingestion ------------------------------------------
    reader  = reader_cls(source=source)
    entries = reader.read_logs()
    print(f"[1] Ingestion        : {len(entries):>5,} log entries read ({label})")

    # -- Stage 2: Feature Engineering ------------------------------------
    processor = LogProcessor(window_size=60)
    df        = processor.process(entries)
    feat_cols = processor.get_feature_columns()
    print(
        f"[2] Feature Extraction: {len(df):>5,} rows  |  "
        f"{len(feat_cols)} features extracted"
    )

    # -- Stage 3: Anomaly Detection --------------------------------------
    detector = AnomalyDetector(
        contamination=0.08,
        n_estimators=200,
        random_state=42,
    )
    detector.fit(df, feat_cols)

    predicted = detector.predict(df)
    summary   = detector.summary(predicted)
    print(
        f"[3] Anomaly Detection : {summary['anomaly_count']:>5} anomalies detected  "
        f"({summary['anomaly_rate']} %)  |  "
        f"avg score = {summary['avg_anomaly_score']}"
    )

    # -- Stage 4: Optimisation Advice ------------------------------------
    anomalies = detector.get_anomalies(predicted)
    advisor   = OptimizationAdvisor(
        duration_threshold_ms=1_000.0,
        scan_cost_threshold=5_000.0,
        rows_threshold=100_000,
    )
    analyzed = advisor.analyze(anomalies)
    advisor.print_report(analyzed, top_n=5)

    stats = advisor.get_statistics(analyzed)
    print(
        f"[4] Advisor Summary  : {stats['total_recommendations']} recommendations  |  "
        f"{stats['avg_per_anomaly']} avg per anomaly"
    )
    print(f"     By severity : {stats['by_severity']}")
    print(f"     By category : {stats['by_category']}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the pipeline for PostgreSQL, Oracle, and MySQL in sequence."""
    # Use a time-based seed so each run produces different synthetic data.
    # This makes live demonstrations more realistic and dynamic.
    seed = int(datetime.now().timestamp())
    random.seed(seed)
    np.random.seed(seed % (2**32))

    header = "=" * 64
    print(header)
    print("  RDBMS Log Anomaly Detection with Machine Learning")
    print("  Algorithm  : Isolation Forest (Liu et al., 2008)")
    print("  Libraries  : scikit-learn · pandas · numpy")
    print("  Course     : SEN 4015 — Advanced Python Programming")
    print(header)

    sources = [
        (PostgresLogReader, "postgresql.log",   "PostgreSQL"),
        (OracleLogReader,   "oracle_alert.log", "Oracle Database"),
        (MySQLLogReader,    "mysql_slow.log",   "MySQL"),
    ]

    for reader_cls, source, label in sources:
        run_pipeline(reader_cls, source, label)

    print(f"\n{'=' * 64}")
    print("  All three pipelines completed successfully.")
    print(f"{'=' * 64}\n")


if __name__ == "__main__":
    main()
