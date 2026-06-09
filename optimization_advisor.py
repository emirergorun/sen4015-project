"""
optimization_advisor.py
-----------------------
Optimization Advisor Module — Innovation Component

While :class:`AnomalyDetector` answers *"which queries are anomalous?"*,
:class:`OptimizationAdvisor` answers *"why are they anomalous, and how
should a DBA fix them?"*

This class implements a **rule-based expert system** layered on top of the
ML output.  Each rule maps a combination of query-structure signals and
performance thresholds to a prioritised :class:`Recommendation`.  The
approach is similar in spirit to commercial query-advisor tools (Oracle's
SQL Tuning Advisor, pg_stat_statements + HypoPG) but is implemented
purely in Python and works across database engines.

Rule catalogue
--------------
1. High scan cost   → missing or unused B-Tree / composite index.
2. SELECT *         → project only required columns to reduce I/O.
3. Excessive JOINs  → refactor to CTEs or materialised views.
4. High row count   → index-only scan opportunity via covering index.
5. Slow but cheap   → lock contention or I/O saturation; try caching.
6. Rate spike       → connection-pool exhaustion; add PgBouncer / ProxySQL.
7. Correlated subs  → rewrite with JOIN or EXISTS.

Usage example::

    from optimization_advisor import OptimizationAdvisor

    advisor  = OptimizationAdvisor()
    analyzed = advisor.analyze(anomalies_df)
    advisor.print_report(analyzed, top_n=10)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd


# ---------------------------------------------------------------------------
# Recommendation data class
# ---------------------------------------------------------------------------

@dataclass
class Recommendation:
    """A single, actionable optimisation recommendation.

    Attributes:
        severity:       Impact level — ``"CRITICAL"``, ``"HIGH"``,
                        ``"MEDIUM"``, or ``"LOW"``.
        category:       Problem domain — e.g. ``"Indexing"``,
                        ``"Query Rewrite"``, ``"Connection Management"``.
        issue:          Short description of the detected anti-pattern.
        suggestion:     Concrete, actionable fix for the DBA or developer.
        estimated_gain: Qualitative expected performance improvement.
    """

    severity:       str
    category:       str
    issue:          str
    suggestion:     str
    estimated_gain: str


# ---------------------------------------------------------------------------
# Advisor class
# ---------------------------------------------------------------------------

class OptimizationAdvisor:
    """Analyse ML-detected anomalies and generate DBA recommendations.

    Applies a deterministic rule engine to each anomalous log row,
    combining structural query analysis (via regex) with numeric
    threshold checks on performance metrics.  Recommendations are
    sorted by severity so the most critical issues appear first.

    This is the **innovation contribution** of the project: it bridges
    the gap between a raw ML anomaly score and a specific, actionable
    optimisation that a DBA can implement.

    Attributes:
        duration_threshold_ms: Queries slower than this (ms) are considered
                               slow enough to warrant recommendations.
        scan_cost_threshold:   Planner cost above which an index is recommended.
        rows_threshold:        Row-examination count that triggers a covering-
                               index suggestion.
    """

    _SEVERITY_ORDER: Dict[str, int] = {
        "CRITICAL": 0,
        "HIGH":     1,
        "MEDIUM":   2,
        "LOW":      3,
        "NONE":     4,
    }

    def __init__(
        self,
        duration_threshold_ms: float = 1_000.0,
        scan_cost_threshold:   float = 5_000.0,
        rows_threshold:        int   = 100_000,
    ) -> None:
        """Initialise the advisor with configurable thresholds.

        Args:
            duration_threshold_ms: Slow-query wall-clock threshold (ms).
            scan_cost_threshold:   Planner cost threshold for index advice.
            rows_threshold:        Row count threshold for covering-index advice.
        """
        self.duration_threshold_ms: float = duration_threshold_ms
        self.scan_cost_threshold:   float = scan_cost_threshold
        self.rows_threshold:        int   = rows_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, anomalies_df: pd.DataFrame) -> pd.DataFrame:
        """Attach recommendations to every row in *anomalies_df*.

        Calls :meth:`_analyze_row` for each row and stores the resulting
        list of :class:`Recommendation` objects in a new column.

        Args:
            anomalies_df: DataFrame of anomalous entries from
                          :meth:`AnomalyDetector.get_anomalies`.

        Returns:
            Copy of *anomalies_df* with three new columns:

            ``recommendations``
                List of :class:`Recommendation` objects per row.
            ``recommendation_count``
                Number of recommendations generated.
            ``top_severity``
                Highest severity level among the row's recommendations.
        """
        if anomalies_df.empty:
            print("[OptimizationAdvisor] No anomalies to analyse.")
            return anomalies_df

        result = anomalies_df.copy()
        result["recommendations"]      = result.apply(self._analyze_row, axis=1)
        result["recommendation_count"] = result["recommendations"].apply(len)
        result["top_severity"]         = result["recommendations"].apply(self._top_severity)
        return result

    def print_report(self, analyzed_df: pd.DataFrame, top_n: int = 10) -> None:
        """Print a formatted optimisation report to stdout.

        Rows are sorted by severity (CRITICAL first) before display.

        Args:
            analyzed_df: DataFrame returned by :meth:`analyze`.
            top_n:       Maximum number of anomalies to include.
        """
        sorted_df = analyzed_df.sort_values(
            "top_severity",
            key=lambda col: col.map(lambda s: self._SEVERITY_ORDER.get(s, 9)),
        ).head(top_n)

        print("\n" + "=" * 72)
        print("  RDBMS ANOMALY DETECTION — OPTIMISATION REPORT")
        print("=" * 72)
        print(f"  Total anomalies analysed : {len(analyzed_df)}")
        print(f"  Displaying top {min(top_n, len(analyzed_df))} by severity\n")

        for rank, (_, row) in enumerate(sorted_df.iterrows(), start=1):
            query_preview = str(row.get("query", ""))[:75]
            print(
                f"[{rank:02d}] DB={row.get('db_type','?')} | "
                f"Duration={row.get('duration_ms',0):,.0f} ms | "
                f"ScanCost={row.get('scan_cost',0):,.0f} | "
                f"Score={row.get('anomaly_score',0):.4f}"
            )
            print(f"      Query : {query_preview}…")
            recs: List[Recommendation] = row["recommendations"]
            if not recs:
                print("      (No specific recommendations generated)\n")
                continue
            print(f"      Recommendations ({len(recs)}):")
            for rec in recs:
                print(f"        [{rec.severity:8s}] {rec.category}")
                print(f"          Issue      : {rec.issue}")
                print(f"          Suggestion : {rec.suggestion}")
                print(f"          Est. gain  : {rec.estimated_gain}")
            print()

    def get_statistics(self, analyzed_df: pd.DataFrame) -> Dict:
        """Aggregate recommendation statistics across all anomalies.

        Args:
            analyzed_df: DataFrame returned by :meth:`analyze`.

        Returns:
            Dictionary containing:

            ``total_recommendations``
                Sum of all recommendations generated.
            ``avg_per_anomaly``
                Mean recommendations per anomalous entry.
            ``by_category``
                Dict mapping category label to count.
            ``by_severity``
                Dict mapping severity label to count.
        """
        all_recs: List[Recommendation] = [
            rec
            for recs in analyzed_df["recommendations"]
            for rec in recs
        ]
        by_category: Dict[str, int] = {}
        by_severity: Dict[str, int] = {}
        for rec in all_recs:
            by_category[rec.category] = by_category.get(rec.category, 0) + 1
            by_severity[rec.severity] = by_severity.get(rec.severity, 0) + 1

        return {
            "total_recommendations": len(all_recs),
            "avg_per_anomaly":       round(len(all_recs) / max(len(analyzed_df), 1), 2),
            "by_category":           by_category,
            "by_severity":           by_severity,
        }

    # ------------------------------------------------------------------
    # Internal rule engine
    # ------------------------------------------------------------------

    def _analyze_row(self, row: pd.Series) -> List[Recommendation]:
        """Apply all rules to a single anomalous log row.

        Args:
            row: One row of the anomalies DataFrame.

        Returns:
            List of :class:`Recommendation` objects sorted CRITICAL → LOW.
        """
        recs: List[Recommendation] = []

        query         = str(row.get("query",          "")).upper()
        duration      = float(row.get("duration_ms",  0))
        scan_cost     = float(row.get("scan_cost",    0))
        rows_examined = int(row.get("rows_examined",  0))
        join_count    = int(row.get("join_count",     0))
        has_wildcard  = bool(row.get("has_wildcard",  0))
        subquery_cnt  = int(row.get("subquery_count", 0))
        rpm           = float(row.get("requests_per_minute", 0))

        # Rule 1 — High table scan cost → missing index
        if scan_cost > self.scan_cost_threshold:
            where_cols = re.findall(r'WHERE\s+(\w+)\s*[=<>]', query)
            col_hint = f"column '{where_cols[0]}'" if where_cols else "WHERE-clause columns"
            recs.append(Recommendation(
                severity="CRITICAL",
                category="Indexing",
                issue=(
                    f"Table scan cost is {scan_cost:,.0f} — "
                    f"full sequential scan detected."
                ),
                suggestion=(
                    f"Create a B-Tree index on {col_hint}.  "
                    f"For multi-column predicates, use a composite index "
                    f"(column order: equality first, range last)."
                ),
                estimated_gain="50–95 % reduction in scan cost",
            ))

        # Rule 2 — SELECT * raises I/O unnecessarily
        if has_wildcard and duration > 200:
            recs.append(Recommendation(
                severity="HIGH",
                category="Query Rewrite",
                issue=(
                    "SELECT * fetches all columns, increasing I/O and "
                    "network bandwidth regardless of what the application uses."
                ),
                suggestion=(
                    "Replace SELECT * with an explicit column list.  "
                    "Project only the columns consumed by the application layer."
                ),
                estimated_gain="20–60 % reduction in data transfer",
            ))

        # Rule 3 — Excessive JOINs → planning overhead
        if join_count >= 3:
            recs.append(Recommendation(
                severity="HIGH",
                category="Query Rewrite",
                issue=(
                    f"Query contains {join_count} JOIN clauses, "
                    f"increasing the planner's search space exponentially."
                ),
                suggestion=(
                    "Decompose into CTEs (WITH clauses) for readability and "
                    "planner hints.  For frequently accessed join combinations, "
                    "consider a materialised view or a pre-aggregated summary table."
                ),
                estimated_gain="30–70 % planning time reduction",
            ))

        # Rule 4 — Enormous row examination → no effective index
        if rows_examined > self.rows_threshold:
            recs.append(Recommendation(
                severity="CRITICAL",
                category="Indexing",
                issue=(
                    f"Query examined {rows_examined:,} rows. "
                    f"No effective index is being used."
                ),
                suggestion=(
                    "Run EXPLAIN (ANALYZE, BUFFERS) on the query.  "
                    "If a Seq Scan appears, add an index on the filter column(s).  "
                    "Use a covering index (INCLUDE clause in Postgres) to enable "
                    "index-only scans and eliminate heap fetches entirely."
                ),
                estimated_gain="Up to 99 % row-scan reduction with a covering index",
            ))

        # Rule 5 — Slow but structurally simple → resource contention
        if (
            duration > self.duration_threshold_ms
            and scan_cost < self.scan_cost_threshold
            and join_count < 3
        ):
            recs.append(Recommendation(
                severity="MEDIUM",
                category="Resource Management",
                issue=(
                    f"Query duration is {duration:,.0f} ms but scan cost and "
                    f"join depth are normal — likely lock contention or I/O saturation."
                ),
                suggestion=(
                    "Inspect active locks: pg_locks (Postgres) / SHOW ENGINE INNODB "
                    "STATUS (MySQL).  Consider result-level caching via Redis for "
                    "read-heavy queries, or schedule long reports outside peak hours."
                ),
                estimated_gain="Variable — depends on contention source",
            ))

        # Rule 6 — Request rate spike → connection storm
        if rpm > 100:
            recs.append(Recommendation(
                severity="HIGH",
                category="Connection Management",
                issue=(
                    f"Detected {rpm:.0f} requests/minute from this source — "
                    f"possible connection storm or runaway batch process."
                ),
                suggestion=(
                    "Add a connection pool (PgBouncer / ProxySQL) between the "
                    "application and the database.  Identify the source user/IP "
                    "and apply application-layer rate limiting."
                ),
                estimated_gain="Prevents database saturation under burst traffic",
            ))

        # Rule 7 — Correlated subqueries execute per outer row
        if subquery_cnt > 1:
            recs.append(Recommendation(
                severity="MEDIUM",
                category="Query Rewrite",
                issue=(
                    f"Query contains {subquery_cnt} subqueries that may execute "
                    f"once per outer row (correlated subquery anti-pattern)."
                ),
                suggestion=(
                    "Rewrite correlated subqueries as JOINs or CTEs.  "
                    "Replace IN (subquery) with EXISTS for existence checks — "
                    "it short-circuits on the first match."
                ),
                estimated_gain="10–40 % execution time reduction",
            ))

        recs.sort(key=lambda r: self._SEVERITY_ORDER.get(r.severity, 9))
        return recs

    def _top_severity(self, recs: List[Recommendation]) -> str:
        """Return the highest severity label in *recs*."""
        if not recs:
            return "NONE"
        return min(recs, key=lambda r: self._SEVERITY_ORDER.get(r.severity, 9)).severity
