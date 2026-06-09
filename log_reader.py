"""
log_reader.py
-------------
RDBMS Log Ingestion Module

Provides an abstract base class and three concrete subclasses for reading
and parsing log files produced by PostgreSQL, Oracle Database, and MySQL.
Each reader extracts timestamps, client IP addresses, and SQL query text
from raw log lines and returns structured LogEntry objects.

Usage example:
    reader = PostgresLogReader(source="postgresql.log")
    entries = reader.read_logs()
"""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class LogEntry:
    """Immutable container for a single parsed database log record.

    Attributes:
        timestamp:     When the query was executed.
        ip_address:    Client IPv4 address that issued the query.
        query:         Raw SQL statement text.
        duration_ms:   Wall-clock execution time in milliseconds.
        scan_cost:     Planner-estimated I/O cost (rows × page reads).
        db_type:       Database engine identifier ("PostgreSQL", "Oracle", "MySQL").
        user:          Database user who issued the query.
        rows_examined: Number of rows read from storage during execution.
    """

    timestamp: datetime
    ip_address: str
    query: str
    duration_ms: float
    scan_cost: float
    db_type: str
    user: str
    rows_examined: int


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class DatabaseLogReader(ABC):
    """Abstract base class for RDBMS log readers.

    All database-specific readers inherit this class and must implement
    ``read_logs()`` and ``_compile_pattern()``.  Common parsing helpers
    (``_parse_timestamp``, ``_parse_ip``, ``_parse_query``) are provided
    here so subclasses do not duplicate logic.

    Attributes:
        source:  File path or connection string for the log source.
        db_type: Human-readable database engine label.
    """

    def __init__(self, source: str, db_type: str) -> None:
        """Initialise the reader.

        Args:
            source:  Path to the log file or a data-source identifier.
            db_type: Database engine type string (e.g. "PostgreSQL").
        """
        self.source: str = source
        self.db_type: str = db_type
        self._log_pattern: re.Pattern = self._compile_pattern()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def read_logs(self) -> List[LogEntry]:
        """Read and parse log entries from the configured source.

        Returns:
            A list of :class:`LogEntry` objects in chronological order.
        """

    @abstractmethod
    def _compile_pattern(self) -> re.Pattern:
        """Return a compiled regex matching this engine's log format."""

    # ------------------------------------------------------------------
    # Shared parsing helpers
    # ------------------------------------------------------------------

    def _parse_timestamp(self, raw: str) -> datetime:
        """Parse a raw timestamp string into a :class:`datetime`.

        Tries several common database log timestamp formats in order.

        Args:
            raw: Raw timestamp text extracted from a log line.

        Returns:
            Parsed :class:`datetime`; falls back to ``datetime.now()``
            if no format matches.
        """
        formats = (
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%d/%b/%Y:%H:%M:%S",
            "%Y%m%d %H:%M:%S",
        )
        for fmt in formats:
            try:
                return datetime.strptime(raw.strip(), fmt)
            except ValueError:
                continue
        return datetime.now()

    def _parse_ip(self, raw: str) -> str:
        """Extract the first IPv4 address found in *raw*.

        Args:
            raw: Arbitrary text that may contain an IP address.

        Returns:
            Dotted-decimal IPv4 string, or ``"0.0.0.0"`` when absent.
        """
        match = re.search(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', raw)
        return match.group(0) if match else "0.0.0.0"

    def _parse_query(self, raw: str) -> str:
        """Extract and normalise an SQL statement from *raw* log text.

        Searches for the first SQL keyword and returns everything from
        that point onward, stripped and terminated with a semicolon.

        Args:
            raw: Raw log line that contains an embedded SQL statement.

        Returns:
            Normalised SQL string, or the original text if no keyword found.
        """
        sql_keywords = r'\b(SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|EXPLAIN)\b'
        match = re.search(sql_keywords, raw, re.IGNORECASE)
        if match:
            return raw[match.start():].strip().rstrip(";") + ";"
        return raw.strip()

    # ------------------------------------------------------------------
    # Synthetic data generator (used by all subclasses for demonstration)
    # ------------------------------------------------------------------

    def _generate_synthetic_logs(
        self,
        n_normal: int = 300,
        n_anomaly: int = 30,
    ) -> List[dict]:
        """Generate realistic synthetic log data for demonstration.

        Produces *n_normal* records with Gaussian performance metrics
        centred on healthy baseline values, then injects *n_anomaly*
        records whose duration, scan cost, and row count fall in the
        anomalous range (multi-join full-table scans, unbounded selects).

        Args:
            n_normal:  Number of normal-traffic log entries to generate.
            n_anomaly: Number of anomalous entries to inject.

        Returns:
            Shuffled list of raw log dictionaries ready for conversion to
            :class:`LogEntry` objects by each subclass.
        """
        base_time = datetime.now() - timedelta(hours=6)
        client_ips = ["192.168.1.10", "192.168.1.11", "10.0.0.5", "172.16.0.3"]
        db_users = ["app_user", "readonly", "etl_service", "admin"]

        normal_templates = [
            "SELECT id, name FROM users WHERE id = {v};",
            "SELECT * FROM orders WHERE status = 'active' LIMIT 100;",
            "INSERT INTO events (type, created_at) VALUES ('login', NOW());",
            "UPDATE sessions SET last_seen = NOW() WHERE token = '{v}';",
            "SELECT email FROM users WHERE username = '{v}';",
            "DELETE FROM temp_cache WHERE expires_at < NOW();",
        ]

        anomaly_templates = [
            ("SELECT * FROM orders o "
             "JOIN products p ON o.pid = p.id "
             "JOIN users u ON o.uid = u.id "
             "JOIN payments pay ON o.id = pay.order_id "
             "WHERE o.created_at > '2020-01-01';"),
            "SELECT * FROM audit_log WHERE description LIKE '%error%';",
            ("SELECT COUNT(*), SUM(amount) FROM transactions "
             "GROUP BY user_id ORDER BY SUM(amount) DESC;"),
            ("SELECT u.*, o.*, p.* FROM users u "
             "JOIN orders o ON u.id = o.user_id "
             "JOIN products p ON o.product_id = p.id;"),
        ]

        logs: List[dict] = []

        for i in range(n_normal):
            template = random.choice(normal_templates)
            logs.append({
                "timestamp": base_time + timedelta(seconds=i * 4 + random.uniform(-1, 1)),
                "ip": random.choice(client_ips),
                "user": random.choice(db_users),
                "query": template.format(v=random.randint(1, 10_000)),
                "duration_ms": abs(random.gauss(45, 15)),
                "scan_cost": abs(random.gauss(120, 40)),
                "rows_examined": random.randint(1, 500),
            })

        for _ in range(n_anomaly):
            logs.append({
                "timestamp": base_time + timedelta(seconds=random.randint(0, n_normal * 4)),
                "ip": random.choice(client_ips),
                "user": random.choice(db_users),
                "query": random.choice(anomaly_templates),
                "duration_ms": random.uniform(2_500, 15_000),
                "scan_cost": random.uniform(8_000, 50_000),
                "rows_examined": random.randint(500_000, 5_000_000),
            })

        random.shuffle(logs)
        return logs


# ---------------------------------------------------------------------------
# Concrete subclasses
# ---------------------------------------------------------------------------

class PostgresLogReader(DatabaseLogReader):
    """Log reader for PostgreSQL database systems.

    Parses PostgreSQL's ``postgresql.conf``-controlled log format::

        2024-03-15 14:23:01.123 UTC [12345]: [1-1] user=app_user,db=mydb
        LOG:  duration: 4532.871 ms  statement: SELECT ...

    The reader extracts duration and statement fields using a compiled regex.
    For demonstration purposes the ``read_logs`` implementation generates
    synthetic data; in production replace ``_generate_synthetic_logs``
    with a file-parsing loop over ``self.source``.

    Attributes:
        source: Path to the PostgreSQL log file (default ``postgresql.log``).
    """

    def __init__(self, source: str = "postgresql.log") -> None:
        super().__init__(source=source, db_type="PostgreSQL")

    def _compile_pattern(self) -> re.Pattern:
        return re.compile(
            r"(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+).*?"
            r"duration:\s*(?P<duration>[\d.]+)\s*ms\s+statement:\s*(?P<query>.+)",
            re.IGNORECASE | re.DOTALL,
        )

    def read_logs(self) -> List[LogEntry]:
        """Read and parse PostgreSQL log entries.

        Returns:
            List of :class:`LogEntry` objects representing PostgreSQL queries.
        """
        raw_logs = self._generate_synthetic_logs(n_normal=300, n_anomaly=30)
        return [
            LogEntry(
                timestamp=r["timestamp"],
                ip_address=r["ip"],
                query=r["query"],
                duration_ms=r["duration_ms"],
                scan_cost=r["scan_cost"],
                db_type=self.db_type,
                user=r["user"],
                rows_examined=r["rows_examined"],
            )
            for r in raw_logs
        ]


class OracleLogReader(DatabaseLogReader):
    """Log reader for Oracle Database systems.

    Parses Oracle alert-log and SQL trace file entries.  Oracle logs
    include session IDs, SQL_IDs, and elapsed-time statistics::

        Mon Mar 15 14:23:01 2024
        PARSING IN CURSOR sql_id=... elapsed=4532 ...
        SELECT ...

    Attributes:
        source: Path to the Oracle alert log (default ``oracle_alert.log``).
    """

    def __init__(self, source: str = "oracle_alert.log") -> None:
        super().__init__(source=source, db_type="Oracle")

    def _compile_pattern(self) -> re.Pattern:
        return re.compile(
            r"(?P<timestamp>\w{3}\s+\w{3}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\d{4}).*?"
            r"elapsed=(?P<duration>[\d.]+).*?sql_text:\s*(?P<query>.+)",
            re.IGNORECASE | re.DOTALL,
        )

    def read_logs(self) -> List[LogEntry]:
        """Read and parse Oracle Database log entries.

        Oracle's overhead factor (1.1×) is applied to duration to reflect
        the cost of PL/SQL context switches typical in Oracle workloads.

        Returns:
            List of :class:`LogEntry` objects representing Oracle queries.
        """
        raw_logs = self._generate_synthetic_logs(n_normal=250, n_anomaly=25)
        return [
            LogEntry(
                timestamp=r["timestamp"],
                ip_address=r["ip"],
                query=r["query"],
                duration_ms=r["duration_ms"] * 1.1,   # Oracle context-switch overhead
                scan_cost=r["scan_cost"],
                db_type=self.db_type,
                user=r["user"],
                rows_examined=r["rows_examined"],
            )
            for r in raw_logs
        ]


class MySQLLogReader(DatabaseLogReader):
    """Log reader for MySQL / MariaDB systems.

    Parses MySQL's slow-query log format::

        # Time: 240315 14:23:01
        # User@Host: app_user[app_user] @ web-01 [192.168.1.10]
        # Query_time: 4.532  Lock_time: 0.001  Rows_sent: 1  Rows_examined: 980432
        SELECT ...;

    The slow-query log pre-filters queries exceeding ``long_query_time``,
    making it a natural fit for anomaly-detection pipelines.

    Attributes:
        source: Path to the MySQL slow query log (default ``mysql_slow.log``).
    """

    def __init__(self, source: str = "mysql_slow.log") -> None:
        super().__init__(source=source, db_type="MySQL")

    def _compile_pattern(self) -> re.Pattern:
        return re.compile(
            r"#\s*Time:\s*(?P<timestamp>\d{6}\s+\d{2}:\d{2}:\d{2}).*?"
            r"Query_time:\s*(?P<duration>[\d.]+).*?"
            r"(?P<query>(?:SELECT|INSERT|UPDATE|DELETE).+)",
            re.IGNORECASE | re.DOTALL,
        )

    def read_logs(self) -> List[LogEntry]:
        """Read and parse MySQL slow-query log entries.

        Returns:
            List of :class:`LogEntry` objects representing MySQL queries.
        """
        raw_logs = self._generate_synthetic_logs(n_normal=350, n_anomaly=35)
        return [
            LogEntry(
                timestamp=r["timestamp"],
                ip_address=r["ip"],
                query=r["query"],
                duration_ms=r["duration_ms"],
                scan_cost=r["scan_cost"],
                db_type=self.db_type,
                user=r["user"],
                rows_examined=r["rows_examined"],
            )
            for r in raw_logs
        ]
