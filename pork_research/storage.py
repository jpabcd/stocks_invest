"""SQLite 追加式修订记录 + 上游解析表快照；不冒充原始HTTP报文。"""

from pathlib import Path
import sqlite3

import pandas as pd


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with sqlite3.connect(path) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS observations (
                series TEXT NOT NULL, date TEXT NOT NULL, value REAL NOT NULL,
                retrieved_at TEXT NOT NULL, snapshot TEXT NOT NULL,
                published_at TEXT, deleted INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (series, date, retrieved_at))""")
            columns = {row[1] for row in con.execute("PRAGMA table_info(observations)")}
            if "deleted" not in columns:
                con.execute("ALTER TABLE observations ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0")
            con.execute("CREATE INDEX IF NOT EXISTS series_date ON observations(series,date)")
            con.execute("""CREATE TABLE IF NOT EXISTS fetch_ranges (
                series TEXT NOT NULL, requested_start TEXT NOT NULL,
                requested_end TEXT NOT NULL, retrieved_at TEXT NOT NULL)""")

    def backfilled(self, key: str, start: str) -> bool:
        """已成功查询到请求起点，不要求上游实际存在那么早的观测。"""
        with sqlite3.connect(self.path) as con:
            return con.execute("""SELECT 1 FROM fetch_ranges
                WHERE series=? AND requested_start<=? LIMIT 1""", (key, start)).fetchone() is not None

    def record_fetch(self, key: str, start: str, end: str, retrieved_at: str) -> None:
        with sqlite3.connect(self.path) as con:
            con.execute("INSERT INTO fetch_ranges VALUES (?,?,?,?)", (key, start, end, retrieved_at))

    def read(self, key: str, start: str, end: str) -> pd.DataFrame:
        with sqlite3.connect(self.path) as con:
            return pd.read_sql_query("""
                SELECT date,value,retrieved_at,snapshot,published_at FROM (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY series,date ORDER BY retrieved_at DESC) AS rank
                    FROM observations WHERE series=? AND date BETWEEN ? AND ?
                ) WHERE rank=1 AND deleted=0 ORDER BY date
            """, con, params=(key, start, end))

    def save(self, key: str, frame: pd.DataFrame, retrieved_at: str, snapshot: str,
             queried_range: tuple[str, str] | None = None) -> int:
        return self.save_details(key, frame, retrieved_at, snapshot, queried_range)["new_or_revised"]

    def save_details(self, key: str, frame: pd.DataFrame, retrieved_at: str, snapshot: str,
                     queried_range: tuple[str, str] | None = None) -> dict:
        old = self.read(key, "0001-01-01", "9999-12-31")
        latest = dict(zip(old["date"], old["value"]))
        new_rows = sum(row.date not in latest for row in frame.itertuples(index=False))
        # 只在新增/数值改变时追加；一次运行的采集成功时间另存运行清单。
        rows = [(key, row.date, float(row.value), retrieved_at, snapshot, 0)
                for row in frame.itertuples(index=False)
                if row.date not in latest or float(row.value) != latest[row.date]]
        value_changes = len(rows)
        if queried_range:
            start, end = queried_range
            present = set(frame["date"])
            # 仅对完整成功查询的显式日期窗口记录撤回；保留原值和修订痕迹。
            rows.extend((key, date, value, retrieved_at, snapshot, 1)
                for date, value in latest.items()
                if start <= date <= end and date not in present)
        with sqlite3.connect(self.path) as con:
            con.executemany("""INSERT OR IGNORE INTO observations
            (series,date,value,retrieved_at,snapshot,deleted) VALUES (?,?,?,?,?,?)""", rows)
        return {"new_rows": new_rows, "revised_rows": value_changes - new_rows,
            "retracted_rows": len(rows) - value_changes, "new_or_revised": len(rows)}