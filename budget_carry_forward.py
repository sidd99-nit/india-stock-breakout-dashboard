"""
Weekly carry-forward budget tracker, backed by a local SQLite file.

Designed for a dashboard that's run roughly once a week (e.g. every Monday): whatever
budget wasn't deployed last week (because not enough segments/stocks had a buy signal)
is automatically folded into this week's budget, instead of resetting to the flat
weekly amount every time.

Safe to call on every Streamlit script rerun (button clicks, expanders, force-refresh,
etc.) within the SAME week - it will keep returning the SAME locked-in effective budget
for that week rather than re-adding the carry-forward balance again. The carry-forward
balance only rolls over once the ISO calendar week actually changes.
"""

import sqlite3
from datetime import date
from contextlib import contextmanager


def _week_key(today: date = None) -> str:
    """ISO year-week string, e.g. '2026-W30'. Monday-Sunday is one week."""
    d = today or date.today()
    iso_year, iso_week, _ = d.isocalendar()
    return f"{iso_year}-W{iso_week:02d}"


@contextmanager
def _connect(db_path: str):
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS budget_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                last_run_week TEXT NOT NULL,
                effective_budget_this_week REAL NOT NULL,
                pending_leftover REAL NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS budget_history (
                week_key TEXT PRIMARY KEY,
                effective_budget REAL NOT NULL,
                total_deployed REAL NOT NULL,
                leftover REAL NOT NULL,
                recorded_at TEXT NOT NULL
            )
        """)
        conn.commit()
        yield conn
    finally:
        conn.close()


def get_effective_budget(db_path: str, base_weekly_budget: float, today: date = None):
    """
    Returns (effective_budget, week_key, is_new_week).

    - First ever run: effective_budget = base_weekly_budget.
    - Same ISO week as the last run: returns the SAME effective_budget already locked in
      for this week (idempotent across reruns/force-refresh within the week).
    - New ISO week: effective_budget = base_weekly_budget + whatever leftover was
      recorded from the most recent prior week.
    """
    week_key = _week_key(today)

    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT last_run_week, effective_budget_this_week, pending_leftover FROM budget_state WHERE id = 1"
        ).fetchone()

        if row is None:
            effective_budget = base_weekly_budget
            conn.execute(
                "INSERT INTO budget_state (id, last_run_week, effective_budget_this_week, pending_leftover) "
                "VALUES (1, ?, ?, 0)",
                (week_key, effective_budget),
            )
            conn.commit()
            return effective_budget, week_key, True

        last_run_week, locked_budget, pending_leftover = row

        if last_run_week == week_key:
            # Same week as last time - reuse the already-locked effective budget so
            # repeated reruns this week don't re-add the carry-forward balance again.
            return locked_budget, week_key, False

        # New week: fold in the leftover recorded from the previous week.
        effective_budget = base_weekly_budget + pending_leftover
        conn.execute(
            "UPDATE budget_state SET last_run_week = ?, effective_budget_this_week = ? WHERE id = 1",
            (week_key, effective_budget),
        )
        conn.commit()
        return effective_budget, week_key, True


def record_leftover(db_path: str, week_key: str, effective_budget: float, total_deployed: float, today: date = None):
    """
    Records this week's leftover (effective_budget - total_deployed, floored at 0) as the
    amount to carry forward into next week, and logs the week in budget_history for
    later review. Safe to call multiple times for the same week_key - it overwrites
    rather than accumulates, so repeated reruns within the week stay accurate to the
    latest calculation instead of double-counting.
    """
    leftover = max(effective_budget - total_deployed, 0.0)
    from datetime import datetime
    now_iso = datetime.now().isoformat(timespec="seconds")

    with _connect(db_path) as conn:
        conn.execute("UPDATE budget_state SET pending_leftover = ? WHERE id = 1", (leftover,))
        conn.execute(
            "INSERT INTO budget_history (week_key, effective_budget, total_deployed, leftover, recorded_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(week_key) DO UPDATE SET effective_budget=excluded.effective_budget, "
            "total_deployed=excluded.total_deployed, leftover=excluded.leftover, recorded_at=excluded.recorded_at",
            (week_key, effective_budget, total_deployed, leftover, now_iso),
        )
        conn.commit()
    return leftover


def get_history(db_path: str, limit: int = 12):
    """Returns the most recent `limit` weeks of history, newest first, as a list of dicts."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT week_key, effective_budget, total_deployed, leftover, recorded_at "
            "FROM budget_history ORDER BY week_key DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {"Week": r[0], "Effective Budget": r[1], "Deployed": r[2], "Leftover": r[3], "Recorded At": r[4]}
        for r in rows
    ]