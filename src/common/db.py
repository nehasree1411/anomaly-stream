"""Small PostgreSQL helpers (psycopg2)."""
import logging
import time

import pandas as pd
import psycopg2

from src.common import config as C

log = logging.getLogger("db")
_conn = None


def connect(retries: int = 30, delay: float = 2.0):
    last = None
    for _ in range(retries):
        try:
            return psycopg2.connect(**C.PG)
        except psycopg2.OperationalError as e:  # database still starting
            last = e
            time.sleep(delay)
    raise last


def get_conn():
    """Process-wide connection with transparent reconnect."""
    global _conn
    if _conn is None or _conn.closed:
        _conn = connect()
    return _conn


def query_df(sql: str, params=None) -> pd.DataFrame:
    conn = connect(retries=3)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)
    finally:
        conn.close()
