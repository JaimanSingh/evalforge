import os
import json
import sqlite3
import hashlib

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache.db")


class Cache:
    def __init__(self, db_path=DB_PATH):
        self._db = db_path
        with sqlite3.connect(self._db) as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS cache "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    def _key(self, **kwargs):
        raw = json.dumps(kwargs, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, **kwargs):
        key = self._key(**kwargs)
        with sqlite3.connect(self._db) as con:
            row = con.execute(
                "SELECT value FROM cache WHERE key=?", (key,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, value, **kwargs):
        key = self._key(**kwargs)
        with sqlite3.connect(self._db) as con:
            con.execute(
                "INSERT OR REPLACE INTO cache (key, value) VALUES (?,?)",
                (key, json.dumps(value)),
            )
