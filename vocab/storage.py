"""Local vocabulary history and model-specific response cache."""
import json
import sqlite3

from vocab.query import lookup_terms


def normalize(expression):
    return " ".join(expression.split()).casefold()


class Store:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS expressions (
                key TEXT PRIMARY KEY,
                expression TEXT NOT NULL,
                last_seen TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS responses (
                key TEXT NOT NULL REFERENCES expressions(key) ON DELETE CASCADE,
                variant TEXT NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (key, variant)
            );
            CREATE TABLE IF NOT EXISTS query_responses (
                key TEXT NOT NULL,
                variant TEXT NOT NULL,
                terms TEXT NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (key, variant)
            );
        """)
        self._migrate_query_history()

    def _remember(self, expression, last_seen=None):
        self.db.execute(
            """INSERT INTO expressions VALUES
                   (?, ?, COALESCE(?, strftime('%Y-%m-%dT%H:%M:%fZ','now')))
               ON CONFLICT(key) DO UPDATE SET last_seen = MAX(last_seen, excluded.last_seen)""",
            (normalize(expression), expression, last_seen),
        )

    def _migrate_query_history(self):
        if self.db.execute("PRAGMA user_version").fetchone()[0] != 0:
            return
        with self.db:
            # Take the write lock before reading the version so only one process migrates.
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("PRAGMA user_version").fetchone()[0] != 0:
                return
            rows = self.db.execute(
                "SELECT key, expression, last_seen FROM expressions"
            ).fetchall()
            for key, expression, last_seen in rows:
                terms = lookup_terms(expression)
                if tuple(map(normalize, terms)) == (key,):
                    continue
                for term in terms:
                    self._remember(term, last_seen)
                self.db.execute(
                    """INSERT OR IGNORE INTO query_responses (key, variant, terms, text)
                       SELECT key, variant, ?, text FROM responses WHERE key = ?""",
                    (json.dumps(terms), key),
                )
                if len(terms) == 1:
                    self.db.execute(
                        """INSERT OR IGNORE INTO responses (key, variant, text)
                           SELECT ?, variant, text FROM responses WHERE key = ?""",
                        (normalize(terms[0]), key),
                    )
                self.db.execute("DELETE FROM expressions WHERE key = ?", (key,))
            self.db.execute("PRAGMA user_version = 1")

    def close(self):
        self.db.close()

    def recent(self, prefix="", limit=None, *, ignore_spaces=False):
        key = normalize(prefix)
        if ignore_spaces:
            key = key.replace(" ", "")
        pattern = key.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        column = "replace(key, ' ', '')" if ignore_spaces else "key"
        rows = self.db.execute(
            f"""SELECT expression FROM expressions WHERE {column} LIKE ? ESCAPE '!'
                ORDER BY last_seen DESC, key LIMIT ?""",
            (pattern + "%", -1 if limit is None else limit),
        )
        return [row[0] for row in rows]

    def get(self, expression, variant):
        key = normalize(expression)
        with self.db:
            row = self.db.execute(
                "SELECT text FROM responses WHERE key = ? AND variant = ?", (key, variant)
            ).fetchone()
            if row:
                self.db.execute(
                    "UPDATE expressions SET last_seen = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE key = ?",
                    (key,),
                )
        return row[0] if row else None

    def save(self, expression, variant, text):
        key = normalize(expression)
        with self.db:
            self._remember(expression)
            if text:
                self.db.execute(
                    """INSERT INTO responses VALUES (?, ?, ?)
                       ON CONFLICT(key, variant) DO UPDATE SET text = excluded.text""",
                    (key, variant, text),
                )

    def get_query(self, query, variant):
        with self.db:
            row = self.db.execute(
                "SELECT terms, text FROM query_responses WHERE key = ? AND variant = ?",
                (normalize(query), variant),
            ).fetchone()
            if row:
                terms = tuple(json.loads(row[0]))
                for term in terms:
                    self._remember(term)
                return terms, row[1]
        return None

    def save_query(self, query, terms, variant, text):
        with self.db:
            for term in terms:
                self._remember(term)
            if text:
                self.db.execute(
                    """INSERT INTO query_responses VALUES (?, ?, ?, ?)
                       ON CONFLICT(key, variant) DO UPDATE
                           SET terms = excluded.terms, text = excluded.text""",
                    (normalize(query), variant, json.dumps(terms), text),
                )
                if len(terms) == 1:
                    self.db.execute(
                        """INSERT OR IGNORE INTO responses (key, variant, text) VALUES (?, ?, ?)""",
                        (normalize(terms[0]), variant, text),
                    )

    def review_entries(self):
        return self.db.execute("""
            SELECT expression, text FROM expressions
            JOIN responses ON responses.rowid = (
                SELECT MAX(rowid) FROM responses WHERE responses.key = expressions.key
            )
            ORDER BY last_seen DESC, expressions.key
        """).fetchall()

    def delete(self, expression):
        with self.db:
            return bool(self.db.execute(
                "DELETE FROM expressions WHERE key = ?", (normalize(expression),)
            ).rowcount)
