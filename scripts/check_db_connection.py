"""Check the PostgreSQL + pgvector connection the chatbot uses. Read-only: creates and changes nothing.

    python scripts/check_db_connection.py          # uses PGVECTOR_URL / DATABASE_URL from .env

Exit code 0 = ready, 1 = a check failed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import psycopg
from psycopg.conninfo import conninfo_to_dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import get_settings  # noqa: E402


def main() -> int:
    settings = get_settings()
    dsn = settings.pgvector_dsn
    if not dsn:
        print("[FAIL] No connection set. Add PGVECTOR_URL to .env")
        return 1
    try:
        db = conninfo_to_dict(dsn)
    except psycopg.ProgrammingError:
        # the driver's message can quote parts of the URL, so it is not printed
        print("[FAIL] PGVECTOR_URL is not a valid URL. URL-encode special characters in the password (@ -> %40)")
        return 1

    print(f"Connecting to {db.get('host')}:{db.get('port', 5432)}/{db.get('dbname')} as {db.get('user')}...")
    try:
        with psycopg.connect(dsn, connect_timeout=5) as conn:
            conn.read_only = True
            print("[OK] Connected")
            print(f"[OK] PostgreSQL version: {conn.execute('SHOW server_version').fetchone()[0]}")

            row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
            if row is None:
                print("[FAIL] pgvector is not enabled in this database.")
                print("       Run as superuser: CREATE EXTENSION vector;")
                return 1
            print(f"[OK] pgvector version: {row[0]}")

            # <=> is cosine distance, the operator the chatbot searches with
            distance = conn.execute("SELECT '[1,2,3]'::vector <=> '[1,2,4]'::vector").fetchone()[0]
            print(f"[OK] Vector query works, cosine distance = {distance:.4f}")

            if conn.execute("SELECT to_regclass('vs_chunks')").fetchone()[0] is None:
                print("[INFO] No chatbot vectors here yet (table vs_chunks does not exist)")
            else:
                rows = conn.execute("SELECT collection, count(*) FROM vs_chunks GROUP BY 1 ORDER BY 1").fetchall()
                for name, count in rows:
                    print(f"[INFO] {name}: {count} chunks")
                if not rows:
                    print("[INFO] Table vs_chunks exists but is empty")
    except psycopg.Error as e:
        print(f"[FAIL] {type(e).__name__}: {e}")
        return 1

    print(f"[INFO] VECTOR_BACKEND={settings.vector_backend}"
          + ("" if settings.vector_backend == "pgvector" else " (the chatbot is not using this database yet)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
