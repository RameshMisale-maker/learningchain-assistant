"""Copy the existing Chroma index (data/chroma) into PostgreSQL + pgvector, vectors included (no re-embedding).

Every Chroma collection (each KB and any index versions) becomes the same collection in pgvector; a collection
already in pgvector is replaced. Afterwards set VECTOR_BACKEND=pgvector and restart the API.

    python scripts/migrate_chroma_to_pgvector.py                  # uses PGVECTOR_URL / DATABASE_URL from .env
    python scripts/migrate_chroma_to_pgvector.py --dsn postgresql://user:pass@localhost:5432/sapphirus
    python scripts/migrate_chroma_to_pgvector.py --dry-run        # only list what would be copied

Alternative without Chroma: VECTOR_BACKEND=pgvector, then `python -m ingestion.cli reindex` rebuilds from the documents.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import get_settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chroma", default="", help="Chroma folder (default: DATA_DIR/chroma)")
    ap.add_argument("--dsn", default="", help="PostgreSQL URL (default: PGVECTOR_URL, else a postgresql DATABASE_URL)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from psycopg.types.json import Jsonb

    from ingestion.vector_store import PgVectorStore, flatten_metadata

    settings = get_settings()
    path = Path(args.chroma) if args.chroma else settings.data_dir / "chroma"
    if not path.exists():
        print(f"no Chroma folder at {path}")
        return 1
    client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
    cols = client.list_collections()
    plan = []
    for c in cols:
        col = client.get_collection(c if isinstance(c, str) else c.name, embedding_function=None)
        meta = col.metadata or {}
        plan.append((col, meta.get("kb") or col.name.removeprefix(settings.vector_collection_prefix),
                     meta.get("embedding_model")))
        print(f"  {col.name:40s} kb={plan[-1][1]:12s} chunks={col.count():6d} model={plan[-1][2]}")
    if args.dry_run or not plan:
        return 0

    store = PgVectorStore(args.dsn or settings.pgvector_dsn)
    total = 0
    for col, kb, model in plan:
        res = col.get(include=["documents", "metadatas", "embeddings"])
        rows = [(col.name, cid, (m or {}).get("doc_id"), doc or "", Jsonb(flatten_metadata(dict(m or {}))),
                 store._vec(vec))
                for cid, doc, m, vec in zip(res["ids"], res["documents"], res["metadatas"], res["embeddings"])]
        with store.pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM vs_collections WHERE name = %s", (col.name,))
            conn.execute("INSERT INTO vs_collections (name, kb, embedding_model) VALUES (%s, %s, %s)",
                         (col.name, kb, model))
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO vs_chunks (collection, id, doc_id, text, metadata, embedding) "
                                "VALUES (%s, %s, %s, %s, %s, %s::vector)", rows)
            copied = conn.execute("SELECT count(*) FROM vs_chunks WHERE collection = %s", (col.name,)).fetchone()[0]
        status = "ok" if copied == len(rows) else "MISMATCH"
        print(f"  copied {col.name}: {copied}/{len(rows)} {status}")
        total += copied
    print(f"done: {total} chunks in {len(plan)} collections -> set VECTOR_BACKEND=pgvector and restart the API")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
