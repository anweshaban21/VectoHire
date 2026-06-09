"""
DB/db.py — Redis-backed candidate store
========================================
Handles loading, storing, and retrieving candidates from Redis.

Usage from app.py:
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'DB'))
    from db import CandidateStore

    store = CandidateStore()
    store.load_from_jsonl("candidates.jsonl")   # one-time ingestion
    candidates = store.get_all()                # fast retrieval
"""

import redis
import json
import gzip
import os
from typing import Generator

# ── Config ────────────────────────────────────────────────────────────────────
REDIS_HOST     = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT     = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB       = int(os.getenv("REDIS_DB", 0))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", None)

KEY_PREFIX     = "candidate:"          # candidate:CAND_0000001
INDEX_KEY      = "candidate:__index__" # Redis Set holding all IDs
META_KEY       = "candidate:__meta__"  # Hash with ingestion metadata


class CandidateStore:
    def __init__(self):
        self.r = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            password=REDIS_PASSWORD,
            decode_responses=True,      # strings, not bytes
        )

    # ── Health ─────────────────────────────────────────────────────────────

    def ping(self) -> bool:
        try:
            return self.r.ping()
        except redis.ConnectionError:
            return False

    # ── Ingestion ──────────────────────────────────────────────────────────

    def load_from_jsonl(self, path: str, batch_size: int = 500,
                        progress_callback=None) -> int:
        """
        Load candidates from a .jsonl or .jsonl.gz file into Redis.
        Each candidate is stored as a JSON string at key  candidate:<id>
        All IDs are tracked in a Redis Set for fast listing.

        Returns the number of candidates loaded.
        Skips re-ingestion if data is already present (use force=True to override).
        """
        if self.is_loaded():
            return self.count()

        opener = gzip.open if path.endswith(".gz") else open
        total  = 0
        pipe   = self.r.pipeline(transaction=False)

        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    c   = json.loads(line)
                    cid = c["candidate_id"]
                    pipe.set(KEY_PREFIX + cid, line)        # raw JSON string
                    pipe.sadd(INDEX_KEY, cid)
                    total += 1

                    if total % batch_size == 0:
                        pipe.execute()
                        pipe = self.r.pipeline(transaction=False)
                        if progress_callback:
                            progress_callback(total)
                except (json.JSONDecodeError, KeyError):
                    continue

        # flush remainder
        pipe.execute()

        # store metadata
        self.r.hset(META_KEY, mapping={
            "source":    os.path.basename(path),
            "count":     total,
            "loaded_at": __import__("datetime").datetime.now().isoformat(),
        })

        return total

    def load_from_uploaded_bytes(self, raw: bytes, filename: str = "candidates.jsonl",
                                  batch_size: int = 500, progress_callback=None) -> int:
        """
        Load candidates from bytes (e.g. Streamlit UploadedFile.read()).
        Supports plain JSONL or gzipped JSONL.
        """
        if self.is_loaded():
            return self.count()

        import io
        if filename.endswith(".gz"):
            f = gzip.open(io.BytesIO(raw), "rt", encoding="utf-8")
        else:
            f = io.StringIO(raw.decode("utf-8"))

        total = 0
        pipe  = self.r.pipeline(transaction=False)

        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                c   = json.loads(line)
                cid = c["candidate_id"]
                pipe.set(KEY_PREFIX + cid, line)
                pipe.sadd(INDEX_KEY, cid)
                total += 1
                if total % batch_size == 0:
                    pipe.execute()
                    pipe = self.r.pipeline(transaction=False)
                    if progress_callback:
                        progress_callback(total)
            except (json.JSONDecodeError, KeyError):
                continue

        pipe.execute()
        f.close()

        self.r.hset(META_KEY, mapping={
            "source":    filename,
            "count":     total,
            "loaded_at": __import__("datetime").datetime.now().isoformat(),
        })
        return total

    # ── Retrieval ──────────────────────────────────────────────────────────

    def get_all(self, batch_size: int = 1000) -> Generator[dict, None, None]:
        """
        Yield all candidate dicts. Streams in batches — memory-safe for 100K.
        """
        ids = list(self.r.smembers(INDEX_KEY))
        for i in range(0, len(ids), batch_size):
            batch_keys = [KEY_PREFIX + cid for cid in ids[i:i+batch_size]]
            values     = self.r.mget(batch_keys)
            for v in values:
                if v:
                    yield json.loads(v)

    def get_by_id(self, candidate_id: str) -> dict | None:
        """Fetch a single candidate by ID."""
        raw = self.r.get(KEY_PREFIX + candidate_id)
        return json.loads(raw) if raw else None

    def get_many(self, candidate_ids: list[str]) -> list[dict]:
        """Fetch multiple candidates by ID in one round-trip."""
        keys   = [KEY_PREFIX + cid for cid in candidate_ids]
        values = self.r.mget(keys)
        return [json.loads(v) for v in values if v]

    # ── Metadata ───────────────────────────────────────────────────────────

    def count(self) -> int:
        return self.r.scard(INDEX_KEY)

    def is_loaded(self) -> bool:
        return self.r.exists(INDEX_KEY) and self.count() > 0

    def meta(self) -> dict:
        return self.r.hgetall(META_KEY)

    # ── Maintenance ────────────────────────────────────────────────────────

    def flush(self):
        """Delete all candidate data from Redis (use with care)."""
        ids  = list(self.r.smembers(INDEX_KEY))
        keys = [KEY_PREFIX + cid for cid in ids] + [INDEX_KEY, META_KEY]
        if keys:
            self.r.delete(*keys)

    def reload(self, path: str, **kwargs) -> int:
        """Force a fresh reload: flush then ingest."""
        self.flush()
        return self.load_from_jsonl(path, **kwargs)