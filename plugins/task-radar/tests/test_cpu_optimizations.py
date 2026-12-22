"""Unit tests for CPU optimization fast-paths, binding cache, and SnapshotCache change detection."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PLUGIN_DIR = Path(__file__).resolve().parent.parent
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

import collector  # noqa: E402
import server  # noqa: E402


def _make_collie_fixture(
    tmp_path: Path,
    *,
    workers: List[Dict[str, Any]],
    entries: List[Dict[str, Any]],
    kv: Optional[Dict[str, Any]] = None,
) -> Path:
    collie_dir = tmp_path / ".collie"
    collie_dir.mkdir(parents=True, exist_ok=True)
    db_path = collie_dir / "herd.db"

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
        conn.execute(
            "CREATE TABLE workers (name TEXT PRIMARY KEY, created_at INTEGER, label TEXT, origin_entry TEXT, data TEXT)"
        )
        conn.execute(
            "CREATE TABLE entries (id TEXT PRIMARY KEY, n INTEGER, at INTEGER, thread TEXT, topic TEXT, data TEXT)"
        )
        conn.execute(
            "CREATE TABLE triggers (id TEXT PRIMARY KEY, n INTEGER, at INTEGER, status TEXT, source TEXT, thread TEXT, data TEXT)"
        )
        conn.execute("CREATE TABLE timers (id TEXT PRIMARY KEY, data TEXT)")
        conn.execute(
            "CREATE TABLE approval_tokens (entry_id TEXT PRIMARY KEY, status TEXT, expires_at INTEGER)"
        )
        for k, v in (kv or {}).items():
            conn.execute(
                "INSERT INTO kv (k, v) VALUES (?, ?)",
                (k, json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v),
            )
        for w in workers:
            conn.execute(
                "INSERT INTO workers (name, created_at, label, origin_entry, data) VALUES (?, ?, ?, ?, ?)",
                (
                    w["name"],
                    int(w.get("created_at_ts", 1700000000)),
                    w.get("label", w["name"]),
                    w.get("origin_entry", ""),
                    json.dumps(w["data"], ensure_ascii=False),
                ),
            )
        for e in entries:
            conn.execute(
                "INSERT INTO entries (id, n, at, thread, topic, data) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    e["id"],
                    int(e["n"]),
                    int(e["at"]),
                    e.get("thread", "chat:main"),
                    e.get("topic", ""),
                    json.dumps(e["data"], ensure_ascii=False),
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return collie_dir


class _CountingConn:
    """Wrapper around sqlite3.Connection that counts execute() calls."""

    def __init__(self, real_conn: sqlite3.Connection) -> None:
        self._conn = real_conn
        self.execute_calls = 0

    def execute(self, sql: str, params: Any = ()) -> sqlite3.Cursor:
        self.execute_calls += 1
        return self._conn.execute(sql, params)


def test_bind_fast_path_zero_sql_and_zero_regex_when_no_active_empty_worker(tmp_path: Path) -> None:
    collector.clear_collector_caches()
    now = 1_700_050_000.0
    collie_dir = _make_collie_fixture(
        tmp_path,
        workers=[],
        entries=[
            {
                "id": "e1",
                "n": 1,
                "at": int(now - 500),
                "topic": "老任务话题",
                "data": {"id": "e1", "role": "collie", "topic": "老任务话题", "text": "派出 `hub-old-gone`"},
            }
        ],
    )
    db_path = collie_dir / "herd.db"
    real_conn = collector.open_herd_db_readonly(db_path)
    assert real_conn is not None
    try:
        counting_conn = _CountingConn(real_conn)
        # Case 1: active worker HAS a topic, only finished worker has empty topic (not in recent_topic_messages)
        raw_workers = [
            {"name": "hub-active-topicked", "state": "flying", "topic": "已有话题", "_created_ts": now - 10},
            {"name": "hub-old-gone", "state": "home", "topic": "", "_created_ts": now - 100},
        ]
        stats: Dict[str, Any] = {}
        worker_to_topic: Dict[str, str] = {"hub-active-topicked": "已有话题"}
        collector._bind_untopicked_workers_from_messages(
            raw_workers,
            worker_to_topic,
            [],
            cutoff_ts=now - 86400,
            conn=counting_conn,  # type: ignore[arg-type]
            entry_cols={"id", "n", "at", "topic", "data"},
            db_path=db_path,
            cache_stats=stats,
        )
        assert counting_conn.execute_calls == 0
        assert stats["sql_queries"] == 0
        assert stats["regex_scans"] == 0
        assert stats["active_empty_count"] == 0
        assert stats["cache_hit"] is False

        # Second call hits cache with zero SQL and zero scans
        stats2: Dict[str, Any] = {}
        raw_workers2 = [
            {"name": "hub-active-topicked", "state": "flying", "topic": "已有话题", "_created_ts": now - 10},
            {"name": "hub-old-gone", "state": "home", "topic": "", "_created_ts": now - 100},
        ]
        collector._bind_untopicked_workers_from_messages(
            raw_workers2,
            dict(worker_to_topic),
            [],
            cutoff_ts=now - 86400,
            conn=counting_conn,  # type: ignore[arg-type]
            entry_cols={"id", "n", "at", "topic", "data"},
            db_path=db_path,
            cache_stats=stats2,
        )
        assert counting_conn.execute_calls == 0
        assert stats2["cache_hit"] is True
    finally:
        real_conn.close()


def test_bind_cache_hit_and_invalidation_for_active_empty_topic_worker(tmp_path: Path) -> None:
    collector.clear_collector_caches()
    now = 1_700_050_000.0
    collie_dir = _make_collie_fixture(
        tmp_path,
        workers=[],
        entries=[
            {
                "id": "e1",
                "n": 1,
                "at": int(now - 2000),
                "topic": "缓存绑定目标话题",
                "data": {
                    "id": "e1",
                    "role": "collie",
                    "topic": "缓存绑定目标话题",
                    "text": "已派出 `hub-empty-active-01` 处理排查。",
                },
            }
        ],
    )
    db_path = collie_dir / "herd.db"
    real_conn = collector.open_herd_db_readonly(db_path)
    assert real_conn is not None
    try:
        counting_conn = _CountingConn(real_conn)
        w1 = [{"name": "hub-empty-active-01", "state": "flying", "topic": "", "_created_ts": now - 2010}]
        w2t1: Dict[str, str] = {}
        stats1: Dict[str, Any] = {}
        res1 = collector._bind_untopicked_workers_from_messages(
            w1,
            w2t1,
            [],  # force Pass B SQL lookup
            cutoff_ts=now - 86400,
            conn=counting_conn,  # type: ignore[arg-type]
            entry_cols={"id", "n", "at", "topic", "data"},
            db_path=db_path,
            cache_ttl_sec=5.0,
            cache_stats=stats1,
        )
        assert res1 == {"hub-empty-active-01": "缓存绑定目标话题"}
        assert w1[0]["topic"] == "缓存绑定目标话题"
        assert counting_conn.execute_calls == 1
        assert stats1["cache_hit"] is False

        # Second call with unchanged herd.db / herd.db-wal hits cache -> 0 additional SQL queries
        w2 = [{"name": "hub-empty-active-01", "state": "flying", "topic": "", "_created_ts": now - 2010}]
        w2t2: Dict[str, str] = {}
        stats2: Dict[str, Any] = {}
        res2 = collector._bind_untopicked_workers_from_messages(
            w2,
            w2t2,
            [],
            cutoff_ts=now - 86400,
            conn=counting_conn,  # type: ignore[arg-type]
            entry_cols={"id", "n", "at", "topic", "data"},
            db_path=db_path,
            cache_ttl_sec=5.0,
            cache_stats=stats2,
        )
        assert res2 == {"hub-empty-active-01": "缓存绑定目标话题"}
        assert w2[0]["topic"] == "缓存绑定目标话题"
        assert counting_conn.execute_calls == 1
        assert stats2["cache_hit"] is True
        assert stats2["sql_queries"] == 0

        # Simulate a newer mention written to herd.db -> DB mtime/size changes -> cache invalidates immediately
        wr = sqlite3.connect(str(db_path))
        try:
            wr.execute(
                "INSERT INTO entries (id, n, at, thread, topic, data) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    "e2",
                    2,
                    int(now - 50),
                    "chat:main",
                    "新迁入话题",
                    json.dumps(
                        {
                            "id": "e2",
                            "role": "collie",
                            "topic": "新迁入话题",
                            "text": "最新核查：`hub-empty-active-01` 已转入新话题。",
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
            wr.commit()
        finally:
            wr.close()
        # Bump mtime explicitly in case filesystem timestamp granularity is coarse
        st = os.stat(db_path)
        os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        w3 = [{"name": "hub-empty-active-01", "state": "flying", "topic": "", "_created_ts": now - 2010}]
        w2t3: Dict[str, str] = {}
        stats3: Dict[str, Any] = {}
        res3 = collector._bind_untopicked_workers_from_messages(
            w3,
            w2t3,
            [],
            cutoff_ts=now - 86400,
            conn=counting_conn,  # type: ignore[arg-type]
            entry_cols={"id", "n", "at", "topic", "data"},
            db_path=db_path,
            cache_ttl_sec=5.0,
            cache_stats=stats3,
        )
        assert res3 == {"hub-empty-active-01": "新迁入话题"}
        assert w3[0]["topic"] == "新迁入话题"
        assert counting_conn.execute_calls == 2
        assert stats3["cache_hit"] is False
    finally:
        real_conn.close()


def test_snapshot_cache_serves_cached_when_sources_unchanged_and_refreshes_on_change(tmp_path: Path) -> None:
    collector.clear_collector_caches()
    now = time.time()
    collie_dir = _make_collie_fixture(
        tmp_path,
        workers=[
            {
                "name": "demo-worker-live-1",
                "created_at_ts": int(now - 120),
                "data": {
                    "name": "demo-worker-live-1",
                    "kind": "demo-agent",
                    "status": "working",
                    "topic": "cache-test-topic",
                    "session": "sess_001",
                },
            }
        ],
        entries=[
            {
                "id": "e10",
                "n": 10,
                "at": int(now - 100),
                "topic": "cache-test-topic",
                "data": {"id": "e10", "role": "collie", "topic": "cache-test-topic", "text": "hello"},
            }
        ],
    )
    tr_file = collie_dir / "transcripts" / "demo-agent" / "sess_001.jsonl"
    tr_file.parent.mkdir(parents=True, exist_ok=True)
    tr_file.write_text('{"ev": 1}\n', encoding="utf-8")

    data_dir = tmp_path / "task-radar-data"
    reg = server.TopicColorRegistry(data_dir=data_dir)
    cache = server.SnapshotCache(
        collie_dir,
        ttl_sec=0.05,
        unchanged_ttl_sec=5.0,
        color_registry=reg,
    )

    snap1, fp1, json1, bytes1 = cache.get_serialized(force=False)
    assert cache.refresh_count == 1
    assert json1.encode("utf-8") == bytes1
    assert any(t["topic"] == "cache-test-topic" for t in snap1["topics"])

    # Wait past short ttl_sec (0.05s) while staying well inside unchanged_ttl_sec (5.0s)
    time.sleep(0.08)
    snap2, fp2, json2, bytes2 = cache.get_serialized(force=False)
    assert cache.refresh_count == 1
    assert cache.cache_hit_count >= 1
    assert fp2 == fp1
    assert bytes2 is bytes1
    assert json2 is json1
    assert snap2 is snap1

    # Touching active worker transcript file triggers immediate refresh after ttl_sec
    tr_file.write_text('{"ev": 1}\n{"ev": 2}\n', encoding="utf-8")
    st_tr = os.stat(tr_file)
    os.utime(tr_file, ns=(st_tr.st_atime_ns, st_tr.st_mtime_ns + 2_000_000))
    time.sleep(0.06)
    snap3, _fp3, _json3, _bytes3 = cache.get_serialized(force=False)
    assert cache.refresh_count == 2
    assert snap3 is not snap1


def test_redact_text_preserves_all_secret_redactions() -> None:
    cases = [
        ("https://alice:s3cr3tpass@example.com/api", "https://[REDACTED]@example.com/api"),
        ("GET https://x.test/cb?jwt=abcdef123456&ok=1", "GET https://x.test/cb?jwt=[REDACTED]&ok=1"),
        ("Header Bearer abcdef1234567890 done", "Header Bearer [REDACTED] done"),
        ("OpenAI sk-1234567890abcdef and ghp_1234567890abcdef1234", "OpenAI [REDACTED] and [REDACTED]"),
        ("JWT eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.sig12345678", "JWT [REDACTED_JWT]"),
        ("config api_key=my_super_secret_value_123", "config api_key=[REDACTED]"),
        ("B=2 p=0.50 SNR>=44.2 dB", "B=2 p=0.50 SNR>=44.2 dB"),
    ]
    for raw, expected in cases:
        assert collector.redact_text(raw, max_len=200) == expected
    # Also verify exact parity against unconditional _SECRET_PATTERNS loop
    for raw, _ in cases:
        t = " ".join(raw.split())
        for pat, repl in collector._SECRET_PATTERNS:
            t = pat.sub(repl, t)
        assert collector.redact_text(raw, max_len=200) == t.lstrip("*#>-` ").strip()
