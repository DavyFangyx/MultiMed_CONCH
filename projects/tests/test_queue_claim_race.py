"""queue_core claim 竞态回归(2026-11-27 双认领实锤后的修复验证)。

旧实现 rename→盖章 两步间,recover 会把无 claimed_pid 的 running conf 放回 queue,
导致同一 conf 被两个 run 进程各认领一次。修复 = 先盖章(queue/ 内)再 rename,
running/ 内永远不存在未盖章 conf。
"""

import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from queue_core import claim, ensure_dirs, load_job  # noqa: E402


def _write_conf(root: Path, name: str) -> Path:
    queue = ensure_dirs(root) / "queue"
    path = queue / name
    path.write_text(json.dumps({"job_key": "k", "args": {"x": 1}}), encoding="utf-8")
    return path


def test_single_conf_never_double_claimed(tmp_path):
    """多线程同时抢同一个 conf:恰好一个赢家,且赢家 conf 必有 claimed_pid。"""
    root = tmp_path / "queue_root"
    _write_conf(root, "abc123__TCGA-X__landmark_0.conf")

    winners = []
    barrier = threading.Barrier(8)

    def racer():
        barrier.wait()
        got = claim(root, "")
        if got is not None:
            winners.append(got)

    threads = [threading.Thread(target=racer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(winners) == 1, f"双认领: {len(winners)} 个赢家"
    running = root / "running" / "abc123__TCGA-X__landmark_0.conf"
    assert running.exists()
    job = load_job(running)
    assert int(job.get("claimed_pid") or 0) > 0
    assert not (root / "queue" / "abc123__TCGA-X__landmark_0.conf").exists()


def test_concurrent_stamps_never_corrupt_json(tmp_path):
    """并发盖章同一 JSON conf:内容始终可解析(原子替换写)。"""
    from queue_core import _stamp_claimed

    root = tmp_path / "queue_root"
    path = _write_conf(root, "dup__TCGA-X__landmark_0.conf")

    def stamper():
        for _ in range(50):
            _stamp_claimed(path)

    threads = [threading.Thread(target=stamper) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    job = json.loads(path.read_text(encoding="utf-8"))
    assert int(job.get("claimed_pid") or 0) > 0
    assert "args" in job


def test_stamp_does_not_recreate_moved_file(tmp_path):
    """盖章时文件已被并发者移走:不凭空新建文件(bash 分支的防复制造假)。"""
    from queue_core import _stamp_claimed

    root = tmp_path / "queue_root"
    queue = ensure_dirs(root) / "queue"
    src = queue / "gone__TCGA-X__landmark_0.conf"
    src.write_text("RUN_NAME='x'", encoding="utf-8")
    _stamp_claimed(src)
    assert src.exists() and "# claimed_pid=" in src.read_text(encoding="utf-8")
    src.unlink()
    _stamp_claimed(src)   # 不存在 → 不新建
    assert not src.exists()


def test_late_claim_cannot_recreate_after_running_moved(tmp_path, monkeypatch):
    """先领取者已把 running 移到 done 后，后领取者不能凭预读副本再次落位。"""
    import queue_core
    from queue_core import _rename_claim

    root = tmp_path / "queue_root"
    src = _write_conf(root, "late__TCGA-X__landmark_0.conf")
    (root / "running").mkdir(exist_ok=True)
    (root / "done").mkdir(exist_ok=True)
    dest = root / "running" / src.name
    read_event = threading.Event()
    claimed_event = threading.Event()
    original = queue_core._claimed_text

    def controlled(path):
        text = original(path)
        if threading.current_thread().name == "late":
            read_event.set()
            claimed_event.wait(5)
        return text

    monkeypatch.setattr(queue_core, "_claimed_text", controlled)
    result = {}

    def fast():
        result["fast"] = _rename_claim(src, dest)
        dest.rename(root / "done" / dest.name)
        read_event.wait(5)
        claimed_event.set()

    def late():
        read_event.wait(5)
        result["late"] = _rename_claim(src, dest)

    fast_thread = threading.Thread(target=fast, name="fast")
    late_thread = threading.Thread(target=late, name="late")
    late_thread.start()
    read_event.wait(5)
    fast_thread.start()
    fast_thread.join()
    late_thread.join()

    assert result["fast"] is not None
    assert result["late"] is None
    assert not dest.exists()
    assert (root / "done" / src.name).exists()


def test_recovery_cannot_move_partially_written_claim(tmp_path, monkeypatch):
    """running 文件已建但尚未写入 claimed_pid 时，回收器必须被互斥锁挡住。"""
    import os
    import queue_core

    scripts = ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from exp_queue import _recover_stale_running

    root = tmp_path / "queue_root"
    _write_conf(root, "partial__TCGA-X__landmark_0.conf")
    entered = threading.Event()
    release = threading.Event()
    original = os.fdopen
    result = {}

    def delayed_fdopen(fd, *args, **kwargs):
        entered.set()
        release.wait(5)
        return original(fd, *args, **kwargs)

    monkeypatch.setattr(queue_core.os, "fdopen", delayed_fdopen)

    def claimant():
        result["claim"] = claim(root, "")

    def recover():
        result["recovered"] = _recover_stale_running(root)

    claimant_thread = threading.Thread(target=claimant)
    claimant_thread.start()
    assert entered.wait(5)
    running = list((root / "running").glob("*.conf"))
    assert running and running[0].read_text(encoding="utf-8") == ""
    recovery_thread = threading.Thread(target=recover)
    recovery_thread.start()
    time.sleep(0.1)
    assert running[0].exists(), "recovery must wait for claim publication"
    release.set()
    claimant_thread.join()
    recovery_thread.join()
    assert result["claim"] is not None
    assert result["recovered"] == 0
    assert running[0].exists()
    assert not (root / "queue" / running[0].name).exists()
