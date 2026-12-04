"""共享队列原语:四桶 → 原子认领 → 状态迁移(2026-10-13 三合一)。

univariate / cindex / search 三个后端共用本模块的机制层;conf 命名模式与
job_key 哈希材料由各调用方传入(保持各自 argv 语义),机制只写一份:

  * ensure_dirs        四桶建目录
  * dump_job/load_job  O_EXCL 写 / 读 conf(JSON)
  * claim              按文件名模式原子认领 queue/ → running/(os.rename),
                       并在 conf 上盖章 claimed_at / claimed_pid / cuda_visible_devices
                       (claimed_pid 是死进程回收的依据,三后端统一有)
  * move / mark_done / mark_failed / release  状态迁移(os.replace)
  * count              按模式数桶
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

BUCKETS = ("queue", "running", "done", "failed")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def json_dumps(payload: dict) -> str:
    def _default(obj):
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"not json serializable: {type(obj)}")

    return json.dumps(payload, ensure_ascii=False, indent=2, default=_default) + "\n"


def job_key_from_payload(payload: dict, skip_keys: set[str]) -> str:
    """job_key = 排除 skip 键后的 payload 排序 JSON 的 sha1 前 12 位。

    skip 键(workers/device/queue_root 等本地参数)不进哈希,保证同一实验
    配置在任何机器/并发数下同键;dataset/landmark 也不进(它们在文件名里)。
    """
    material = {key: payload[key] for key in sorted(payload) if key not in skip_keys}
    blob = json.dumps(material, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def ensure_dirs(root: Path) -> Path:
    root = Path(root)
    for name in BUCKETS:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def dump_job(path: Path, payload: dict) -> bool:
    """O_EXCL 写 conf;已存在返回 False(幂等 enqueue 的基础)。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json_dumps(payload))
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return True


def load_job(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def existing_job(root: Path, name: str) -> Path | None:
    for bucket in BUCKETS:
        candidate = Path(root) / bucket / name
        if candidate.exists():
            return candidate
    return None


def _stamp_claimed(dest: Path) -> None:
    """认领盖章 claimed_at / claimed_pid / cuda_visible_devices;非 JSON conf 跳过。

    JSON 路径用"临时文件 + os.replace"原子替换:并发盖章(多 run 抢同一 conf)时
    文件永不会处于半写状态。tmp 名含线程 id:同进程多线程盖章不互踩。
    """
    import threading

    try:
        job = load_job(dest)
        job["claimed_at"] = now_utc()
        job["claimed_pid"] = os.getpid()
        job["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        tmp = dest.with_name(f"{dest.name}.stamp_tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json_dumps(job), encoding="utf-8")
        os.replace(tmp, dest)
    except (json.JSONDecodeError, OSError):
        # 非 JSON conf(cindex 的 bash 风格文本):以注释行盖章(被 bash source 忽略,
        # 但 _recover_stale_running 可解析 claimed_pid 做死进程回收)。
        if not dest.exists():
            return          # 已被并发认领者移走,不凭空新建文件
        with dest.open("a", encoding="utf-8") as handle:
            handle.write(
                f"# claimed_at={now_utc()}\n"
                f"# claimed_pid={os.getpid()}\n"
                f"# cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '')}\n"
            )


def _stamped_copy(src: Path) -> Path:
    """读 src 生成带认领章的副本(同目录,名字含 pid+线程 id),不碰原件。

    章在认领原子步之前已写入副本内容 → running/ 内永远不会出现未盖章 conf。
    JSON conf:原 JSON + 章字段;bash conf(cindex):原文本 + 注释行。
    """
    import threading

    text = src.read_text(encoding="utf-8")
    try:
        job = json.loads(text)
        job["claimed_at"] = now_utc()
        job["claimed_pid"] = os.getpid()
        job["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        text = json_dumps(job)
    except (json.JSONDecodeError, OSError):
        text = (text.rstrip("\n") + "\n"
                f"# claimed_at={now_utc()}\n"
                f"# claimed_pid={os.getpid()}\n"
                f"# cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '')}\n")
    tmp = src.with_name(f"{src.name}.claim_tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    return tmp


def _claimed_text(src: Path) -> str | None:
    try:
        text = src.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        job = json.loads(text)
        job["claimed_at"] = now_utc()
        job["claimed_pid"] = os.getpid()
        job["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        return json_dumps(job)
    except (json.JSONDecodeError, OSError):
        return (text.rstrip("\n") + "\n"
                f"# claimed_at={now_utc()}\n"
                f"# claimed_pid={os.getpid()}\n"
                f"# cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '')}\n")


def _rename_claim(src: Path, dest: Path) -> Path | None:
    """Exclusive-create claim; a stale temporary copy can never be relinked.

    The previous stamped-copy + os.link implementation could create a second
    claim if the first claimant moved running/ to done/ between the loser's
    ``src.exists()`` check and its link.  O_CREAT|O_EXCL makes the running file
    itself the lock; after acquiring it we verify the queue source still
    exists.  If the winner already removed it, we remove our new running file
    and report no claim.
    """
    if dest.exists():
        return None
    if not src.exists():
        return None
    text = _claimed_text(src)
    if text is None:
        return None
    try:
        fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return None
    except OSError:
        return None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError:
        dest.unlink(missing_ok=True)
        return None
    # The winner may have moved running/ to done/ while we were writing.
    # In that case this running file is ours alone; remove it and skip.
    if not src.exists():
        dest.unlink(missing_ok=True)
        return None
    src.unlink(missing_ok=True)
    return dest


def queue_lock(root: Path):
    """Cross-process mutex for claim publication and stale-run recovery."""
    import contextlib
    import fcntl

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".queue.lock"

    @contextlib.contextmanager
    def _held():
        with lock_path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    return _held()


def claim(root: Path, pattern: str) -> Path | None:
    """按文件名模式从 queue/ 原子认领一个 conf 到 running/。

    pattern 例:"981369e69510__"(univariate job_key 前缀)、"work_lm0_…"(cindex 语义名)。
    认领后盖章 claimed_at / claimed_pid / cuda_visible_devices。
    """
    root = ensure_dirs(root)
    queue_dir = root / "queue"
    running_dir = root / "running"
    with queue_lock(root):
        for src in sorted(queue_dir.glob(f"{pattern}*.conf")):
            claimed = _rename_claim(src, running_dir / src.name)
            if claimed is not None:
                return claimed
    return None



def move(path: Path, bucket: str) -> Path:
    path = Path(path)
    dest = path.parent.parent / bucket / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != dest.resolve():
        os.replace(path, dest)
    return dest


def mark_done(path: Path) -> Path:
    return move(path, "done")


def mark_failed(path: Path, error: str | None = None) -> Path:
    dest = move(path, "failed")
    if error:
        dest.with_suffix(".err").write_text(str(error).rstrip() + "\n", encoding="utf-8")
    return dest


def release(path: Path) -> Path:
    return move(path, "queue")


def count(root: Path, bucket: str, pattern: str = "*") -> int:
    if pattern in ("", "*"):
        return len(list((Path(root) / bucket).glob("*.conf")))
    return len(list((Path(root) / bucket).glob(f"{pattern}*.conf")))
