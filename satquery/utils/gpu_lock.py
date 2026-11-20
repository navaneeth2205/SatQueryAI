"""
SatQuery AI - Shared GPU Lock & Concurrency Manager for RTX 2050.

Enforces exclusive GPU access across parallel optimization specialists.
Only one GPU-intensive process may run at any time, preventing CUDA Out-of-Memory
exceptions on the local 4,096 MB VRAM budget.
"""

from __future__ import annotations
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional, Dict, Any


LOCK_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "parallel_optimization" / "locks"
LOCK_FILE = LOCK_DIR / "gpu.lock"


class GPULock:
    def __init__(
        self,
        specialist_id: str,
        timeout_sec: float = 3600.0,
        poll_interval: float = 2.0,
        hardware_target: str = "NVIDIA GeForce RTX 2050 (4096 MB)"
    ):
        self.specialist_id = specialist_id
        self.timeout_sec = timeout_sec
        self.poll_interval = poll_interval
        self.hardware_target = hardware_target
        self.acquired = False
        LOCK_DIR.mkdir(parents=True, exist_ok=True)

    def _is_pid_alive(self, pid: int) -> bool:
        if pid <= 0:
            return False
        if sys.platform == "win32":
            import ctypes
            kernel32 = ctypes.windll.kernel32
            SYNCHRONIZE = 0x00100000
            process = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
            if process != 0:
                kernel32.CloseHandle(process)
                return True
            return False
        else:
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False

    def acquire(self) -> bool:
        start_time = time.time()
        print(f"[{self.specialist_id}] Requesting GPU Lock for {self.hardware_target}...")
        
        while time.time() - start_time < self.timeout_sec:
            if LOCK_FILE.exists():
                try:
                    with open(LOCK_FILE, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    pid = data.get("pid")
                    holder = data.get("specialist_id")
                    
                    if holder == self.specialist_id and pid == os.getpid():
                        self.acquired = True
                        print(f"[{self.specialist_id}] GPU Lock already held re-entrantly.")
                        return True

                    if not self._is_pid_alive(pid):
                        print(f"[{self.specialist_id}] Stale lock detected (holder={holder}, pid={pid}). Reclaiming lock.")
                        try:
                            LOCK_FILE.unlink()
                        except Exception:
                            pass
                    else:
                        elapsed = time.time() - start_time
                        print(f"[{self.specialist_id}] GPU busy (held by '{holder}' PID={pid}). Waiting... ({elapsed:.1f}s elapsed)")
                        time.sleep(self.poll_interval)
                        continue
                except Exception as e:
                    print(f"[{self.specialist_id}] Warning reading lock file: {e}")
                    time.sleep(self.poll_interval)
                    continue

            # Attempt atomic creation
            try:
                fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                payload = {
                    "specialist_id": self.specialist_id,
                    "pid": os.getpid(),
                    "acquired_at": datetime.now(timezone.utc).isoformat(),
                    "hardware_target": self.hardware_target,
                    "max_vram_mb": 4096
                }
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                self.acquired = True
                print(f"[{self.specialist_id}] GPU Lock successfully acquired! Exclusive access granted.")
                return True
            except FileExistsError:
                time.sleep(self.poll_interval)
            except Exception as e:
                print(f"[{self.specialist_id}] Error acquiring lock: {e}")
                time.sleep(self.poll_interval)

        raise TimeoutError(f"[{self.specialist_id}] Failed to acquire GPU Lock within {self.timeout_sec}s timeout.")

    def release(self) -> None:
        if not self.acquired:
            return
        if LOCK_FILE.exists():
            try:
                with open(LOCK_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("specialist_id") == self.specialist_id:
                    LOCK_FILE.unlink()
                    print(f"[{self.specialist_id}] GPU Lock released.")
                else:
                    print(f"[{self.specialist_id}] Warning: lock held by {data.get('specialist_id')}, not releasing.")
            except Exception as e:
                print(f"[{self.specialist_id}] Error releasing lock: {e}")
        self.acquired = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


@contextmanager
def acquire_gpu(specialist_id: str, timeout_sec: float = 3600.0) -> Generator[GPULock, None, None]:
    lock = GPULock(specialist_id=specialist_id, timeout_sec=timeout_sec)
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()
