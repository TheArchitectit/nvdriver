# SPDX-License-Identifier: MIT
"""Process-group-isolated Cargo runner shared by host GPU test scripts."""

import os
import signal
import subprocess
import threading
import time

CARGO_TEST_TIMEOUT = 300
CARGO_KILL_GRACE = 5


def _wait_leader_unreaped(pid, timeout):
    """Wait until pid exits without reaping it; return True if exited, False on timeout."""
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            res = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return True
        if res is not None:
            return True
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.02, remaining))
        else:
            time.sleep(0.02)


def _cleanup_process_group(proc, grace):
    if proc.returncode is not None:
        return
    try:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        _wait_leader_unreaped(proc.pid, grace)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace
        while proc.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                break


def run_cargo_test(cargo, manifest_path, *, timeout=CARGO_TEST_TIMEOUT, grace=CARGO_KILL_GRACE):
    """Run `cargo test --manifest-path ...` in its own process group with timeout cleanup."""
    cmd = [cargo, "test", "--manifest-path", str(manifest_path)]
    in_main = threading.current_thread() is threading.main_thread()
    prev_handlers = {}
    defer_signals = False
    pending_signal = None

    def _raise_signal(signum):
        if signum == signal.SIGTERM:
            raise SystemExit(128 + signal.SIGTERM)
        raise KeyboardInterrupt()

    def _on_signal(signum, _frame):
        nonlocal pending_signal
        if defer_signals:
            pending_signal = signum
            return
        _raise_signal(signum)

    proc = None
    try:
        defer_signals = True
        if in_main:
            for sig in (signal.SIGTERM, signal.SIGINT):
                prev = signal.getsignal(sig)
                if prev is not signal.SIG_IGN:
                    prev_handlers[sig] = prev
                    signal.signal(sig, _on_signal)
        proc = subprocess.Popen(cmd, start_new_session=True)
        defer_signals = False
        if pending_signal is not None:
            _raise_signal(pending_signal)
        if not _wait_leader_unreaped(proc.pid, timeout):
            raise subprocess.TimeoutExpired(cmd, timeout)
        defer_signals = True
        if pending_signal is not None:
            _raise_signal(pending_signal)
        proc.wait()
    except BaseException:
        defer_signals = True
        if proc is not None:
            _cleanup_process_group(proc, grace)
        raise
    finally:
        defer_signals = True
        for sig, prev in prev_handlers.items():
            signal.signal(sig, prev)
    if pending_signal is not None:
        _raise_signal(pending_signal)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
