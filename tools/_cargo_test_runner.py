# SPDX-License-Identifier: MIT
"""Process-group-isolated Cargo runner shared by host GPU test scripts."""

import os
import signal
import subprocess
import threading

CARGO_TEST_TIMEOUT = 300
CARGO_KILL_GRACE = 5


def _cleanup_process_group(proc, grace):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass


def run_cargo_test(cargo, manifest_path, *, timeout=CARGO_TEST_TIMEOUT, grace=CARGO_KILL_GRACE):
    """Run `cargo test --manifest-path ...` in its own process group with timeout cleanup."""
    cmd = [cargo, "test", "--manifest-path", str(manifest_path)]
    install_sigterm = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.getsignal(signal.SIGTERM) if install_sigterm else None
    installed = False

    def _on_sigterm(_signum, _frame):
        raise SystemExit(128 + signal.SIGTERM)

    if install_sigterm and prev_sigterm is not signal.SIG_IGN:
        signal.signal(signal.SIGTERM, _on_sigterm)
        installed = True

    proc = None
    try:
        proc = subprocess.Popen(cmd, start_new_session=True)
        proc.wait(timeout=timeout)
    except BaseException:
        if proc is not None:
            if installed:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            _cleanup_process_group(proc, grace)
        raise
    finally:
        if installed:
            signal.signal(signal.SIGTERM, prev_sigterm)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
