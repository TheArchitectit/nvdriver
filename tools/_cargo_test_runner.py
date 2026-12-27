# SPDX-License-Identifier: MIT
"""Process-group-isolated Cargo runner shared by host GPU test scripts."""

import os
import signal
import subprocess

CARGO_TEST_TIMEOUT = 300


def run_cargo_test(cargo, manifest_path, *, timeout=CARGO_TEST_TIMEOUT):
    """Run `cargo test --manifest-path ...` in its own process group with timeout cleanup."""
    cmd = [cargo, "test", "--manifest-path", str(manifest_path)]
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        proc.communicate(timeout=timeout)
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if proc.poll() is None:
            proc.communicate()
        raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
