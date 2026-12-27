#!/usr/bin/env python3
"""Offline regression tests for process-group cleanup in tools/oracle_display_advanced_e2e.py."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/oracle_display_advanced_e2e.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("oracle_display_advanced_e2e", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wait_pid_file(path: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return int(text)
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for PID file {path}")


def _wait_pid_gone(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def _write_fake_cargo_with_detached_descendant(
    directory: Path, leader_pid_file: Path, desc_pid_file: Path
) -> Path:
    desc_code = (
        f"import os, pathlib, signal, time; "
        f"signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(desc_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
        f"time.sleep(60)"
    )
    script = directory / "fake_cargo.py"
    script.write_text(
        f"#!{sys.executable}\n"
        f"import os, pathlib, signal, subprocess, sys, time\n"
        f"subprocess.Popen(\n"
        f"    [sys.executable, '-c', {desc_code!r}],\n"
        f"    stdout=subprocess.DEVNULL,\n"
        f"    stderr=subprocess.DEVNULL,\n"
        f")\n"
        f"signal.signal(signal.SIGTERM, lambda *_: os._exit(0))\n"
        f"pathlib.Path({str(leader_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        f"time.sleep(60)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


class OracleDisplayAdvancedE2eCleanupTests(unittest.TestCase):
    def test_timeout_kills_descendant_ignoring_sigterm_with_closed_pipes(self) -> None:
        mod = _load_mod()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            leader_pid_file = tmp_path / "leader.pid"
            desc_pid_file = tmp_path / "desc.pid"
            fake = _write_fake_cargo_with_detached_descendant(tmp_path, leader_pid_file, desc_pid_file)
            real_popen = subprocess.Popen
            received_timeouts: list[float | None] = []

            def wait_ready_then_timeout(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                orig_comm = proc.communicate

                def bounded_comm(input=None, timeout=None):
                    received_timeouts.append(timeout)
                    _wait_pid_file(leader_pid_file)
                    _wait_pid_file(desc_pid_file)
                    proc.communicate = orig_comm
                    return orig_comm(input=input, timeout=0.05)

                proc.communicate = bounded_comm
                return proc

            with (
                mock.patch.object(mod, "_resolve_cargo", return_value=str(fake)),
                mock.patch.object(mod.subprocess, "Popen", side_effect=wait_ready_then_timeout),
            ):
                res = mod.check_e2e_boot_to_kms_rust()

            self.assertEqual(received_timeouts, [mod.CARGO_TEST_TIMEOUT])
            self.assertFalse(res["passed"])
            self.assertEqual(res["diffs"], [{"timeout_seconds": mod.CARGO_TEST_TIMEOUT}])
            self.assertTrue(_wait_pid_gone(_wait_pid_file(leader_pid_file)))
            self.assertTrue(
                _wait_pid_gone(_wait_pid_file(desc_pid_file)),
                "descendant ignoring SIGTERM with closed pipes must be killed by SIGKILL",
            )

    def test_keyboard_interrupt_kills_descendant_ignoring_sigterm(self) -> None:
        mod = _load_mod()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            leader_pid_file = tmp_path / "leader.pid"
            desc_pid_file = tmp_path / "desc.pid"
            fake = _write_fake_cargo_with_detached_descendant(tmp_path, leader_pid_file, desc_pid_file)
            real_popen = subprocess.Popen

            def wait_ready_then_interrupt(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                orig_comm = proc.communicate

                def interrupting_comm(input=None, timeout=None):
                    _wait_pid_file(leader_pid_file)
                    _wait_pid_file(desc_pid_file)
                    proc.communicate = orig_comm
                    raise KeyboardInterrupt()

                proc.communicate = interrupting_comm
                return proc

            with (
                mock.patch.object(mod, "_resolve_cargo", return_value=str(fake)),
                mock.patch.object(mod.subprocess, "Popen", side_effect=wait_ready_then_interrupt),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    mod.check_e2e_boot_to_kms_rust()

            self.assertTrue(_wait_pid_gone(_wait_pid_file(leader_pid_file)))
            self.assertTrue(
                _wait_pid_gone(_wait_pid_file(desc_pid_file)),
                "descendant ignoring SIGTERM must be killed on KeyboardInterrupt",
            )


if __name__ == "__main__":
    unittest.main()
