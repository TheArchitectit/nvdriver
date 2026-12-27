#!/usr/bin/env python3
"""Offline tests for portable Cargo discovery and import safety in
test_gpu_acr_bootstrap, test_gpu_falcon_boot_parent, and test_gpu_wpr_shadow.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _write_fake_cargo(directory: Path, body: str) -> Path:
    script = directory / "fake_cargo.py"
    script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    script.chmod(0o755)
    return script


def _write_surviving_descendant_cargo(
    directory: Path, leader_pid_file: Path, desc_pid_file: Path
) -> Path:
    desc_code = (
        f"import os, pathlib, signal, time; "
        f"signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(desc_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
        f"time.sleep(60)"
    )
    return _write_fake_cargo(
        directory,
        f"""
import os, pathlib, signal, subprocess, sys, time
subprocess.Popen([sys.executable, "-c", {desc_code!r}])
def _exit_now(_sig, _frame):
    os._exit(0)
signal.signal(signal.SIGTERM, _exit_now)
pathlib.Path({str(leader_pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
time.sleep(60)
""",
    )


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


class CargoTestRunnersTest(unittest.TestCase):
    def test_python_runners_are_import_safe_and_resolve_cargo_portably(self):
        for rel in (
            "tools/test_gpu_acr_bootstrap.py",
            "tools/test_gpu_falcon_boot_parent.py",
            "tools/test_gpu_wpr_shadow.py",
        ):
            mod = _load(Path(rel).stem, rel)
            self.assertTrue(callable(mod.main))
            with mock.patch.dict(os.environ, {"CARGO": "/custom/cargo"}, clear=True):
                self.assertEqual(mod.find_cargo(), "/custom/cargo")
            with tempfile.TemporaryDirectory() as tmp:
                fake = Path(tmp) / "bin/cargo"
                fake.parent.mkdir(parents=True)
                fake.write_text("", encoding="utf-8")
                fake.chmod(0o755)
                with (
                    mock.patch.dict(os.environ, {"CARGO_HOME": tmp}, clear=True),
                    mock.patch.object(shutil, "which", return_value=None),
                    mock.patch.object(Path, "home", side_effect=RuntimeError("no home")),
                ):
                    self.assertEqual(mod.find_cargo(), str(fake))
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(shutil, "which", return_value=None),
                mock.patch.object(Path, "home", side_effect=RuntimeError("no home")),
            ):
                with self.assertRaises(SystemExit):
                    mod.find_cargo()

    def test_run_cargo_test_success_and_nonzero_exit(self):
        runner = _load("_cargo_test_runner", "tools/_cargo_test_runner.py")
        with tempfile.TemporaryDirectory() as tmp:
            ok = _write_fake_cargo(Path(tmp), "import sys\nsys.exit(0)\n")
            runner.run_cargo_test(str(ok), Path(tmp) / "Cargo.toml", timeout=5)

            fail = _write_fake_cargo(Path(tmp), "import sys\nsys.exit(7)\n")
            with self.assertRaises(subprocess.CalledProcessError) as ctx:
                runner.run_cargo_test(str(fail), Path(tmp) / "Cargo.toml", timeout=5)
            self.assertEqual(ctx.exception.returncode, 7)

    def test_run_cargo_test_timeout_kills_process_and_surviving_descendant(self):
        runner = _load("_cargo_test_runner", "tools/_cargo_test_runner.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            leader_pid_file = tmp_path / "leader.pid"
            desc_pid_file = tmp_path / "desc.pid"
            fake = _write_surviving_descendant_cargo(tmp_path, leader_pid_file, desc_pid_file)
            real_popen = subprocess.Popen
            received_timeouts: list[float | None] = []

            def wait_ready_then_timeout(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                orig_wait = proc.wait

                def bounded_wait(timeout=None):
                    received_timeouts.append(timeout)
                    _wait_pid_file(leader_pid_file)
                    _wait_pid_file(desc_pid_file)
                    proc.wait = orig_wait
                    return orig_wait(timeout=0.05)

                proc.wait = bounded_wait
                return proc

            with mock.patch.object(runner.subprocess, "Popen", side_effect=wait_ready_then_timeout):
                with self.assertRaises(subprocess.TimeoutExpired):
                    runner.run_cargo_test(str(fake), tmp_path / "Cargo.toml", timeout=10, grace=0.5)
            self.assertEqual(received_timeouts, [10])
            leader_pid = _wait_pid_file(leader_pid_file)
            desc_pid = _wait_pid_file(desc_pid_file)
            self.assertTrue(_wait_pid_gone(leader_pid), "leader process should be terminated")
            self.assertTrue(
                _wait_pid_gone(desc_pid),
                "descendant ignoring SIGTERM must be killed by unconditional SIGKILL",
            )

    def test_run_cargo_test_keyboard_interrupt_and_repeated_sigint_during_cleanup(self):
        runner = _load("_cargo_test_runner", "tools/_cargo_test_runner.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            leader_pid_file = tmp_path / "leader.pid"
            desc_pid_file = tmp_path / "desc.pid"
            fake = _write_surviving_descendant_cargo(tmp_path, leader_pid_file, desc_pid_file)
            real_popen = subprocess.Popen
            orig_wait_unreaped = runner._wait_leader_unreaped

            def interrupting_popen(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                orig_wait = proc.wait

                def wait_then_interrupt(timeout=None):
                    _wait_pid_file(leader_pid_file)
                    _wait_pid_file(desc_pid_file)
                    proc.wait = orig_wait
                    os.kill(os.getpid(), signal.SIGINT)
                    return orig_wait(timeout=timeout)

                proc.wait = wait_then_interrupt
                return proc

            def wait_with_second_sigint(pid, grace):
                # Deliver a second SIGINT while cleanup is in progress; must not abort SIGKILL.
                os.kill(os.getpid(), signal.SIGINT)
                return orig_wait_unreaped(pid, grace)

            with (
                mock.patch.object(runner.subprocess, "Popen", side_effect=interrupting_popen),
                mock.patch.object(runner, "_wait_leader_unreaped", side_effect=wait_with_second_sigint),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    runner.run_cargo_test(str(fake), tmp_path / "Cargo.toml", timeout=10, grace=0.5)
            leader_pid = _wait_pid_file(leader_pid_file)
            desc_pid = _wait_pid_file(desc_pid_file)
            self.assertTrue(_wait_pid_gone(leader_pid), "leader must be cleaned up on SIGINT")
            self.assertTrue(_wait_pid_gone(desc_pid), "second SIGINT during cleanup must not skip SIGKILL")

    def test_run_cargo_test_sigterm_cancels_isolated_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            leader_pid_file = tmp_path / "leader.pid"
            desc_pid_file = tmp_path / "desc.pid"
            fake = _write_surviving_descendant_cargo(tmp_path, leader_pid_file, desc_pid_file)
            driver = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        f"import sys; sys.path.insert(0, {str(ROOT / 'tools')!r}); "
                        f"import _cargo_test_runner as r; "
                        f"r.run_cargo_test({str(fake)!r}, {str(tmp_path / 'Cargo.toml')!r}, timeout=30, grace=0.5)"
                    ),
                ],
                start_new_session=True,
            )
            try:
                leader_pid = _wait_pid_file(leader_pid_file)
                desc_pid = _wait_pid_file(desc_pid_file)
                os.killpg(driver.pid, signal.SIGTERM)
                rc = driver.wait(timeout=5)
            finally:
                if driver.poll() is None:
                    os.killpg(driver.pid, signal.SIGKILL)
                    driver.wait(timeout=5)
            self.assertEqual(rc, 128 + signal.SIGTERM)
            self.assertTrue(_wait_pid_gone(leader_pid), "isolated cargo leader must exit on runner SIGTERM")
            self.assertTrue(_wait_pid_gone(desc_pid), "surviving descendant must be killed on runner SIGTERM")


if __name__ == "__main__":
    unittest.main()
