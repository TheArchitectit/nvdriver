import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCRIPTS = [
    "tools/gpu_generate_aspm_oracle.py",
    "tools/gpu_generate_clock_cache_oracle.py",
    "tools/gpu_generate_clock_factory_oracle.py",
    "tools/gpu_generate_clock_inputs_oracle.py",
    "tools/gpu_generate_clock_objects_oracle.py",
    "tools/gpu_generate_clock_owned_oracle.py",
    "tools/gpu_generate_clock_pool_oracle.py",
]


def _load_module(relpath: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _run_bounded(cmd: list[str], *, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except BaseException:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


class TestAspmAndClockCOracleGenerators(unittest.TestCase):
    def test_modules_import_cleanly_without_side_effects(self):
        for i, rel in enumerate(SCRIPTS):
            mod = _load_module(rel, f"oracle_gen_{i}")
            self.assertTrue(callable(mod.main), f"{rel} missing main()")

    def test_aspm_check_helpers_enforce_under_python_O(self):
        mod = _load_module("tools/gpu_generate_aspm_oracle.py", "aspm_gen")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "file.rs"
            with self.assertRaises(SystemExit):
                mod._require_file_text(p, "expected", "test file")
            p.write_text("stale")
            with self.assertRaises(SystemExit):
                mod._require_file_text(p, "expected", "test file")
            p.write_text("expected")
            mod._require_file_text(p, "expected", "test file")

            j = Path(td) / "report.json"
            with self.assertRaises(SystemExit):
                mod._require_json_equal(j, {"a": 1}, "test report")
            j.write_text("{not-json")
            with self.assertRaises(SystemExit):
                mod._require_json_equal(j, {"a": 1}, "test report")
            j.write_text('{"a": 2}')
            with self.assertRaises(SystemExit):
                mod._require_json_equal(j, {"a": 1}, "test report")
            j.write_text('{"a": 1}')
            mod._require_json_equal(j, {"a": 1}, "test report")

    def test_all_seven_generators_pass_check_under_python_O(self):
        for rel in SCRIPTS:
            proc = _run_bounded([sys.executable, "-O", str(ROOT / rel), "--check"], timeout=120)
            self.assertEqual(
                proc.returncode,
                0,
                f"{rel} --check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
