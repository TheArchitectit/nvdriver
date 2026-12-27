from pathlib import Path
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import oracle_gmc_hs_binary as oracle  # noqa: E402


class OracleProcessTests(unittest.TestCase):
    def test_sigterm_stops_oracle_child_and_descendant(self):
        wrapper = (
            "import sys, oracle_gmc_hs_binary as oracle; "
            "oracle._run_bounded([sys.executable, '-c', *sys.argv[1:]], timeout=30)"
        )
        child = """
import os, signal, subprocess, sys
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: Path(sys.argv[1] + '.term').touch())
descendant = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'])
Path(sys.argv[1]).write_text(str(descendant.pid))
os.kill(os.getppid(), signal.SIGTERM)
descendant.wait(timeout=6)
"""
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "descendant"
            result = subprocess.run(
                [sys.executable, "-c", wrapper, child, str(pid_path)],
                cwd=Path(oracle.__file__).parent, capture_output=True, timeout=3,
            )
            self.assertEqual(result.returncode, 128 + signal.SIGTERM, result.stderr)
            self.assertTrue(pid_path.with_suffix(".term").exists())
            pid = pid_path.read_text()
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                status = subprocess.run(
                    ["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True, timeout=1,
                )
                if not status.stdout.strip() or status.stdout.strip().startswith("Z"):
                    break
                time.sleep(0.01)
            else:
                self.fail(f"oracle descendant {pid} survived cancellation")

    def test_interruption_kills_group_before_propagating(self):
        interrupt = KeyboardInterrupt()
        proc = Mock(pid=1234, returncode=None, stdin=None, stdout=None, stderr=None)
        proc.communicate.side_effect = interrupt
        proc.poll.return_value = None
        with (
            patch.object(subprocess, "Popen", return_value=proc) as popen,
            patch.object(os, "waitid", create=True),
            patch.object(os, "killpg") as kill,
            self.assertRaises(KeyboardInterrupt) as raised,
        ):
            oracle._run_bounded(["gcc"], timeout=120)
        self.assertIs(raised.exception, interrupt)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertEqual(kill.call_args_list, [call(1234, signal.SIGTERM), call(1234, signal.SIGKILL)])
        proc.wait.assert_called_once_with(timeout=1)
