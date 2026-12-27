from pathlib import Path
import os
import signal
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import oracle_gmc_hs_binary as oracle  # noqa: E402


class OracleProcessTests(unittest.TestCase):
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
        kill.assert_called_once_with(1234, signal.SIGKILL)
        proc.wait.assert_called_once_with(timeout=1)
