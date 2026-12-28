"""Check the dedicated firmware workflow's path filters without running it."""
from fnmatch import fnmatchcase
from pathlib import Path
import unittest

import yaml


class GspFirmwareWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = Path(__file__).resolve().parents[2] / ".github/workflows/gsp-firmware.yml"
        cls.workflow = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)

    def test_runs_the_unfiltered_firmware_store_suite(self):
        steps = self.workflow["jobs"]["firmware-store"]["steps"]
        # A class or method selector can silently drop the root-owned fixture group.
        commands = [step["run"].strip() for step in steps if "run" in step]
        self.assertIn("python3 tests/offline/test_gsp_firmware_store.py", commands)

    def test_fixture_deletion_and_rename_paths_select_firmware_tests(self):
        triggers = self.workflow["on"]
        fixture = "tests/firmware-store/request.c"
        moved_inside = "tests/firmware-store/renamed/request.c"
        moved_outside = "tests/renamed/request.c"
        for trigger in ("pull_request", "push"):
            filters = triggers[trigger]["paths"]
            for paths in ([fixture], [moved_inside], [fixture, moved_outside]):
                with self.subTest(trigger=trigger, paths=paths):
                    # The checked patterns are literals or recursive directory globs.
                    self.assertTrue(any(
                        fnmatchcase(path, pattern) for path in paths for pattern in filters
                    ))
