import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('bench',Path(__file__).resolve().parents[2]/'tools/bench_mmu_arena_zero.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class ReviewRegressionTests(unittest.TestCase):
 def test_failed_build_removes_only_its_baseline_worktree(self):
  def record_git(cmd, **kwargs):
   if cmd[2] == 'add':
    (Path(cmd[4]) / 'src/nvidia').mkdir(parents=True)

  with (
   patch.object(sys, 'argv', ['bench_mmu_arena_zero.py', 'HEAD']),
   patch.object(mod.os, 'sched_getaffinity', create=True, return_value={0}),
   patch.object(mod.subprocess, 'check_output', return_value='base'),
   patch.object(mod.subprocess, 'run', side_effect=record_git) as git,
   patch.object(mod, '_run_cargo_build', side_effect=RuntimeError('test build failure')),
   self.assertRaisesRegex(RuntimeError, 'test build failure'),
  ):
   mod.main()
  self.assertEqual(git.call_count, 2)
  add, remove = [call.args[0] for call in git.call_args_list]
  self.assertEqual(add[:4], ['git', 'worktree', 'add', '--detach'])
  self.assertEqual(remove, ['git', 'worktree', 'remove', '--force', add[4]])
 def test_counts(self):
  self.assertEqual(mod.validated_counts({(64,4096,1)}),(64,4096,1))
  for counts in [set(),{(1,1,1),(2,1,1)}]:
   with self.assertRaises(ValueError):mod.validated_counts(counts)
 def test_reduction(self):
  a={'tables':1,'bytes':4096,'writes':64};b={**a,'writes':1};mod.validate_reduction(a,b)
  for bad in [{**b,'tables':2},{**b,'bytes':2},{**b,'writes':2}]:
   with self.assertRaises(ValueError):mod.validate_reduction(a,bad)
