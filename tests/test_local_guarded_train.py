"""Check that local monitoring stops on pressure, swap growth or interruption."""
import subprocess
import sys
import unittest
from unittest.mock import patch

from src.reid.local_guarded_train import system_memory, stop_reason, stop_worker


class LocalGuardTests(unittest.TestCase):
    def test_system_memory_parsing_and_unavailable_monitor(self):
        outputs = ["System-wide memory free percentage: 56%",
                   "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts: 16384."]
        with patch("subprocess.check_output", side_effect=outputs):
            self.assertEqual(system_memory(), {"system_free_percent": 56, "swapouts_mib": 256})
        with patch("subprocess.check_output", return_value="unavailable"):
            with self.assertRaises(RuntimeError):
                system_memory()

    def test_stop_thresholds(self):
        initial = dict(system_free_percent=56, swapouts_mib=1000)
        self.assertIsNone(stop_reason(initial, initial))
        self.assertEqual(stop_reason(dict(system_free_percent=19, swapouts_mib=1000), initial),
                         "system_memory_low")
        self.assertEqual(stop_reason(dict(system_free_percent=55, swapouts_mib=1257), initial),
                         "system_swapouts_increased")

    def test_worker_is_reaped_on_stop(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            stop_worker(process)
            self.assertIsNotNone(process.poll())
        finally:
            stop_worker(process)
