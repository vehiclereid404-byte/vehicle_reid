"""Resume must match uninterrupted training, including randomness and Adam state."""
import copy
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.reid.training_checkpoint import atomic_save, snapshot, restore
from src.reid.osnet_training_data import PKBatchSampler


class CheckpointTests(unittest.TestCase):
    def components(self):
        net = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(0.25), torch.nn.Linear(5, 1))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        return net, optimizer, scheduler

    def updates(self, net, optimizer, count):
        for _ in range(count):
            x = torch.randn(4, 3) * random.random() + float(np.random.random())
            optimizer.zero_grad()
            loss = net(x).square().mean()
            loss.backward()
            optimizer.step()

    def test_resume_matches_uninterrupted_weights_adam_scheduler_and_randomness(self):
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)
        net, optimizer, scheduler = self.components()
        self.updates(net, optimizer, 2)
        scheduler.step()
        metadata = {"split_sha256": "example", "settings": {"seed": 42}}
        progress = {"next_batch": 2, "total_steps": 2}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            atomic_save(snapshot(net, optimizer, scheduler, metadata, progress), path)
            self.updates(net, optimizer, 3)
            expected_weights = copy.deepcopy(net.state_dict())
            expected_opt = copy.deepcopy(optimizer.state_dict())
            expected_rng = (random.random(), float(np.random.random()), torch.rand(3))
            net2, optimizer2, scheduler2 = self.components()
            loaded = torch.load(path, weights_only=True)
            self.assertEqual(restore(loaded, net2, optimizer2, scheduler2, metadata), progress)
            self.assertEqual(scheduler2.state_dict(), scheduler.state_dict())
            self.updates(net2, optimizer2, 3)
            for key, tensor in expected_weights.items():
                self.assertTrue(torch.equal(tensor, net2.state_dict()[key]), key)
            for index, state in expected_opt["state"].items():
                for key, value in state.items():
                    self.assertTrue(torch.equal(value, optimizer2.state_dict()["state"][index][key]))
            self.assertEqual(random.random(), expected_rng[0])
            self.assertEqual(float(np.random.random()), expected_rng[1])
            self.assertTrue(torch.equal(torch.rand(3), expected_rng[2]))

    def test_failed_write_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            atomic_save({"step": 10}, path)
            with patch("torch.save", side_effect=OSError("disk write failed")):
                with self.assertRaises(OSError):
                    atomic_save({"step": 20}, path)
            self.assertEqual(torch.load(path, weights_only=True), {"step": 10})
            self.assertFalse(path.with_suffix(".pt.tmp").exists())

    def test_reject_inference_checkpoint_or_changed_split(self):
        net, optimizer, scheduler = self.components()
        with self.assertRaisesRegex(ValueError, "inference-only"):
            restore({}, net, optimizer, scheduler, {})
        state = snapshot(net, optimizer, scheduler, {"split_sha256": "a"}, {})
        with self.assertRaisesRegex(ValueError, "split_sha256"):
            restore(state, net, optimizer, scheduler, {"split_sha256": "b"})

    def test_batch_cursor_does_not_repeat_consumed_batches(self):
        labels = [i for i in range(10) for _ in range(8)]
        original = PKBatchSampler(labels, 2, 2, 42)
        original.set_epoch(3)
        resumed = PKBatchSampler(labels, 2, 2, 42)
        resumed.set_epoch(3)
        cursor = 4
        self.assertEqual(list(original)[cursor:], resumed.batches[cursor:])
