"""Small checks for identity sampling, leakage protection and shared scoring."""
import sys
import unittest
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.evaluation.reid_eval import score
from src.reid.osnet_train import triplet_loss, validate_splits
from src.reid.osnet_eval import evaluate
from src.reid.osnet_training_data import PKBatchSampler, TrainingCrops


class OSNetTrainingTests(unittest.TestCase):
    def test_evaluator_rejects_missing_cross_camera_match_before_loading_images(self):
        rows = pd.DataFrame([
            dict(path="missing_query.jpg", vehicle_id=7, cam="cam01", role="query"),
            dict(path="missing_gallery.jpg", vehicle_id=7, cam="cam01", role="gallery"),
        ])
        with self.assertRaisesRegex(ValueError, "cross-camera"):
            evaluate(None, rows)

    def test_shared_scorer_excludes_only_same_id_same_camera(self):
        result = score(np.array([[1., 0.]]), np.array([[1., 0.], [.9, .43589], [.8, .6]]),
                       [7], ["cam01"], [7, 8, 7], ["cam01", "cam01", "cam02"])
        self.assertAlmostEqual(result["mAP"], 0.5)
        self.assertEqual(result["rank1"], 0)
        self.assertEqual(result["rank5"], 1)
        self.assertNotIn("src.reid.transreid", sys.modules)

    def test_sampler_balances_ids_and_pads_short_tracks(self):
        labels = [1] * 5 + [2] * 3 + [3]
        sampler = PKBatchSampler(labels, identities=2, crops=2)
        batches = list(sampler)
        self.assertTrue(batches)
        self.assertEqual(batches, list(PKBatchSampler(labels, identities=2, crops=2)))
        for batch in batches:
            self.assertEqual(sorted(Counter(labels[i] for i in batch).values()), [2, 2])
        sampler.set_epoch(3)
        first = list(sampler)
        sampler.set_epoch(3)
        self.assertEqual(first, list(sampler))

    def test_sampler_rejects_batches_without_negatives(self):
        with self.assertRaises(ValueError):
            PKBatchSampler([1, 1, 1], identities=2, crops=2)

    def test_leakage_checks_use_vehicle_and_group(self):
        df = pd.DataFrame([
            dict(path="a.jpg", vehicle_id=1, group=1, split="train", role="train", cam="cam01"),
            dict(path="b.jpg", vehicle_id=2, group=2, split="val", role="query", cam="cam02"),
            dict(path="c.jpg", vehicle_id=2, group=2, split="val", role="gallery", cam="cam01"),
        ])
        train, val = validate_splits(df)
        self.assertEqual((len(train), len(val)), (1, 2))
        for key in ["vehicle_id", "group"]:
            leaky = df.copy()
            leaky.loc[leaky.split == "val", key] = 1
            with self.assertRaisesRegex(ValueError, "Split leakage"):
                validate_splits(leaky)

    def test_training_dataset_rejects_excluded_rows(self):
        with self.assertRaises(ValueError):
            TrainingCrops(pd.DataFrame([dict(split="excluded")]), [1], None)

    def test_triplet_has_finite_gradients_and_requires_pairs(self):
        features = torch.tensor([[0., 0.], [.1, 0.], [2., 0.], [2.1, 0.]], requires_grad=True)
        loss = triplet_loss(features, torch.tensor([1, 1, 2, 2]))
        self.assertLess(float(loss.detach()), 0.2)
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        with self.assertRaises(ValueError):
            triplet_loss(features.detach(), torch.tensor([1, 2, 3, 4]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
