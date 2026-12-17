import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data.datasets import Case, make_splits
from evaluation.metrics import binary_dice
from evaluation.normalization import normalize_shape
from models.sam3d_dino import XRayToVoxelDino
from train import TrainingCases


class CohortTests(unittest.TestCase):
    def test_ct_eligibility_does_not_depend_on_predicted_mask(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "manifest.json").write_text(json.dumps({"cases": ["aa", "bb", "cc", "dd"]}))
            for case, count in (("aa", 4), ("bb", 5), ("cc", 8), ("dd", 0)):
                folder = root / case
                folder.mkdir()
                (folder / "meta.json").write_text(json.dumps({
                    "labels": [{"name": "lung_upper_lobe_left", "voxel_occupancy": count}],
                }))
            assigned, used = make_splits(root, "totalseg")
            self.assertEqual(len(set().union(*map(set, assigned.values()))), 4)
            self.assertEqual({item.case_id for cases in used.values() for item in cases}, {"bb", "cc"})

    def test_evaluation_unions_all_available_lobes_after_eligibility(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            large = np.zeros((64, 64, 64), dtype=np.uint8)
            small = large.copy()
            large[:5, 0, 0] = 1
            small[-1, -1, -1] = 1
            np.savez_compressed(root / "voxels3d.npz", lung_upper_lobe_left=large, lung_lower_lobe_left=small)
            case = Case("totalseg", "synthetic", root, {}, ("lung_upper_lobe_left",))
            self.assertEqual(case.target().sum(), 5)
            self.assertEqual(case.target(published_evaluation=True).sum(), 6)


class ShapeTests(unittest.TestCase):
    def test_normalization_removes_position_uniform_scale_and_axis_flip(self):
        first = np.zeros((25, 30, 40), dtype=bool)
        first[2:6, 8:16, 11:23] = True
        second = np.zeros((30, 35, 40), dtype=bool)
        second[20:28, 1:17, 8:32] = True
        pose = np.diag([-0.5, 0.5, 0.5, 1])
        a = normalize_shape(first, np.eye(4))
        b = normalize_shape(second, pose)
        self.assertAlmostEqual(binary_dice(a, b, epsilon=0), 1.0)

    def test_normalized_empty_prediction_scores_zero(self):
        empty = np.zeros((8, 8, 8), dtype=bool)
        target = empty.copy()
        target[1:4, 2:5, 2:6] = True
        pred, truth = (normalize_shape(mask, np.eye(4)) for mask in (empty, target))
        self.assertEqual(binary_dice(pred, truth, epsilon=0), 0.0)
        self.assertGreater(binary_dice(pred, truth), 0.0)


class TrainingInputTests(unittest.TestCase):
    def test_lidc_reads_predicted_mask_separately_from_supervision(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            image = np.arange(16, dtype=np.float32).reshape(4, 4)
            np.save(root / "xray.npy", image)
            lobe = np.zeros((64, 64, 64), dtype=np.uint8)
            lung_union = lobe.copy()
            lung_union[:8, 0, 0] = 1
            np.savez_compressed(root / "voxels3d.npz", lung_upper_lobe_left=lobe, lung_union=lung_union)
            case = Case("lidc", "case", root, {}, ("lung_upper_lobe_left",))
            prediction = root / "predicted" / case.case_id
            prediction.mkdir(parents=True)
            np.savez_compressed(prediction / "mask2d.npz", lung=np.ones_like(image))
            dataset = TrainingCases([case], {"lidc": prediction.parent}, use_masks=True)
            sample = dataset[0]
            self.assertTrue(torch.equal(sample["mask"], torch.ones(1, 384, 384)))
            self.assertEqual(sample["target"].sum().item(), 8)

    def test_lidc_missing_predicted_mask_is_not_required_for_image_only_training(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            image = np.arange(16, dtype=np.float32).reshape(4, 4)
            np.save(root / "xray.npy", image)
            np.savez_compressed(root / "voxels3d.npz", lung_upper_lobe_left=np.ones((64, 64, 64), dtype=np.uint8))
            case = Case("lidc", "case", root, {}, ("lung_upper_lobe_left",))
            with self.assertRaisesRegex(ValueError, "--lidc-masks"):
                TrainingCases([case], {"lidc": None}, use_masks=True)[0]
            self.assertNotIn("mask", TrainingCases([case], {"lidc": None}, use_masks=False)[0])


class ArchitectureTests(unittest.TestCase):
    def test_both_streams_affect_logits_and_backbones_stay_frozen(self):
        class Encoder(torch.nn.Module):
            embed_dim = 8

            def forward(self, image):
                feature = image.mean(dim=(2, 3)).expand(-1, 8).clone()
                feature[:, 0] = 2
                return feature[:, None]

        decoder = torch.nn.Conv3d(8, 1, kernel_size=1)
        with patch("models.sam3d_dino._make_backbone", return_value=Encoder()), \
                patch("models.sam3d_dino._load_ss_decoder", return_value=decoder):
            torch.manual_seed(0)
            model = XRayToVoxelDino(head_heads=2, head_dropout=0)
        model.train()
        self.assertFalse(model.dino.training)
        self.assertFalse(model.decoder.training)
        xray, mask = torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4)
        result = model(xray, mask)
        self.assertEqual(result.shape, (1, 1, 16, 16, 16))
        self.assertFalse(torch.allclose(result, model(xray, torch.zeros_like(mask))))
        result.mean().backward()
        self.assertIsNotNone(model.stream_emb.grad)
        self.assertTrue(all(param.grad is None for param in decoder.parameters()))


if __name__ == "__main__":
    unittest.main()
