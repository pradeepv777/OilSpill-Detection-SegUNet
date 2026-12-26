import os
import sys
import tempfile
import unittest

import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dataset import OilSpillDataset
from model import SegNet, UNet, SegUNet
from train import batch_confusion, metrics_from_counts


class TestSmoke(unittest.TestCase):
    def test_model_output_shapes(self):
        x = torch.randn(2, 1, 256, 256)
        self.assertEqual(SegNet(in_channels=1, num_classes=1)(x).shape, (2, 1, 256, 256))
        self.assertEqual(UNet(in_channels=1, num_classes=1)(x).shape, (2, 1, 256, 256))
        self.assertEqual(SegUNet(in_channels=1, num_classes=1)(x).shape, (2, 1, 256, 256))

    def test_dataset_test_pairing_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            sat_dir = os.path.join(tmp, "test", "palsar", "sat")
            gt_dir = os.path.join(tmp, "test", "palsar", "gt")
            os.makedirs(sat_dir)
            os.makedirs(gt_dir)

            Image.new("L", (16, 16), 50).save(os.path.join(sat_dir, "a_sat.jpg"))
            Image.new("L", (16, 16), 255).save(os.path.join(gt_dir, "a_mask.png"))
            Image.new("L", (16, 16), 100).save(os.path.join(sat_dir, "b_sat.jpg"))
            # Add an extra unrelated mask that would shift a naive sorted zip()
            Image.new("L", (16, 16), 0).save(os.path.join(gt_dir, "0_extra_mask.png"))
            Image.new("L", (16, 16), 0).save(os.path.join(gt_dir, "b_mask.png"))

            ds = OilSpillDataset(split="test", sensor="palsar", root_dir=tmp)
            self.assertEqual(len(ds), 2)
            self.assertTrue(ds.mask_paths[0].endswith("a_mask.png"))
            self.assertTrue(ds.mask_paths[1].endswith("b_mask.png"))

            os.remove(os.path.join(gt_dir, "b_mask.png"))
            with self.assertRaises(FileNotFoundError):
                OilSpillDataset(split="test", sensor="palsar", root_dir=tmp)

    def test_confusion_and_metrics(self):
        # logits: [+5, +5, -5, -5] -> preds: [1, 1, 0, 0]
        preds = torch.tensor([5.0, 5.0, -5.0, -5.0])
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
        tp, fp, fn, tn = batch_confusion(preds, labels)
        self.assertEqual((tp, fp, fn, tn), (1, 1, 1, 1))
        m = metrics_from_counts(tp, fp, fn, tn, smooth=0.0)
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)
        self.assertAlmostEqual(m["iou"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
