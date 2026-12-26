import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class OilSpillDataset(Dataset):
    def __init__(self, split="train", sensor="palsar", root_dir="dataset", augment=False):
        """
        Dataset loader for SAR-based Oil Spill Detection
        split: 'train' or 'test'
        sensor: 'palsar' or 'sentinel'
        """
        self.split = split
        self.sensor = sensor
        self.augment = augment

        if split == "train":
            # For training, images and masks are in the same directory
            self.data_dir = os.path.join(root_dir, "train", sensor)
            all_files = sorted(f for f in os.listdir(self.data_dir) if f.endswith(".jpg"))
            self.image_paths = [os.path.join(self.data_dir, f) for f in all_files]
            self.mask_paths = []
            for img_path in self.image_paths:
                mask_name = os.path.basename(img_path).replace("_sat.jpg", "_mask.png")
                mask_path = os.path.join(self.data_dir, mask_name)
                if os.path.exists(mask_path):
                    self.mask_paths.append(mask_path)
                else:
                    self.mask_paths.append(None)

            valid_pairs = [(img, mask) for img, mask in zip(self.image_paths, self.mask_paths) if mask is not None]
            self.image_paths = [pair[0] for pair in valid_pairs]
            self.mask_paths = [pair[1] for pair in valid_pairs]
        else:
            # For test, images and masks are in separate directories; match by stem, never sort order
            self.sat_dir = os.path.join(root_dir, "test", sensor, "sat")
            self.gt_dir = os.path.join(root_dir, "test", sensor, "gt")
            self.image_paths = sorted(
                os.path.join(self.sat_dir, f)
                for f in os.listdir(self.sat_dir)
                if f.endswith((".jpg", ".png"))
            )
            if os.path.exists(self.gt_dir):
                self.mask_paths = []
                for img_path in self.image_paths:
                    stem = os.path.splitext(os.path.basename(img_path))[0].replace("_sat", "")
                    candidates = [
                        os.path.join(self.gt_dir, f"{stem}_mask.png"),
                        os.path.join(self.gt_dir, f"{stem}_mask.jpg"),
                    ]
                    mask_path = next((p for p in candidates if os.path.exists(p)), None)
                    if mask_path is None:
                        raise FileNotFoundError(f"Missing mask for test image: {img_path}")
                    self.mask_paths.append(mask_path)
            else:
                self.mask_paths = None

        print(f"Found {len(self.image_paths)} image-mask pairs for {split} {sensor}")
        # For SAR
        self.image_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])
        #For masks
        self.mask_transform = transforms.Compose([
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("L")
        img = self.image_transform(img)

        if self.mask_paths and idx < len(self.mask_paths) and self.mask_paths[idx] is not None:
            mask = Image.open(self.mask_paths[idx]).convert("L")
            mask = self.mask_transform(mask)
            if self.augment:
                if random.random() < 0.5:
                    img, mask = torch.flip(img, dims=[2]), torch.flip(mask, dims=[2])
                if random.random() < 0.5:
                    img, mask = torch.flip(img, dims=[1]), torch.flip(mask, dims=[1])
            return img, mask
        return img
