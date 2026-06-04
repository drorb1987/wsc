#!/usr/bin/env python3
"""Minimal CPU smoke test for the WSC MobileNetV2 training pipeline.

Creates a tiny synthetic ImageFolder dataset if missing, runs one training
epoch on CPU, and writes TensorBoard logs under runs/. Use this when no GPU
or copyrighted dataset is available.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mobilenet_v2 import MobileNetV2  # noqa: E402

CLASSES = ["Angle", "Box", "Circle", "Closeup", "Crowd", "Other"]
IMAGES_PER_CLASS = 4


def ensure_demo_dataset(root: Path) -> None:
    for split in ("train", "test"):
        for cls in CLASSES:
            folder = root / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            existing = list(folder.glob("*.png"))
            if len(existing) >= IMAGES_PER_CLASS:
                continue
            for i in range(IMAGES_PER_CLASS):
                path = folder / f"demo_{i:02d}.png"
                if path.exists():
                    continue
                import random
                random.seed(CLASSES.index(cls) * 100 + i)
                hue = (CLASSES.index(cls) * 40 + i * 5) % 256
                pixels = [
                    (
                        min(255, max(0, hue + random.randint(-8, 8))),
                        min(255, max(0, 128 + random.randint(-8, 8))),
                        min(255, max(0, (255 - hue) + random.randint(-8, 8))),
                    )
                    for _ in range(224 * 224)
                ]
                img = Image.new("RGB", (224, 224))
                img.putdata(pixels)
                img.save(path)


def main() -> None:
    os.chdir(REPO_ROOT)
    ensure_demo_dataset(REPO_ROOT)

    device = torch.device("cpu")
    transform = transforms.Compose(
        [transforms.Resize([224, 224]), transforms.ToTensor()]
    )
    train_ds = torchvision.datasets.ImageFolder(
        root=str(REPO_ROOT / "train"), transform=transform
    )
    test_ds = torchvision.datasets.ImageFolder(
        root=str(REPO_ROOT / "test"), transform=transform
    )
    loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    dataiter = iter(loader)
    images, _ = next(dataiter)
    imgs = images.view(images.size(0), images.size(1), -1)
    mean = imgs.mean(2).sum(0) / imgs.size(0)
    std = imgs.std(2).sum(0) / imgs.size(0)
    std = torch.clamp(std, min=1e-3)

    normalized_transform = transforms.Compose(
        [
            transforms.Resize([224, 224]),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    train_ds = torchvision.datasets.ImageFolder(
        root=str(REPO_ROOT / "train"), transform=normalized_transform
    )
    test_ds = torchvision.datasets.ImageFolder(
        root=str(REPO_ROOT / "test"), transform=normalized_transform
    )
    loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    model = MobileNetV2(num_classes=len(CLASSES)).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(f"runs/smoke_cpu_{timestamp}")

    model.train()
    running_loss = 0.0
    for batch_idx, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        writer.add_scalar("Loss/train_batch", loss.item(), batch_idx)

    model.eval()
    val_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for vinputs, vlabels in test_loader:
            vinputs, vlabels = vinputs.to(device), vlabels.to(device)
            voutputs = model(vinputs)
            val_loss += loss_fn(voutputs, vlabels).item()
            n_batches += 1
    avg_val = val_loss / max(n_batches, 1)
    writer.add_scalar("Loss/validation", avg_val, 0)
    writer.flush()
    writer.close()

    checkpoint = REPO_ROOT / f"smoke_model_{timestamp}.pt"
    torch.save(model.state_dict(), checkpoint)

    print("WSC smoke demo OK")
    print(f"  device: {device}")
    print(f"  train batches: {batch_idx + 1}")
    print(f"  avg train loss: {running_loss / (batch_idx + 1):.4f}")
    print(f"  avg val loss: {avg_val:.4f}")
    print(f"  checkpoint: {checkpoint}")
    print(f"  tensorboard: runs/smoke_cpu_{timestamp}")


if __name__ == "__main__":
    main()
