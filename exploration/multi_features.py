"""Frozen features from the five CNNs of Sawarkar et al. (2024), for normal, augmented and background-swapped photos.

Large files go to ~/.cache/bamboo-qpain. One file per network and view, so a stopped run carries on where it left off.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import OUT
from s2_features import load, aug
from background_test import donors

CACHE = Path.home() / ".cache" / "bamboo-qpain"
NETS = ["resnet18", "alexnet", "googlenet", "vgg16", "vgg19"]
AUGS = [f"aug{j}" for j in range(4)]
RANDS = [f"rand{j}" for j in range(3)]
SAMES = [f"same{j}" for j in range(3)]
OTHERS = [f"other{j}" for j in range(3)]
VIEWS = ["full"] + AUGS + RANDS + SAMES + OTHERS


def save(path, a):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, a)
    tmp.replace(path)


def all_donors(df):
    """The first draw of each kind is the one used in background_test.py."""
    rng = np.random.default_rng(0)
    d = {"same0": donors(df, rng, "same"), "other0": donors(df, rng, "other")}
    d |= {v: donors(df, rng, "any") for v in RANDS}
    for j in (1, 2):
        d[f"same{j}"], d[f"other{j}"] = donors(df, rng, "same"), donors(df, rng, "other")
    return d


def make_images(df, M):
    if not (CACHE / "img_full.npy").exists():
        save(CACHE / "img_full.npy", np.stack([np.asarray(load(p).resize((224, 224), Image.BICUBIC)) for p in df.path]))
    X = np.load(CACHE / "img_full.npy", mmap_mode="r")
    if not (CACHE / "img_filled.npy").exists():
        k = np.ones((9, 9), np.uint8)
        save(CACHE / "img_filled.npy", np.stack([
            cv2.inpaint(np.array(x), cv2.dilate(m.astype(np.uint8), k), 3, cv2.INPAINT_TELEA) for x, m in zip(X, M)]))
    to_pil = T.Compose(aug.transforms[:-1])
    for j, v in enumerate(AUGS):
        if not (CACHE / f"img_{v}.npy").exists():
            torch.manual_seed(j)
            save(CACHE / f"img_{v}.npy", np.stack([np.asarray(to_pil(load(p))) for p in df.path]))
    print("images ready", flush=True)


def backbone(name):
    """Everything up to the last layer, which is the only part that gets trained."""
    net = models.get_model(name, weights="IMAGENET1K_V1")
    if name in ("resnet18", "googlenet"):
        net.fc = torch.nn.Identity()
    else:
        net.classifier[6] = torch.nn.Identity()
    return net.eval()


def main():
    torch.set_num_threads(6)
    CACHE.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "split.csv")
    M = np.load(OUT / "stem_masks.npz")["masks"]
    make_images(df, M)
    img = {v: np.load(CACHE / f"img_{v}.npy", mmap_mode="r") for v in ["full", "filled"] + AUGS}
    d = all_donors(df)
    mean, std = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)
    for name in NETS:
        todo = [v for v in VIEWS if not (CACHE / f"{name}_{v}.npy").exists()]
        if not todo:
            continue
        net = backbone(name)
        for v in todo:
            out = []
            with torch.inference_mode():
                for i in range(0, len(df), 32):
                    s = slice(i, i + 32)
                    a = img[v][s] if v in img else np.where(M[s][..., None], img["full"][s], img["filled"][d[v][s]])
                    x = torch.from_numpy(np.array(a)).permute(0, 3, 1, 2).float() / 255
                    out.append(net((x - mean) / std).numpy())
            save(CACHE / f"{name}_{v}.npy", np.concatenate(out).astype(np.float32))
            print(name, v, flush=True)
        del net


if __name__ == "__main__":
    main()
