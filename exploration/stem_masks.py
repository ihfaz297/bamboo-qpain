"""Foreground (stem) masks: Depth Anything V2 + Otsu threshold. Saves 224x224 masks and a sample sheet."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import OUT, ROOT


def otsu(d):
    h, e = np.histogram(d, 256)
    w, m = h.cumsum(), (h * e[:-1]).cumsum()
    v = (m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w) + 1e-9)
    return d > e[v[:-1].argmax() + 1]


def main():
    torch.set_num_threads(8)
    df = pd.read_csv(OUT / "split.csv")
    dep = pipeline("depth-estimation", "depth-anything/Depth-Anything-V2-Small-hf", device="cpu")
    masks = []
    for i, p in enumerate(df.path):
        d = dep(Image.open(ROOT / p).convert("RGB"))["depth"].resize((224, 224), Image.BILINEAR)
        masks.append(otsu(np.asarray(d, float)))
        if i % 200 == 0:
            print(i, "/", len(df), flush=True)
    masks = np.array(masks)
    np.savez_compressed(OUT / "stem_masks.npz", masks=masks)
    print("stem share of photo:", pd.Series(masks.mean((1, 2))).groupby(df.species).mean().round(2).to_dict())
    print("outside 5-85%:", int(((masks.mean((1, 2)) < .05) | (masks.mean((1, 2)) > .85)).sum()))
    T, sheet = 96, Image.new("RGB", (96 * 14, 96 * 9))
    for r, (_, g) in enumerate(df.groupby("species")):
        for c, i in enumerate(g.sample(14, random_state=7).index):
            x = np.asarray(Image.open(ROOT / df.path[i]).convert("RGB").resize((224, 224)))
            sheet.paste(Image.fromarray(np.where(masks[i][..., None], x, [255, 0, 255]).astype(np.uint8)).resize((T - 2, T - 2)), (c * T, r * T))
    sheet.save(OUT / "stem_masks_sample.png")


if __name__ == "__main__":
    main()
