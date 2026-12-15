"""Frozen ImageNet ResNet18 features: view 0 is clean, views 1..N_AUG are augmented."""
import io
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms as T
from common import *

W = models.ResNet18_Weights.IMAGENET1K_V1
norm = T.Compose([T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
clean = T.Compose([T.Resize(256), T.CenterCrop(224), norm])
aug = T.Compose([T.RandomRotation(15, T.InterpolationMode.BILINEAR), T.CenterCrop(416),  # crop removes black corners
                 T.RandomResizedCrop(224, (.6, 1.)), T.RandomHorizontalFlip(),
                 T.ColorJitter(brightness=.3), norm])


def load(path):
    """Same JPEG re-encoding for every file, so PNG vs JPG is less of a clue."""
    b = io.BytesIO()
    Image.open(ROOT / path).convert("RGB").save(b, "JPEG", quality=90)
    return Image.open(b).convert("RGB")


def main():
    torch.manual_seed(0)
    df = pd.read_csv(OUT / "split.csv")
    net = models.resnet18(weights=W)
    net.fc = torch.nn.Identity()
    net.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(df), 16):
            ims = [load(p) for p in df.path[i:i + 16]]
            x = torch.stack([clean(im) if v == 0 else aug(im) for im in ims for v in range(N_AUG + 1)])
            out.append(net(x).reshape(len(ims), N_AUG + 1, -1))
            if i % 320 == 0:
                print(i, "/", len(df), flush=True)
    np.save(OUT / "features.npy", torch.cat(out).numpy())


if __name__ == "__main__":
    main()
