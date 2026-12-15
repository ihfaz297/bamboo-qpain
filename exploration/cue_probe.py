"""Which visual cues identify the species? Same frozen ResNet18 + logistic regression, different views of each photo.

The stem is usually near the middle, so image position is a rough stand-in for stem vs background (no masks exist).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import OUT, N_FOLDS
from s2_features import load, norm

GREY = (124, 116, 104)


def keep(im, boxes):
    out = Image.new("RGB", im.size, GREY)
    for b in boxes:
        out.paste(im.crop(b), b[:2])
    return out


VIEWS = {
    "full photo": lambda im: im,
    "centre half only": lambda im: keep(im, [(56, 0, 168, 224)]),
    "outer quarters only": lambda im: keep(im, [(0, 0, 56, 224), (168, 0, 224, 224)]),
    "outer eighths only": lambda im: keep(im, [(0, 0, 28, 224), (196, 0, 224, 224)]),
    "greyscale": lambda im: im.convert("L").convert("RGB"),
    "heavy blur": lambda im: im.filter(ImageFilter.GaussianBlur(8)),
}


def colour_hist(im):
    a = np.asarray(im.convert("HSV")).reshape(-1, 3) // 32
    return np.sqrt(np.bincount(a[:, 0] * 64 + a[:, 1] * 8 + a[:, 2], minlength=512) / len(a))


def main():
    torch.set_num_threads(3)
    df = pd.read_csv(OUT / "split.csv")
    y, names = df.label.to_numpy(), sorted(df.species.unique())
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    ims = [load(p).resize((224, 224), Image.BICUBIC) for p in df.path]
    feats = {"colour histogram (no CNN)": np.array([colour_hist(im) for im in ims])}
    with torch.inference_mode():
        for k, f in VIEWS.items():
            feats[k] = torch.cat([net(torch.stack([norm(f(im)) for im in ims[i:i + 64]])) for i in range(0, len(ims), 64)]).numpy()
            print("features:", k, flush=True)
    rows, cm = [], None
    for k, X in feats.items():
        p = np.empty(len(y), int)
        accs = []
        for f in range(N_FOLDS):
            te = (df.fold == f).to_numpy()
            m = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2000)).fit(X[~te], y[~te])
            p[te] = m.predict(X[te])
            accs.append(accuracy_score(y[te], p[te]))
        rows.append(dict(view=k, acc=np.mean(accs), sd=np.std(accs, ddof=1), f1=f1_score(y, p, average="macro")))
        if k == "full photo":
            cm = confusion_matrix(y, p)
    r = pd.DataFrame(rows).sort_values("acc", ascending=False)
    r.to_csv(OUT / "cue_probe.csv", index=False)
    print(r.round(3).to_string(index=False))
    print("chance (largest class):", round(np.bincount(y).max() / len(y), 3))
    pairs = sorted(((cm[i, j] + cm[j, i], names[i], names[j]) for i in range(9) for j in range(i)), reverse=True)[:6]
    print("most confused:", pairs)
    print("recall:", dict(zip(names, (cm.diagonal() / cm.sum(1)).round(2).tolist())))
    Image.fromarray(np.hstack([np.asarray(f(ims[700])) for f in VIEWS.values()])).save(OUT / "cue_views.png")


if __name__ == "__main__":
    main()
