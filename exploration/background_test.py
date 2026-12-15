"""Does the classifier use the stem or the background?

Frozen ResNet18 + logistic regression, grouped folds. Background donors always come from the same fold as the
photo they are pasted into, so no test background is ever seen in training.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import OUT, N_FOLDS
from s2_features import load, norm

GREY = np.array([124, 116, 104], np.uint8)
N_RAND = 3


def donors(df, rng, rule):
    out = np.empty(len(df), int)
    for i, (f, y) in enumerate(zip(df.fold, df.label)):
        ok = (df.fold == f).to_numpy(copy=True)
        if rule == "same":
            ok &= (df.label == y).to_numpy()
            ok[i] = False
        elif rule == "other":
            # species first, so every other species is equally likely
            ok &= (df.label == rng.choice(np.setdiff1d(df.label.unique(), y))).to_numpy()
        out[i] = rng.choice(np.where(ok)[0])
    return out


def main():
    torch.set_num_threads(10)
    rng = np.random.default_rng(0)
    df = pd.read_csv(OUT / "split.csv")
    y, names = df.label.to_numpy(), sorted(df.species.unique())
    X = np.stack([np.asarray(load(p).resize((224, 224), Image.BICUBIC)) for p in df.path])
    M = np.load(OUT / "stem_masks.npz")["masks"]
    k = np.ones((9, 9), np.uint8)
    wide = np.stack([cv2.dilate(m.astype(np.uint8), k) for m in M]).astype(bool)      # leave no stem edge behind
    filled = np.stack([cv2.inpaint(x, w.astype(np.uint8), 3, cv2.INPAINT_TELEA) for x, w in zip(X, wide)])
    print("backgrounds filled", flush=True)
    d_same, d_other = donors(df, rng, "same"), donors(df, rng, "other")
    d_rand = [donors(df, rng, "any") for _ in range(N_RAND)]
    paste = lambda d: np.where(M[..., None], X, filled[d])
    views = {
        "full photo": lambda: X,
        "stem only": lambda: np.where(M[..., None], X, GREY),
        "background only": lambda: np.where(wide[..., None], GREY, X),
        "background only, stem filled in": lambda: filled,
        "outline only": lambda: np.where(M[..., None], np.uint8(255), GREY),
        "stem on same-species background": lambda: paste(d_same),
        "stem on other-species background": lambda: paste(d_other),
        **{f"rand{j}": (lambda j=j: paste(d_rand[j])) for j in range(N_RAND)},
    }
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    F, sample = {}, []
    with torch.inference_mode():
        for v, f in views.items():
            im = f().astype(np.uint8)
            F[v] = torch.cat([net(torch.stack([norm(Image.fromarray(a)) for a in im[i:i + 64]])) for i in range(0, len(im), 64)]).numpy()
            if not v.startswith("rand"):
                sample.append(np.hstack(im[[100, 500, 900, 1300, 1700]]))
            print("features:", v, flush=True)
    Image.fromarray(np.vstack(sample)).save(OUT / "background_views.png")

    trainsets = {"full photo": ["full photo"], "stem only": ["stem only"], "background only": ["background only"],
                 "background only, stem filled in": ["background only, stem filled in"], "outline only": ["outline only"],
                 "full photo + random backgrounds": ["full photo"] + [f"rand{j}" for j in range(N_RAND)]}
    tests = [v for v in views if not v.startswith("rand")]
    plan = {"full photo": tests, "full photo + random backgrounds": tests,
            "stem only": ["stem only", "stem on other-species background"]}
    rows = []
    for tr_name, vs in trainsets.items():
        for f in range(N_FOLDS):
            te = (df.fold == f).to_numpy()
            m = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=3000))
            m.fit(np.concatenate([F[v][~te] for v in vs]), np.tile(y[~te], len(vs)))
            for t in plan.get(tr_name, [tr_name]):
                p = m.predict(F[t][te])
                rows.append(dict(train=tr_name, test=t, fold=f, acc=(p == y[te]).mean(),
                                 says_background_species=(p == y[d_other][te]).mean() if "other-species" in t or t == "full photo" else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "background_test.csv", index=False)
    print(r.groupby(["train", "test"], sort=False)[["acc", "says_background_species"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
