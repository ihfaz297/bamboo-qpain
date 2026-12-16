"""Does a random split inflate accuracy on another plant dataset? BarkNet records which tree each photo shows,
so here the groups are known rather than guessed. Run get_barknet.py first."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from get_barknet import DEST, SPECIES
from multi_features import NETS, OUT, backbone
from voting_test import ci, fit_lr, vote


def main():
    paths = [p for s in SPECIES for p in sorted((DEST / s).glob("*.jpg"))]
    y = np.array([SPECIES.index(p.parent.name) for p in paths])
    tree = pd.factorize(np.array(["_".join(p.stem.split("_")[:2]) for p in paths]))[0]
    print(len(paths), "photos,", tree.max() + 1, "trees", np.bincount(y), flush=True)
    mean, std = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)
    X = np.stack([np.asarray(Image.open(p).resize((224, 224), Image.BICUBIC)) for p in paths])
    splits = {"random": StratifiedKFold(5, shuffle=True, random_state=0).split(X, y),
              "by tree": StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, tree)}
    splits = {k: list(v) for k, v in splits.items()}
    P = {k: np.zeros((len(NETS), len(y), len(SPECIES))) for k in splits}
    for n, name in enumerate(NETS):
        net = backbone(name)
        with torch.inference_mode():
            F = np.concatenate([net((torch.from_numpy(X[i:i + 32]).permute(0, 3, 1, 2) / 255 - mean) / std).numpy()
                                for i in range(0, len(X), 32)])
        del net
        for s, folds in splits.items():
            for tr, te in folds:
                P[s][n, te] = fit_lr({"full": F}, ["full"], tr, y)(F[te])
            print(name, s, round((P[s][n].argmax(1) == y).mean(), 3), flush=True)
    rows = []
    for n, name in list(enumerate(NETS)) + [(None, "vote of five")]:
        hit = {s: (vote(P[s]) if n is None else P[s][n].argmax(1)) == y for s in splits}
        d = hit["random"].astype(float) - hit["by tree"]
        lo, hi = 100 * ci(d, tree)
        rows.append({"model": name, "random": 100 * hit["random"].mean(), "by tree": 100 * hit["by tree"].mean(),
                     "difference": 100 * d.mean(), "low": lo, "high": hi, "photos": len(y), "trees": tree.max() + 1})
    r = pd.DataFrame(rows).round(2)
    r.to_csv(OUT / "barknet_split.csv", index=False)
    print(r.to_string())


if __name__ == "__main__":
    main()
