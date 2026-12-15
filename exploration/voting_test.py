"""Majority voting over five CNNs (the method of Sawarkar et al. 2024) with random and grouped splits, and on
swapped backgrounds. Run multi_features.py first.

Two ways to train the last layer:
  paper: the settings printed in the paper (batch 16, lr 0.001, 50 epochs, step 3, gamma 0.01, augmentation).
         The optimiser isn't stated; SGD with momentum 0.9 is assumed.
  lr:    logistic regression, trained to convergence.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from multi_features import AUGS, CACHE, NETS, OTHERS, OUT, RANDS, SAMES, all_donors, save
from common import N_FOLDS

SPLITS = {"random": "fold_random", "blocks of 20": "fold20", "blocks of 40": "fold40"}
TESTS = ["full"] + SAMES + OTHERS
RECIPES = {("paper", "normal"): ["full"] + AUGS, ("paper", "random backgrounds"): ["full"] + AUGS + RANDS,
           ("lr", "normal"): ["full"], ("lr", "random backgrounds"): ["full"] + RANDS}


def fit_paper(F, views, tr, y, seed=0):
    torch.manual_seed(seed)
    X = [torch.from_numpy(F[v][tr]) for v in views]
    t, dim = torch.from_numpy(y[tr]), X[0].shape[1]
    head = torch.nn.Linear(dim, 9)
    opt = torch.optim.SGD(head.parameters(), 1e-3, momentum=.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, 3, .01)
    for _ in range(50):
        order, view = torch.randperm(len(t)), torch.randint(0, len(X), (len(t),))
        for k in order.split(16):
            x = torch.stack([X[view[i]][i] for i in k])
            loss = torch.nn.functional.cross_entropy(head(x), t[k])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return lambda a: head(torch.from_numpy(a)).softmax(1).detach().numpy()


def fit_lr(F, views, tr, y):
    m = make_pipeline(StandardScaler(copy=False), LogisticRegression(alpha=100, max_iter=3000))
    m.fit(np.concatenate([F[v][tr] for v in views]), np.tile(y[tr], len(views)))
    return lambda a: m.predict_proba(a.copy())


def vote(P):
    """P: networks x photos x classes. Most votes wins; ties go to the tied class with the higher mean probability."""
    votes = np.eye(P.shape[2])[P.argmax(2)].sum(0)
    return (votes + P.mean(0) * .5).argmax(1)


def ci(d, group, n=10000):
    """95% interval of a mean per-photo difference, resampling whole photo groups."""
    s, c = np.bincount(group, d), np.bincount(group)
    k = np.random.default_rng(0).integers(0, len(c), (n, len(c)))
    return np.percentile(s[k].sum(1) / c[k].sum(1), [2.5, 97.5])


def main():
    torch.set_num_threads(6)
    df = pd.read_csv(OUT / "split.csv")
    y = df.label.to_numpy()
    for name in NETS:
        F = None
        for (recipe, train), views in RECIPES.items():
            for split, col in SPLITS.items():
                if train != "normal" and split != "blocks of 20":
                    continue        # backgrounds were drawn within the blocks-of-20 folds
                f = CACHE / f"pred_{name}_{recipe}_{train}_{split}.npy".replace(" ", "-")
                if f.exists():
                    continue
                F = F or {v: np.load(CACHE / f"{name}_{v}.npy") for v in TESTS + AUGS + RANDS}
                tests = TESTS if split == "blocks of 20" else ["full"]
                P = np.zeros((len(tests), len(y), 9), np.float32)
                for k in range(N_FOLDS):
                    te = (df[col] == k).to_numpy()
                    predict = (fit_paper if recipe == "paper" else fit_lr)(F, views, np.where(~te)[0], y)
                    for j, t in enumerate(tests):
                        P[j, te] = predict(F[t][te])
                save(f, P)
                print(name, recipe, train, split, "acc", round((P[0].argmax(1) == y).mean(), 3), flush=True)

    d, rows, hit = all_donors(df), [], {}
    for recipe, train in RECIPES:
        for split in SPLITS:
            if train != "normal" and split != "blocks of 20":
                continue
            P = np.stack([np.load(CACHE / f"pred_{n}_{recipe}_{train}_{split}.npy".replace(" ", "-")) for n in NETS])
            for j in range(P.shape[1]):
                t = TESTS[j]
                preds = {n: P[i, j].argmax(1) for i, n in enumerate(NETS)} | {"vote of five": vote(P[:, j])}
                for n, p in preds.items():
                    hit.setdefault((recipe, train, split, t[:-1] if t != "full" else t, n), []).append(p == y)
                    rows.append(dict(recipe=recipe, train=train, split=split, test=t, model=n, acc=(p == y).mean(),
                                     says_background_species=(p == y[d[t]]).mean() if t in OTHERS else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "voting_test.csv", index=False)
    r["test"] = r.test.str.rstrip("012")
    print(r.pivot_table(index=["recipe", "train", "split", "test"], columns="model", values="acc", sort=False).round(3).to_string())
    print(r[r.test == "other"].pivot_table(index=["recipe", "train"], columns="model", values="says_background_species").round(3).to_string())
    h = {k: np.mean(v, 0) for k, v in hit.items()}
    g20, g40, b = df.group.to_numpy(), df.group40.to_numpy(), "blocks of 20"
    diffs = []
    for rec in ("paper", "lr"):
        for n in ("resnet18", "vote of five"):
            N = (rec, "normal")
            for what, a, c, g in [
                ("random split - blocks of 20", (*N, "random", "full", n), (*N, b, "full", n), g20),
                ("random split - blocks of 40", (*N, "random", "full", n), (*N, "blocks of 40", "full", n), g40),
                ("same - other background", (*N, b, "same", n), (*N, b, "other", n), g20),
                ("fix - normal, other background", (rec, "random backgrounds", b, "other", n), (*N, b, "other", n), g20),
                ("fix - normal, full photo", (rec, "random backgrounds", b, "full", n), (*N, b, "full", n), g20)]:
                x = h[a] - h[c]
                diffs.append(dict(recipe=rec, model=n, difference=what, points=100 * x.mean(), low=100 * ci(x, g)[0], high=100 * ci(x, g)[1]))
        for s, t in [("random", "full"), (b, "full"), (b, "other")]:
            x = h[rec, "normal", s, t, "vote of five"] - h[rec, "normal", s, t, "resnet18"]
            lo, hi = 100 * ci(x, g20)
            diffs.append(dict(recipe=rec, model="vote - resnet18", difference=f"{s}, {t}", points=100 * x.mean(), low=lo, high=hi))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(OUT / "voting_differences.csv", index=False)
    print(diffs.round(1).to_string())


if __name__ == "__main__":
    main()
