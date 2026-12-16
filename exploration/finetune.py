"""Fine-tune all of ResNet18 and repeat the split and background tests. Run multi_features.py first.

  normal        full photos
  random        full photos, random split
  backgrounds   half of the training photos get a random training background, redrawn every epoch
  roi           region of interest: everything but the stem is greyed out, then cropped to the stem
The schedule is fixed in advance and the last epoch is used, so test photos never guide training.
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from background_test import GREY
from multi_features import CACHE, OTHERS, OUT, SAMES, all_donors, save
from voting_test import ci
from common import N_FOLDS
from s2_features import load

EPOCHS, BATCH, LR_BODY, LR_HEAD, WD = 15, 32, 1e-4, 1e-3, .05
ARMS = {"normal": "fold", "backgrounds": "fold", "roi": "fold", "random": "fold_random"}
MEAN, STD = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)


def make_roi(df, M):
    """Grey out the background at 512 px, crop a square around the stem with a 5% margin, resize to 224."""
    out = []
    for p, m in zip(df.path, M):
        im = np.asarray(load(p).resize((512, 512), Image.BICUBIC))
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((512, 512), Image.BILINEAR)) > 127
        a = np.where(m[..., None], im, GREY)
        r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
        if len(r):
            side = min(512, int(1.1 * max(np.ptp(r), np.ptp(c)) + 1))
            y0, x0 = (int(np.clip((v[0] + v[-1]) // 2 - side // 2, 0, 512 - side)) for v in (r, c))
            a = a[y0:y0 + side, x0:x0 + side]
        out.append(np.asarray(Image.fromarray(a.astype(np.uint8)).resize((224, 224), Image.BICUBIC)))
    return np.stack(out)


def tensor(a):
    return (torch.from_numpy(np.array(a)).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


def augment(x, rng):
    """Rotation up to 15 degrees, crop of 60-100% of the area, flip and brightness, different for every photo."""
    n = len(x)
    u = lambda lo, hi: torch.from_numpy(rng.uniform(lo, hi, n)).float().to(x.device)
    M, S = MEAN.to(x.device), STD.to(x.device)
    t, s = u(-15, 15) * torch.pi / 180, u(.6, 1).sqrt()
    f = torch.where(u(0, 1) < .5, -1., 1.)
    A = torch.stack([torch.stack([s * t.cos() * f, -s * t.sin(), u(-1, 1) * (1 - s)], 1),
                     torch.stack([s * t.sin() * f, s * t.cos(), u(-1, 1) * (1 - s)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    b = u(.7, 1.3).view(-1, 1, 1, 1)
    return (x * S + M).mul(b).clamp(0, 1).sub(M).div(S)


def train(arm, fold, df, I, max_steps=None):
    seed = 100 * list(ARMS).index(arm) + fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y, tr = df.label.to_numpy(), np.where(df[ARMS[arm]] != fold)[0]
    net = models.resnet18(weights="IMAGENET1K_V1")
    net.fc = torch.nn.Linear(512, 9)
    net = net.to(memory_format=torch.channels_last)
    body = [p for n, p in net.named_parameters() if not n.startswith("fc")]
    opt = torch.optim.AdamW([dict(params=body, lr=LR_BODY), dict(params=net.fc.parameters(), lr=LR_HEAD)], weight_decay=WD)
    per = len(tr) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [LR_BODY, LR_HEAD], total_steps=EPOCHS * per, pct_start=.1)
    w = torch.tensor(len(tr) / (9 * np.bincount(y[tr], minlength=9))).float()
    step, t0 = 0, time.time()
    for ep in range(EPOCHS):
        net.train()
        order, tot = rng.permutation(tr), 0.
        for b in range(per):
            k = np.sort(order[b * BATCH:(b + 1) * BATCH])
            a = np.array(I["roi" if arm == "roi" else "full"][k])
            if arm == "backgrounds":
                use = rng.random(len(k)) < .5
                swapped = np.where(I["mask"][k][..., None], a, I["filled"][np.array(rng.choice(tr, len(k)))])
                a = np.where(use[:, None, None, None], swapped, a)
            x = augment(tensor(a), rng).contiguous(memory_format=torch.channels_last)
            loss = F.cross_entropy(net(x), torch.from_numpy(y[k]), weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
            step += 1
            if max_steps and step == max_steps:
                return net, time.time() - t0
        if ep % 5 == 4:
            print(f"  {arm} fold {fold} epoch {ep + 1} loss {tot / per:.3f} {(time.time() - t0) / 60:.0f} min", flush=True)
    return net, time.time() - t0


def views(arm):
    return ["roi"] if arm == "roi" else ["full"] if arm == "random" else ["full"] + SAMES + OTHERS


def predict(net, arm, te, I, d):
    net.eval()
    out = []
    with torch.inference_mode():
        for v in views(arm):
            p = []
            for i in range(0, len(te), 64):
                k = te[i:i + 64]
                a = I[v][k] if v in I else np.where(I["mask"][k][..., None], I["full"][k], I["filled"][d[v][k]])
                p.append(net(tensor(a).contiguous(memory_format=torch.channels_last)).softmax(1).numpy())
            out.append(np.concatenate(p))
    return np.stack(out)


def report(df, d):
    y, g, rows, hit = df.label.to_numpy(), df.group.to_numpy(), [], {}
    allP = {}
    for arm, col in ARMS.items():
        P = np.zeros((len(views(arm)), len(y), 9), np.float32)
        for f in range(N_FOLDS):
            P[:, df[col] == f] = np.load(CACHE / f"ft_{arm}_{f}.npy")
        allP[arm] = P.astype(np.float16)
        for v, p in zip(views(arm), P.argmax(2)):
            hit.setdefault((arm, v.rstrip("012")), []).append(p == y)
            rows.append(dict(arm=arm, test=v, acc=(p == y).mean(),
                             says_background_species=(p == y[d[v]]).mean() if v in OTHERS else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "finetune.csv", index=False)
    np.savez_compressed(OUT / "finetune_predictions.npz", **allP)
    r["test"] = r.test.str.rstrip("012")
    print(r.groupby(["arm", "test"], sort=False)[["acc", "says_background_species"]].mean().round(3).to_string())
    h = {k: np.mean(v, 0) for k, v in hit.items()}
    out = []
    for a, c in [(("random", "full"), ("normal", "full")), (("normal", "same"), ("normal", "other")),
                 (("backgrounds", "other"), ("normal", "other")), (("backgrounds", "full"), ("normal", "full")),
                 (("roi", "roi"), ("normal", "full")), (("roi", "roi"), ("backgrounds", "full")),
                 (("roi", "roi"), ("backgrounds", "other"))]:
        x = h[a] - h[c]
        lo, hi = 100 * ci(x, g)
        out.append(dict(a=" / ".join(a), b=" / ".join(c), points=100 * x.mean(), low=lo, high=hi))
    out = pd.DataFrame(out)
    out.to_csv(OUT / "finetune_differences.csv", index=False)
    print(out.round(1).to_string())


def main():
    torch.set_num_threads(12)
    df = pd.read_csv(OUT / "split.csv")
    M = np.load(OUT / "stem_masks.npz")["masks"]
    if not (CACHE / "img_roi.npy").exists():
        save(CACHE / "img_roi.npy", make_roi(df, M))
    I = {v: np.load(CACHE / f"img_{v}.npy", mmap_mode="r") for v in ("full", "filled", "roi")} | {"mask": M}
    d = all_donors(df)
    if "--check" in sys.argv:
        k = np.array([100, 500, 900, 1300, 1700])
        show = lambda x: ((x * STD + MEAN) * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        rows = [I["full"][k], I["roi"][k], show(augment(tensor(I["full"][k]), np.random.default_rng(0))),
                show(augment(tensor(I["roi"][k]), np.random.default_rng(1)))]
        Image.fromarray(np.vstack([np.hstack(list(r)) for r in rows])).save(OUT / "finetune_views.png")
        for n in (6, 12):
            torch.set_num_threads(n)
            print(n, "threads:", round(train("backgrounds", 0, df, I, 15)[1] / 15, 2), "s per batch")
        return
    for f in range(N_FOLDS):
        for arm, col in ARMS.items():
            out = CACHE / f"ft_{arm}_{f}.npy"
            if out.exists():
                continue
            net, secs = train(arm, f, df, I)
            te = np.where(df[col] == f)[0]
            P = predict(net, arm, te, I, d)
            torch.save(net.state_dict(), CACHE / f"ft_{arm}_{f}.pt")
            save(out, P)
            acc = (P.argmax(2) == df.label.to_numpy()[te]).mean(1)
            print(f"{arm} fold {f} {secs / 60:.0f} min", dict(zip(views(arm), acc.round(3).tolist())), flush=True)
    report(df, d)


if __name__ == "__main__":
    main()
