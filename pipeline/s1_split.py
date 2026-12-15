"""Drop exact duplicates, group photos of the same scene, and assign CV folds."""
import hashlib
import re
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from common import *


def dhash(im):
    a = np.asarray(im.convert("L").resize((17, 16)), dtype=int)
    return (a[:, 1:] > a[:, :-1]).ravel()


def make_groups(df, links, block):
    """Blocks of consecutive numbers per (species, file type), merged where images are near-duplicates."""
    key = (df.species + "|" + df.ext + "|" + (df.seq // block).astype(str)).to_numpy()
    parent = {k: k for k in key}

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k
    for i, j in links:
        parent[find(key[i])] = find(key[j])
    return pd.factorize(np.array([find(k) for k in key]))[0]


def folds_for(y, groups, seed=SPLIT_SEED):
    f = np.empty(len(y), int)
    cv = (StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed) if groups is None
          else StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed))
    for k, (_, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        f[te] = k
    return f


def main():
    rows, hashes, seen, dropped = [], [], {}, []
    for p in sorted(ORIGINALS.rglob("*")):
        if not p.is_file():
            continue
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        rel = p.relative_to(ROOT).as_posix()
        if md5 in seen:
            dropped.append((rel, seen[md5]))
            continue
        seen[md5] = rel
        rows.append(dict(path=rel, species=p.parent.name, ext=p.suffix.lower(),
                         num=int(re.search(r"\((\d+)\)", p.name).group(1))))
        hashes.append(dhash(Image.open(p)))
    df = pd.DataFrame(rows)
    df["label"] = pd.factorize(df.species, sort=True)[0]
    df["seq"] = df.groupby(["species", "ext"]).num.rank(method="first").astype(int) - 1

    h = np.array(hashes, dtype=np.float32)
    d = h @ (1 - h.T)
    links = np.argwhere(np.triu(d + d.T <= DHASH_LINK, 1))
    assert all(df.label[i] == df.label[j] for i, j in links), "near-duplicate across species"

    df["fold_random"] = folds_for(df.label, None)
    for b in (10, BLOCK, 40):
        g = make_groups(df, links, b)
        df[f"group{b}"] = g
        df[f"fold{b}"] = folds_for(df.label, g)
    df["group"], df["fold"] = df[f"group{BLOCK}"], df[f"fold{BLOCK}"]
    assert df.groupby("group").fold.nunique().max() == 1
    df.to_csv(OUT / "split.csv", index=False)
    pd.DataFrame(dropped, columns=["dropped", "kept"]).to_csv(OUT / "dropped_duplicates.csv", index=False)
    print(f"{len(df)} images, {len(dropped)} duplicates dropped, {df.group.nunique()} groups")
    print(pd.crosstab(df.species, df.fold))


if __name__ == "__main__":
    main()
