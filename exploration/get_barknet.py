"""Balanced sample of BarkNet 1.0 (Carpentier, Giguere and Gaudreault 2018, MIT licence) from the authors' Zenodo copy,
https://zenodo.org/records/11508014

9 species, every tree, up to 8 photos per tree spread evenly over its photos, saved at 512x512 in
~/.cache/bamboo-qpain/barknet/<species>. Zips are checked, read without unpacking, and deleted one at a time.
"""
import hashlib
import json
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

DEST = Path.home() / ".cache" / "bamboo-qpain" / "barknet"
SPECIES = ["EPB", "EPN", "EPO", "EPR", "HEG", "ORA", "OSV", "SAB", "THO"]
PER_TREE = 8


def sample(zpath, sp):
    tmp = DEST / f"{sp}.part"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    trees = defaultdict(list)
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            name = n.rsplit("/", 1)[-1]
            if name.lower().endswith((".jpg", ".jpeg")) and not name.startswith("."):
                tree, s = name.split("_")[:2]
                assert s == sp, n
                trees[int(tree)].append(n)
        for tree, names in trees.items():
            names.sort()
            for j, i in enumerate(np.unique(np.linspace(0, len(names) - 1, PER_TREE).astype(int))):
                with z.open(names[i]) as f:
                    im = Image.open(f).convert("RGB").resize((512, 512), Image.BICUBIC, reducing_gap=3)
                im.save(tmp / f"{sp}_{tree}_{j}.jpg", "JPEG", quality=92)
    n = len(list(tmp.iterdir()))
    tmp.rename(DEST / sp)
    print(sp, len(trees), "trees,", sum(map(len, trees.values())), "photos,", n, "kept", flush=True)


def download(url, zpath):
    """Download to zpath and return its md5 in Zenodo's "md5:..." form; a dropped connection counts as a mismatch."""
    md5 = hashlib.md5()
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(zpath, "wb") as o:
            while b := r.read(1 << 20):
                md5.update(b)
                o.write(b)
    except OSError as e:
        print("download interrupted:", e, flush=True)
        return None
    return "md5:" + md5.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen("https://zenodo.org/api/records/11508014", timeout=60) as r:
        files = {f["key"]: f for f in json.load(r)["files"]}
    for sp in SPECIES:
        if (DEST / sp).exists():
            continue
        f, zpath = files[f"{sp}.zip"], DEST / f"{sp}.zip"
        for attempt in range(1, 4):
            if download(f["links"]["self"], zpath) == f["checksum"]:
                break
            print(f"{sp}: checksum does not match (attempt {attempt})", flush=True)
        else:
            raise SystemExit(f"{sp}: checksum does not match after 3 attempts")
        sample(zpath, sp)
        zpath.unlink()
    print("done")


if __name__ == "__main__":
    main()
