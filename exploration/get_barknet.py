"""Download a balanced sample of BarkNet 1.0 Part 1 (Carpentier et al., MIT licence, doi 10.17632/zgr7r2r4nt.1).

5 species, every tree, up to 8 photos per tree spread evenly over its photos. Saved at 512x512 to ~/.cache/bamboo-qpain/barknet.
"""
import hashlib
import io
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

DEST = Path.home() / ".cache" / "bamboo-qpain" / "barknet"
SPECIES = ["CHR", "EPB", "EPN", "EPO", "EPR"]      # ERB has a single tree
PER_TREE = 8


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    trees = defaultdict(list)
    for f in json.loads(get("https://data.mendeley.com/public-api/datasets/zgr7r2r4nt"))["files"]:
        tree, sp = f["filename"].split("_")[:2]
        if sp in SPECIES:
            trees[sp, int(tree)].append(f)
    pick = []
    for k, fs in sorted(trees.items()):
        fs.sort(key=lambda f: f["filename"])
        pick += [(k, fs[i]) for i in np.unique(np.linspace(0, len(fs) - 1, PER_TREE).astype(int))]
    print(len(trees), "trees,", len(pick), "photos,", round(sum(f["content_details"]["size"] for _, f in pick) / 1e9, 2), "GB to fetch", flush=True)
    failed = []
    for n, ((sp, tree), f) in enumerate(pick):
        out = DEST / f"{sp}_{tree}_{f['id'][:8]}.jpg"
        if out.exists():
            continue
        for wait in (5, 30, None):
            try:
                b = get(f["content_details"]["download_url"])
                if hashlib.sha256(b).hexdigest() != f["content_details"]["sha256_hash"]:
                    raise OSError("checksum does not match")
                im = Image.open(io.BytesIO(b)).convert("RGB").resize((512, 512), Image.BICUBIC)
                tmp = out.with_suffix(".part")
                im.save(tmp, "JPEG", quality=92)
                tmp.replace(out)
                break
            except OSError as e:
                if wait is None:
                    failed.append(f["filename"])
                    print("failed", f["filename"], e, flush=True)
                else:
                    time.sleep(wait)
        if len(failed) > 10:
            raise SystemExit("too many failures, stopping")
        if n % 100 == 0:
            print(n, "/", len(pick), flush=True)
    print("done,", len(list(DEST.glob("*.jpg"))), "photos saved,", len(failed), "failed")


if __name__ == "__main__":
    main()
