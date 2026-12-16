"""Copy the photos, re-encoded to JPEG as the pipeline does (one extra JPEG pass), to a folder for a private Kaggle dataset."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import OUT
from s2_features import load

dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
for i, p in enumerate(pd.read_csv(OUT / "split.csv").path):
    load(p).save(dest / f"{i:04d}.jpg", "JPEG", quality=90)
