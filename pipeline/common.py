"""Shared paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORIGINALS = ROOT / "Bamboo Grids Original Images"   # read-only; the augmented folder is never used
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

N_FOLDS = 5
BLOCK = 20          # consecutive photo numbers kept together in one split
DHASH_LINK = 30     # of 256 bits: images at least this similar share a group
N_AUG = 4           # augmented views per image (used for training images only)
SPLIT_SEED = 0
