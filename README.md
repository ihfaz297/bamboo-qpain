# Hybrid quantum-classical bamboo classification

Classifies nine Bangladeshi bamboo species with a small quantum circuit between a frozen ResNet18 and a
linear output layer, and compares it with classical layers of similar size.

```
image -> ResNet18 (frozen) -> 512 features -> Linear(512, 6) + tanh -> middle layer -> Linear(6, 9)
```

The middle layer is the only part that changes:

| Name | Middle layer | Parameters |
|---|---|---|
| `q_zz` | 6 qubits, ZZ feature map + RealAmplitudes (2 layers) | 18 |
| `q_ry` | 6 qubits, RY angle encoding + RealAmplitudes (2 layers) | 18 |
| `c_twin` | classical, 2x2 blocks + tanh | 18 |
| `c_dense` | classical, dense 6x6 + tanh | 42 |
| `none` | nothing | 0 |

## Data

[BambooBD v2](https://data.mendeley.com/datasets/d8ykgfp2b2/2) by Rabbani Nuha, Efad and Anjum (CC BY 4.0,
DOI 10.17632/d8ykgfp2b2.2). The images are not in this repository. Download the zip and put
`Bamboo Grids Original Images/` in the repository root. The dataset's own augmented images are not used.

## Avoiding leakage

- 39 exact duplicates are removed, leaving 1,921 images.
- Neighbouring photos often show the same stem, so runs of 20 consecutive photo numbers stay in the same fold.
  Near-duplicates are also kept together.
- Augmentation is applied after splitting, to training images only.
- `results/split_check.csv` compares this with an ordinary random split.

## Run

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r pipeline/requirements.txt
python pipeline/run_all.py
```

| Step | What it does |
|---|---|
| `s1_split.py` | removes duplicates, groups photos, assigns 5 folds |
| `s2_features.py` | ResNet18 features for clean and augmented views |
| `s3_train.py` | split check, main comparison, low-data runs, circuit-size sweep |
| `s4_noise.py` | trained circuits in Qiskit Aer with gate noise and 1,024 shots |
| `s5_report.py` | writes `results/summary.md` and `results/figures.png` |

Training uses an exact PyTorch simulation of the Qiskit circuit for speed. `test_quantum.py` checks its outputs and
gradients against Qiskit, and runs in CI.
