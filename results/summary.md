# Results

1921 unique images, 97 photo groups, 5-fold grouped cross-validation.

## Split check (logistic regression on 512 features)

| split | accuracy | macro-F1 |
|---|---|---|
| random | 0.906 ± 0.013 | 0.904 ± 0.014 |
| blocks of 10 | 0.857 ± 0.018 | 0.852 ± 0.022 |
| blocks of 20 | 0.839 ± 0.050 | 0.832 ± 0.051 |
| blocks of 40 | 0.805 ± 0.046 | 0.751 ± 0.080 |

## Main comparison (mean ± SD over folds, 3 seeds averaged)

| kind | middle params | accuracy | macro-F1 |
|---|---|---|---|
| Quantum (ZZ) | 18 | 0.291 ± 0.013 | 0.265 ± 0.017 |
| Quantum (RY) | 18 | 0.691 ± 0.057 | 0.679 ± 0.060 |
| Classical twin | 18 | 0.719 ± 0.037 | 0.703 ± 0.029 |
| Classical dense | 42 | 0.713 ± 0.061 | 0.703 ± 0.057 |
| No middle layer | 0 | 0.736 ± 0.042 | 0.724 ± 0.037 |

## Paired accuracy differences (bootstrap over photo groups)

| comparison | difference | 95% CI |
|---|---|---|
| Quantum (ZZ) − Classical twin | -0.428 | [-0.467, -0.387] |
| Quantum (ZZ) − Classical dense | -0.422 | [-0.463, -0.380] |
| Quantum (ZZ) − No middle layer | -0.445 | [-0.482, -0.407] |
| Quantum (RY) − Classical twin | -0.028 | [-0.053, -0.004] |
| Quantum (RY) − Classical dense | -0.023 | [-0.040, -0.006] |
| Quantum (RY) − No middle layer | -0.045 | [-0.070, -0.023] |

## Accuracy by training fraction

| frac | Quantum (ZZ) | Quantum (RY) | Classical twin | Classical dense | No middle layer |
|---|---|---|---|---|---|
| 0.1 | 0.242 | 0.423 | 0.495 | 0.507 | 0.572 |
| 0.25 | 0.312 | 0.579 | 0.603 | 0.602 | 0.674 |
| 0.5 | 0.309 | 0.65 | 0.671 | 0.647 | 0.705 |
| 1.0 | 0.291 | 0.691 | 0.719 | 0.713 | 0.736 |

## Circuit size: accuracy by qubits (1 seed)

| kind | layers | 4 | 6 | 8 |
|---|---|---|---|---|
| c_twin | 2 | 0.66 | 0.734 | 0.736 |
| none | 2 | 0.681 | 0.737 | 0.765 |
| q_ry | 1 | 0.627 | 0.682 | 0.69 |
| q_ry | 2 | 0.626 | 0.702 | 0.736 |
| q_ry | 3 | 0.623 | 0.707 | 0.69 |
| q_zz | 1 | 0.28 | 0.247 | 0.253 |
| q_zz | 2 | 0.242 | 0.307 | 0.362 |
| q_zz | 3 | 0.258 | 0.257 | 0.312 |

## Gate noise, 1024 shots (CX gates: ZZ 40, RY 10)

| p2 | Quantum (RY) | Quantum (ZZ) |
|---|---|---|
| 0.0 | 0.701 | 0.303 |
| 0.001 | 0.701 | 0.301 |
| 0.005 | 0.699 | 0.296 |
| 0.01 | 0.7 | 0.301 |
| 0.02 | 0.702 | 0.286 |
| 0.05 | 0.711 | 0.244 |

## Recall by species

| species | Quantum (ZZ) | Quantum (RY) | Classical twin | Classical dense | No middle layer |
|---|---|---|---|---|---|
| Betua | 0.261 | 0.746 | 0.758 | 0.765 | 0.745 |
| Bhudum | 0.271 | 0.578 | 0.647 | 0.584 | 0.705 |
| Chaina | 0.272 | 0.73 | 0.794 | 0.763 | 0.786 |
| Ghati | 0.484 | 0.854 | 0.867 | 0.864 | 0.9 |
| Hedge | 0.456 | 0.739 | 0.667 | 0.728 | 0.676 |
| Kanta | 0.251 | 0.676 | 0.712 | 0.713 | 0.727 |
| Mirtinga | 0.072 | 0.509 | 0.623 | 0.567 | 0.593 |
| Sharna | 0.428 | 0.747 | 0.703 | 0.737 | 0.771 |
| Sine kais | 0.223 | 0.662 | 0.65 | 0.697 | 0.697 |

## Bhudum recall by file type

| ext | Quantum (ZZ) | Quantum (RY) | Classical twin | Classical dense | No middle layer |
|---|---|---|---|---|---|
| .jpg | 0.263 | 0.644 | 0.644 | 0.661 | 0.701 |
| .png | 0.295 | 0.399 | 0.656 | 0.377 | 0.716 |