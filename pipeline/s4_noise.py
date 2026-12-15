"""Run the trained circuits in Qiskit Aer with depolarizing gate noise and 1024 shots."""
import numpy as np
import pandas as pd
import torch
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from sklearn.metrics import accuracy_score, f1_score
from common import *
from quantum import qiskit_circuit

LEVELS = [0, .001, .005, .01, .02, .05]   # two-qubit gate error; one-qubit error is a tenth of it
SHOTS = 1024


def main():
    y = pd.read_csv(OUT / "split.csv").label.to_numpy()
    rng, rows = np.random.default_rng(0), []
    for kind in ("q_zz", "q_ry"):
        for fold in range(N_FOLDS):
            m = torch.load(OUT / f"trained_{kind}_fold{fold}.pt", weights_only=False)
            n, st, te = m["nq"], m["state"], m["test"]
            qc, ip, wp = qiskit_circuit(n, m["layers"], kind[2:])
            qc = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=0)
            cx = qc.count_ops()["cx"]
            qc = qc.assign_parameters(dict(zip(wp, st["mid.theta"].tolist())))
            qc.save_probabilities()
            A = m["angles"].double().numpy()
            binds = [{p: A[:, i].tolist() for i, p in enumerate(ip)}]
            z = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
            for p2 in LEVELS:
                nm = NoiseModel()
                if p2:
                    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
                    nm.add_all_qubit_quantum_error(depolarizing_error(p2 / 10, 1), ["sx", "x"])
                sim = AerSimulator(method="density_matrix", noise_model=nm)
                res = sim.run(qc, parameter_binds=binds, shots=1).result()
                P = np.array([res.data(i)["probabilities"] for i in range(len(A))]).clip(0)
                P /= P.sum(1, keepdims=True)
                for mode, Q in (("exact", P), ("1024 shots", rng.multinomial(SHOTS, P) / SHOTS)):
                    logits = (Q @ z) @ st["head.weight"].numpy().T + st["head.bias"].numpy()
                    pr = logits.argmax(1)
                    rows.append(dict(kind=kind, fold=fold, p2=p2, mode=mode, cx=cx, acc=accuracy_score(y[te], pr),
                                     f1=f1_score(y[te], pr, average="macro")))
            print(kind, fold, "done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "noise.csv", index=False)
    print(r.groupby(["kind", "mode", "p2"], sort=False).acc.mean().unstack().round(3))


if __name__ == "__main__":
    main()
