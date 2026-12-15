"""The quantum layer, twice: as a Qiskit circuit and as an exact, batched PyTorch simulation.

Training uses the PyTorch version because Qiskit's EstimatorQNN evaluates gradients one sample and
one parameter at a time. test_quantum.py checks that outputs and gradients agree with Qiskit.
Qubit i is bit i of the basis index (Qiskit's little-endian order).
"""
import math
import torch
import torch.nn as nn


def qiskit_circuit(nq, layers, encoding):
    """Returns (circuit, input_params, weight_params)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import real_amplitudes, zz_feature_map
    if encoding == "zz":
        fmap = zz_feature_map(nq, reps=1, entanglement="full")
        inputs = list(fmap.parameters)
    else:
        x = ParameterVector("x", nq)
        fmap = QuantumCircuit(nq)
        for i in range(nq):
            fmap.ry(x[i], i)
        inputs = list(x)
    ansatz = real_amplitudes(nq, reps=layers, entanglement="reverse_linear")
    qc = QuantumCircuit(nq)
    qc.compose(fmap, inplace=True)
    qc.compose(ansatz, inplace=True)
    return qc, inputs, list(ansatz.parameters)


class QuantumLayer(nn.Module):
    """x (batch, nq) angles -> <Z_i> for each qubit."""

    def __init__(self, nq, layers=2, encoding="zz"):
        super().__init__()
        self.nq, self.layers, self.encoding = nq, layers, encoding
        self.theta = nn.Parameter(torch.empty(nq * (layers + 1)).uniform_(-math.pi, math.pi))
        idx = torch.arange(2 ** nq)
        bits = torch.stack([(idx >> i) & 1 for i in range(nq)])
        self.register_buffer("bits", bits.float())
        self.register_buffer("z", 1 - 2 * bits.float())
        pairs = [(i, j) for i in range(nq) for j in range(i + 1, nq)]
        self.pi, self.pj = [p[0] for p in pairs], [p[1] for p in pairs]
        self.register_buffer("xor", (bits[self.pi] ^ bits[self.pj]).float())
        perm = idx.clone()                       # reverse_linear CX chain: (n-2,n-1), ..., (0,1)
        for c in range(nq - 1):                  # composed so that new_state = state[perm]
            perm = perm ^ (((perm >> c) & 1) << (c + 1))
        self.register_buffer("perm", perm)

    def ry(self, s, q, t):
        """t: scalar or (batch,) angle."""
        c, n = torch.cos(t / 2), torch.sin(t / 2)
        if t.ndim:
            c, n = c[:, None, None], n[:, None, None]
        v = s.reshape(s.shape[0], -1, 2, 2 ** q)
        a, b = v[:, :, 0], v[:, :, 1]
        return torch.stack([c * a - n * b, n * a + c * b], 2).reshape(s.shape)

    def forward(self, x):
        n, dim = self.nq, 2 ** self.nq
        if self.encoding == "zz":
            phase = 2 * x @ self.bits + 2 * ((math.pi - x[:, self.pi]) * (math.pi - x[:, self.pj])) @ self.xor
            # RealAmplitudes is a real matrix, so real and imaginary parts evolve separately
            s = torch.cat([torch.cos(phase), torch.sin(phase)]) / math.sqrt(dim)
        else:
            s = torch.zeros(len(x), dim, dtype=x.dtype)
            s[:, 0] = 1
            for q in range(n):
                s = self.ry(s, q, x[:, q])
        for l in range(self.layers + 1):
            for q in range(n):
                s = self.ry(s, q, self.theta[l * n + q])
            if l < self.layers:
                s = s[:, self.perm]
        p = s ** 2
        if self.encoding == "zz":
            p = p[:len(x)] + p[len(x):]
        return p @ self.z.T
