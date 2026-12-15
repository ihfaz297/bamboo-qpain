"""Every model is identical except for the small middle layer."""
import math
import torch
import torch.nn as nn
from quantum import QuantumLayer


class Grouped(nn.Module):
    """Classical twin: 2x2 blocks + bias + tanh = 3*nq parameters, same as the 2-layer circuit."""

    def __init__(self, nq):
        super().__init__()
        self.w = nn.Parameter(torch.randn(nq // 2, 2, 2) / math.sqrt(2))
        self.b = nn.Parameter(torch.zeros(nq))

    def forward(self, z):
        return torch.tanh(torch.einsum("bgi,gio->bgo", z.reshape(len(z), -1, 2), self.w).flatten(1) + self.b)


class Net(nn.Module):
    def __init__(self, kind, nq=6, layers=2, dim=512, classes=9):
        super().__init__()
        self.down = nn.Linear(dim, nq)
        self.scale = 1.0
        if kind in ("q_zz", "q_ry"):
            self.mid = QuantumLayer(nq, layers, kind[2:])
            self.scale = math.pi if kind == "q_zz" else math.pi / 2
        elif kind == "c_twin":
            self.mid = Grouped(nq)
        elif kind == "c_dense":
            self.mid = nn.Sequential(nn.Linear(nq, nq), nn.Tanh())
        elif kind == "none":
            self.mid = nn.Identity()
        else:
            raise ValueError(kind)
        self.head = nn.Linear(nq, classes)

    def angles(self, f):
        return torch.tanh(self.down(f)) * self.scale

    def forward(self, f):
        return self.head(self.mid(self.angles(f)))
