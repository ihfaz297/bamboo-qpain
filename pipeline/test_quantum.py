"""The PyTorch simulation must equal Qiskit, in value and gradient."""
import numpy as np
import pytest
import torch
from qiskit.quantum_info import SparsePauliOp, Statevector
from quantum import QuantumLayer, qiskit_circuit


def z_ops(n):
    return [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], n) for i in range(n)]


@pytest.mark.parametrize("enc", ["zz", "ry"])
@pytest.mark.parametrize("nq,layers", [(4, 1), (6, 2), (8, 3)])
def test_values(enc, nq, layers):
    torch.manual_seed(1)
    q = QuantumLayer(nq, layers, enc).double()
    x = (torch.rand(4, nq, dtype=torch.double) * 2 - 1) * torch.pi
    qc, ip, wp = qiskit_circuit(nq, layers, enc)
    assert len(wp) == q.theta.numel()
    ref = []
    for row in x:
        b = dict(zip(ip, row.tolist())) | dict(zip(wp, q.theta.tolist()))
        sv = Statevector(qc.assign_parameters(b))
        ref.append([sv.expectation_value(o).real for o in z_ops(nq)])
    assert np.allclose(q(x).detach().numpy(), ref, atol=1e-10)


@pytest.mark.parametrize("enc", ["zz", "ry"])
def test_gradients_match_qiskit_ml(enc):
    from qiskit.primitives import StatevectorEstimator
    from qiskit_machine_learning.gradients import ParamShiftEstimatorGradient
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    torch.manual_seed(2)
    n = 3
    q = QuantumLayer(n, 2, enc).double()
    x = (torch.rand(2, n, dtype=torch.double) * 2 - 1) * torch.pi
    qc, ip, wp = qiskit_circuit(n, 2, enc)
    est = StatevectorEstimator(default_precision=0.0)
    qnn = EstimatorQNN(circuit=qc, estimator=est, observables=z_ops(n), input_params=ip, weight_params=wp,
                       gradient=ParamShiftEstimatorGradient(est), input_gradients=True, default_precision=0.0)
    gx, gw = qnn.backward(x.numpy(), q.theta.detach().numpy())
    for b in range(2):
        jx, jw = torch.autograd.functional.jacobian(
            lambda a, t: torch.func.functional_call(q, {"theta": t}, (a[None],))[0], (x[b], q.theta.detach()))
        assert np.allclose(jx, gx[b], atol=1e-6)
        assert np.allclose(jw, gw[b], atol=1e-6)
