import numpy as np
import pennylane as qml
from scipy.linalg import block_diag as _bdiag
from functools import lru_cache
import cirq
import mitiq
from mitiq import zne
from mitiq.zne.scaling import fold_gates_at_random, fold_global
from mitiq.zne.inference import RichardsonFactory, LinearFactory

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def _I(k):
    return np.eye(max(1, 2**k), dtype=complex)


def _P(a, b):
    a, b = max(1, a), max(1, b)
    if a == 1:
        return np.eye(b, dtype=complex)
    if b == 1:
        return np.eye(a, dtype=complex)
    M = np.zeros((a * b, a * b), dtype=complex)
    for v in range(b):
        for z in range(a):
            M[z * b + v, v * a + z] = 1.0
    return M


def _embed(core, n, m):
    N = 2 ** (n + m)
    if core.shape[0] == N:
        return core
    lvl = int(round(np.log2(core.shape[0])))
    extra = [np.eye(2**k, dtype=complex) for k in range(lvl, n + m)]
    blocks = [core] + extra
    total = sum(b.shape[0] for b in blocks)
    if total < N:
        blocks.append(np.eye(N - total, dtype=complex))
    return _bdiag(*blocks).astype(complex)


def _shuffle_map(wire_map, a_bits, b_bits):
    a, b = a_bits, b_bits
    return wire_map[a : a + b] + wire_map[:a] + wire_map[a + b :]


@lru_cache(maxsize=256)
def W_haar_1d(k):
    if k <= 0:
        return np.array([[1]], dtype=complex)
    return _P(2 ** (k - 1), 2) @ np.kron(_I(k - 1), _H)


def haar_1d(k):
    return W_haar_1d(k)


def haar_1d_inv(k):
    return W_haar_1d(k).conj().T


def _T_core_haar(j, n, m):
    qubits = n + m - 2 * j + 4
    N_T = 2**qubits
    wn, wm = n - j + 1, m - j + 1
    if wn < 1 or wm < 1:
        return np.eye(N_T, dtype=complex)
    WW = np.kron(W_haar_1d(wn), W_haar_1d(wm))
    sz_r2 = 2 ** (n + m - 2 * j + 2)
    sz_r3 = 2 ** (n + m - 2 * j + 3)
    diag = _bdiag(WW, np.eye(sz_r2), np.eye(sz_r3)).astype(complex)
    sz_Pa = max(1, 2 ** (n - j + 1)) * max(1, 2 ** (m - j))
    step1 = (
        np.kron(_I(1), _P(max(1, 2 ** (n - j + 1)), max(1, 2 ** (m - j))))
        if sz_Pa * 2 == N_T
        else np.eye(N_T, dtype=complex)
    )
    sz_Pb = max(1, 2 ** (n - j)) * max(1, 2 ** (m - j + 1))
    step2 = (
        np.kron(_I(2), _P(max(1, 2 ** (n - j)), max(1, 2 ** (m - j + 1))))
        if sz_Pb * 4 == N_T
        else np.eye(N_T, dtype=complex)
    )
    return diag @ step2 @ step1


def _R_core(j, n, m):
    P1 = _P(2 ** (n - j + 2), 2 ** (m - j + 1))
    P2 = _P(2 ** (n - j + 1), 2 ** (m - j + 2))
    return np.kron(_I(1), P1) @ np.kron(_I(1), P2)


def _D_multilevel_haar(j, n, m):
    if j == 1:
        return np.kron(W_haar_1d(n), W_haar_1d(m))
    return _embed(_T_core_haar(j, n, m), n, m)


def _L_multilevel(j, n, m):
    N = 2 ** (n + m)
    if j == 1:
        return np.eye(N, dtype=complex)
    return _embed(_R_core(j, n, m), n, m)


def haar_2d(i, n, m):
    N = 2 ** (n + m)
    Q = np.eye(N, dtype=complex)
    for j in range(1, i + 1):
        Q = _D_multilevel_haar(j, n, m) @ Q
    Qp = np.eye(N, dtype=complex)
    for j in range(1, i + 1):
        Qp = _L_multilevel(j, n, m) @ Qp
    return Qp @ Q


def _haar_circuit(k, wire_map, inverse):
    if k <= 0:
        return wire_map
    if k == 1:
        qml.Hadamard(wires=wire_map[0])
        return wire_map
    if not inverse:
        qml.Hadamard(wires=wire_map[k - 1])
        wire_map[:] = wire_map[1:] + [wire_map[0]]
    else:
        wire_map[:] = [wire_map[-1]] + wire_map[:-1]
        qml.Hadamard(wires=wire_map[k - 1])
    return wire_map


def _D_gate_haar(j, n, m, wire_map, inverse):
    if not inverse:
        if j == 1:
            row_map = wire_map[:n]
            col_map = wire_map[n:]
            _haar_circuit(n, row_map, False)
            _haar_circuit(m, col_map, False)
            wire_map[:n] = row_map
            wire_map[n:] = col_map
        else:
            wn, wm = n - j + 1, m - j + 1
            if wn < 1 or wm < 1:
                return wire_map
            q = n + m - 2 * j + 4
            sub = wire_map[:q]
            if m - j >= 1:
                sub[1:] = _shuffle_map(sub[1:], n - j + 1, m - j)
            if n - j >= 1:
                sub[2:] = _shuffle_map(sub[2:], n - j, m - j + 1)
            sub_row = sub[:wn]
            sub_col = sub[wn : wn + wm]
            _haar_circuit(wn, sub_row, False)
            _haar_circuit(wm, sub_col, False)
            sub[:wn] = sub_row
            sub[wn : wn + wm] = sub_col
            wire_map[:q] = sub
    else:
        if j == 1:
            row_map = wire_map[:n]
            col_map = wire_map[n:]
            _haar_circuit(n, row_map, True)
            _haar_circuit(m, col_map, True)
            wire_map[:n] = row_map
            wire_map[n:] = col_map
        else:
            wn, wm = n - j + 1, m - j + 1
            if wn < 1 or wm < 1:
                return wire_map
            q = n + m - 2 * j + 4
            sub = wire_map[:q]
            sub_row = sub[:wn]
            sub_col = sub[wn : wn + wm]
            _haar_circuit(wn, sub_row, True)
            _haar_circuit(wm, sub_col, True)
            sub[:wn] = sub_row
            sub[wn : wn + wm] = sub_col
            if n - j >= 1:
                sub[2:] = _shuffle_map(sub[2:], m - j + 1, n - j)
            if m - j >= 1:
                sub[1:] = _shuffle_map(sub[1:], m - j, n - j + 1)
            wire_map[:q] = sub
    return wire_map


def _L_gate(j, n, m, wire_map, inverse):
    if j == 1:
        return wire_map
    q = n + m - 2 * j + 4
    sub = wire_map[:q]
    if not inverse:
        sub[1:] = _shuffle_map(sub[1:], n - j + 1, m - j + 2)
        sub[1:] = _shuffle_map(sub[1:], n - j + 2, m - j + 1)
    else:
        sub[1:] = _shuffle_map(sub[1:], m - j + 1, n - j + 2)
        sub[1:] = _shuffle_map(sub[1:], m - j + 2, n - j + 1)
    wire_map[:q] = sub
    return wire_map


def haar_2d_circuit(i, n, m, wires, inverse=False):
    wire_map = list(wires)
    if not inverse:
        for j in range(1, i + 1):
            _D_gate_haar(j, n, m, wire_map, False)
        for j in range(1, i + 1):
            _L_gate(j, n, m, wire_map, False)
    else:
        for j in range(i, 0, -1):
            _L_gate(j, n, m, wire_map, True)
        for j in range(i, 0, -1):
            _D_gate_haar(j, n, m, wire_map, True)


def haar_1d_circuit(k, wires, inverse=False):
    wire_map = list(wires)
    _haar_circuit(k, wire_map, inverse)


def fidelity_bound_haar(i, n, m, p_1q=0.001):
    return (1.0 - p_1q) ** (2 * i)


def cnot_count_haar(i, n, m):
    return 0


def _pennylane_to_cirq_haar(i, n, m, wires):
    nq = n + m
    qubits = cirq.LineQubit.range(nq)
    dev = qml.device("default.qubit", wires=nq)

    @qml.qnode(dev)
    def _circuit():
        haar_2d_circuit(i, n, m, list(range(nq)))
        return qml.state()

    tape = qml.tape.QuantumTape()
    with tape:
        haar_2d_circuit(i, n, m, list(range(nq)))

    cirq_circuit = cirq.Circuit()
    for op in tape.operations:
        name = op.name
        qargs = [qubits[w] for w in op.wires]
        if name == "Hadamard":
            cirq_circuit.append(cirq.H(qargs[0]))
        elif name == "CNOT":
            cirq_circuit.append(cirq.CNOT(qargs[0], qargs[1]))
        elif name == "RZ":
            cirq_circuit.append(cirq.rz(op.data[0])(qargs[0]))
        elif name == "QubitUnitary":
            cirq_circuit.append(
                cirq.MatrixGate(np.array(op.data[0])).on(*qargs)
            )
    return cirq_circuit, qubits


def _tape_to_cirq(tape, nq):
    qubits = cirq.LineQubit.range(nq)
    cirq_circuit = cirq.Circuit()
    for op in tape.operations:
        name = op.name
        qargs = [qubits[w] for w in op.wires]
        if name == "Hadamard":
            cirq_circuit.append(cirq.H(qargs[0]))
        elif name == "CNOT":
            cirq_circuit.append(cirq.CNOT(qargs[0], qargs[1]))
        elif name == "RZ":
            cirq_circuit.append(cirq.rz(op.data[0])(qargs[0]))
        elif name == "QubitUnitary":
            cirq_circuit.append(
                cirq.MatrixGate(np.array(op.data[0])).on(*qargs)
            )
    return cirq_circuit


def _make_executor(nq, noise_level=0.005):
    def executor(circuit):
        noise_model = cirq.ConstantQubitNoiseModel(
            cirq.depolarize(noise_level)
        )
        sim = cirq.DensityMatrixSimulator(noise=noise_model)
        qubits = sorted(circuit.all_qubits())
        result = sim.simulate(circuit)
        dm = result.final_density_matrix
        return dm

    return executor


def haar_2d_zne(
    i,
    n,
    m,
    observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
):
    nq = n + m

    tape = qml.tape.QuantumTape()
    with tape:
        haar_2d_circuit(i, n, m, list(range(nq)))

    cirq_circuit = _tape_to_cirq(tape, nq)
    executor = _make_executor(nq, noise_level)

    if factory is None:
        factory = RichardsonFactory(scale_factors=list(scale_factors))
    if folding_method is None:
        folding_method = fold_global

    def _executor_with_obs(circuit):
        dm = executor(circuit)
        return observable_fn(dm)

    mitigated = zne.execute_with_zne(
        circuit=cirq_circuit,
        executor=_executor_with_obs,
        factory=factory,
        scale_noise=folding_method,
    )
    return mitigated


def haar_1d_zne(
    k,
    observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
):
    nq = k

    tape = qml.tape.QuantumTape()
    with tape:
        haar_1d_circuit(k, list(range(nq)))

    cirq_circuit = _tape_to_cirq(tape, nq)
    executor = _make_executor(nq, noise_level)

    if factory is None:
        factory = RichardsonFactory(scale_factors=list(scale_factors))
    if folding_method is None:
        folding_method = fold_global

    def _executor_with_obs(circuit):
        dm = executor(circuit)
        return observable_fn(dm)

    mitigated = zne.execute_with_zne(
        circuit=cirq_circuit,
        executor=_executor_with_obs,
        factory=factory,
        scale_noise=folding_method,
    )
    return mitigated


def haar_2d_mitigated_density_matrix(
    i,
    n,
    m,
    input_state,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
):
    nq = n + m
    N = 2**nq

    tape = qml.tape.QuantumTape()
    with tape:
        qml.QubitStateVector(input_state, wires=list(range(nq)))
        haar_2d_circuit(i, n, m, list(range(nq)))

    cirq_circuit = _tape_to_cirq(tape, nq)

    results = []
    for sf in scale_factors:
        scaled = fold_global(cirq_circuit, sf)
        noise_model = cirq.ConstantQubitNoiseModel(cirq.depolarize(noise_level))
        sim = cirq.DensityMatrixSimulator(noise=noise_model)
        r = sim.simulate(scaled)
        results.append(r.final_density_matrix)

    if len(scale_factors) == 1:
        return results[0]

    sfs = np.array(list(scale_factors))
    dm_mitigated = np.zeros_like(results[0], dtype=complex)
    if len(scale_factors) == 2:
        s0, s1 = sfs
        c0 = s1 / (s1 - s0)
        c1 = -s0 / (s1 - s0)
        coeffs = [c0, c1]
    elif len(scale_factors) == 3:
        s0, s1, s2 = sfs
        c0 = s1 * s2 / ((s1 - s0) * (s2 - s0))
        c1 = -s0 * s2 / ((s1 - s0) * (s2 - s1))
        c2 = s0 * s1 / ((s2 - s0) * (s2 - s1))
        coeffs = [c0, c1, c2]
    else:
        from numpy.polynomial import polynomial as P_poly
        coeffs = []
        for k_idx, sk in enumerate(sfs):
            num = np.prod([s for s_j, s in enumerate(sfs) if s_j != k_idx])
            den = np.prod([sk - s for s_j, s in enumerate(sfs) if s_j != k_idx])
            coeffs.append(num / den)

    for c, dm in zip(coeffs, results):
        dm_mitigated += c * dm

    return dm_mitigated
