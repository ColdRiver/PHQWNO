import numpy as np
import pennylane as qml
from scipy.linalg import block_diag as _bdiag
from functools import lru_cache
import cirq
from mitiq import zne
from mitiq.zne.scaling import fold_global
from mitiq.zne.inference import RichardsonFactory

_a1 = 2 * np.pi / 12
_a2 = 5 * np.pi / 12
_S0 = np.array(
    [[np.cos(_a1), -np.sin(_a1)], [np.sin(_a1), np.cos(_a1)]], dtype=complex
)
_S1 = np.array(
    [[np.cos(_a2), -np.sin(_a2)], [np.sin(_a2), np.cos(_a2)]], dtype=complex
)
_S0i = _S0.conj().T
_S1i = _S1.conj().T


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


def _Q1d(k):
    N = 2**k
    Q = np.zeros((N, N), dtype=complex)
    for s in range(N):
        ctrl = s & 1
        ns = s
        for i in range(1, k):
            b = (s >> i) & 1
            ns = (ns & ~(1 << i)) | ((b ^ ctrl) << i)
        Q[ns, s] = 1.0
    return Q


def _shuffle_map(wire_map, a_bits, b_bits):
    a, b = a_bits, b_bits
    return wire_map[a : a + b] + wire_map[:a] + wire_map[a + b :]


@lru_cache(maxsize=256)
def W_d4_1d(k):
    if k <= 0:
        return np.array([[1]], dtype=complex)
    N = 2**k
    Ih = _I(k - 1)
    Q = _Q1d(k)
    Qi = Q.conj().T
    Dp = np.kron(Ih, _S1) @ Q @ np.kron(Ih, _S0) @ Qi
    return _P(N // 2, 2) @ Dp


def d4_1d(k):
    return W_d4_1d(k)


def d4_1d_inv(k):
    return W_d4_1d(k).conj().T


def _T_core_d4(j, n, m):
    qubits = n + m - 2 * j + 4
    N_T = 2**qubits
    wn, wm = n - j + 1, m - j + 1
    if wn < 1 or wm < 1:
        return np.eye(N_T, dtype=complex)
    WW = np.kron(W_d4_1d(wn), W_d4_1d(wm))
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


def _D_multilevel_d4(j, n, m):
    if j == 1:
        return np.kron(W_d4_1d(n), W_d4_1d(m))
    return _embed(_T_core_d4(j, n, m), n, m)


def _L_multilevel(j, n, m):
    N = 2 ** (n + m)
    if j == 1:
        return np.eye(N, dtype=complex)
    return _embed(_R_core(j, n, m), n, m)


def d4_2d(i, n, m):
    N = 2 ** (n + m)
    Q = np.eye(N, dtype=complex)
    for j in range(1, i + 1):
        Q = _D_multilevel_d4(j, n, m) @ Q
    Qp = np.eye(N, dtype=complex)
    for j in range(1, i + 1):
        Qp = _L_multilevel(j, n, m) @ Qp
    return Qp @ Q


def _W_d4_fwd(k, wire_map):
    if k <= 0:
        return wire_map
    if k == 1:
        qml.QubitUnitary(_S1 @ _S0i, wires=[wire_map[0]])
        return wire_map
    ctrl = wire_map[0]
    targets = wire_map[1:k]
    for tgt in reversed(targets):
        qml.CNOT(wires=[ctrl, tgt])
    for tgt in targets:
        qml.QubitUnitary(_S0, wires=[tgt])
    for tgt in targets:
        qml.CNOT(wires=[ctrl, tgt])
    for tgt in targets:
        qml.QubitUnitary(_S1, wires=[tgt])
    wire_map[:] = wire_map[1:] + [wire_map[0]]
    return wire_map


def _W_d4_inv(k, wire_map):
    if k <= 0:
        return wire_map
    if k == 1:
        qml.QubitUnitary((_S1 @ _S0i).conj().T, wires=[wire_map[0]])
        return wire_map
    wire_map[:] = [wire_map[-1]] + wire_map[:-1]
    ctrl = wire_map[0]
    targets = wire_map[1:k]
    for tgt in targets:
        qml.QubitUnitary(_S1i, wires=[tgt])
    for tgt in reversed(targets):
        qml.CNOT(wires=[ctrl, tgt])
    for tgt in targets:
        qml.QubitUnitary(_S0i, wires=[tgt])
    for tgt in targets:
        qml.CNOT(wires=[ctrl, tgt])
    return wire_map


def _D_gate_d4(j, n, m, wire_map, inverse):
    if not inverse:
        if j == 1:
            row_map = wire_map[:n]
            col_map = wire_map[n:]
            _W_d4_fwd(n, row_map)
            _W_d4_fwd(m, col_map)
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
            _W_d4_fwd(wn, sub_row)
            _W_d4_fwd(wm, sub_col)
            sub[:wn] = sub_row
            sub[wn : wn + wm] = sub_col
            wire_map[:q] = sub
    else:
        if j == 1:
            row_map = wire_map[:n]
            col_map = wire_map[n:]
            _W_d4_inv(n, row_map)
            _W_d4_inv(m, col_map)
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
            _W_d4_inv(wn, sub_row)
            _W_d4_inv(wm, sub_col)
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


def d4_2d_circuit(i, n, m, wires, inverse=False):
    wire_map = list(wires)
    if not inverse:
        for j in range(1, i + 1):
            _D_gate_d4(j, n, m, wire_map, False)
        for j in range(1, i + 1):
            _L_gate(j, n, m, wire_map, False)
    else:
        for j in range(i, 0, -1):
            _L_gate(j, n, m, wire_map, True)
        for j in range(i, 0, -1):
            _D_gate_d4(j, n, m, wire_map, True)


def d4_1d_circuit(k, wires, inverse=False):
    wire_map = list(wires)
    if not inverse:
        _W_d4_fwd(k, wire_map)
    else:
        _W_d4_inv(k, wire_map)


def cnot_count_d4_2d(i, n, m):
    return sum(
        2 * max(0, n - j) + 2 * max(0, m - j) for j in range(1, i + 1)
    )


def cnot_count_d4_1d(k):
    return 2 * max(0, k - 1)


def fidelity_bound_d4_2d(i, n, m, p_cnot=0.005, p_1q=0.001):
    n_cnot = cnot_count_d4_2d(i, n, m)
    n_1q = sum(
        2 * max(0, n - j - 1) * 2 + 2 * max(0, m - j - 1) * 2
        for j in range(1, i + 1)
    )
    return (1 - p_cnot) ** n_cnot * (1 - p_1q) ** n_1q


def _tape_to_cirq(tape, nq):
    qubits = cirq.LineQubit.range(nq)
    circuit = cirq.Circuit()
    for op in tape.operations:
        name = op.name
        qargs = [qubits[w] for w in op.wires]
        if name == "Hadamard":
            circuit.append(cirq.H(qargs[0]))
        elif name == "CNOT":
            circuit.append(cirq.CNOT(qargs[0], qargs[1]))
        elif name == "RZ":
            circuit.append(cirq.rz(op.data[0])(qargs[0]))
        elif name == "QubitUnitary":
            circuit.append(cirq.MatrixGate(np.array(op.data[0])).on(*qargs))
    return circuit


def _make_executor(noise_level=0.005):
    def executor(circuit):
        noise_model = cirq.ConstantQubitNoiseModel(
            cirq.depolarize(noise_level)
        )
        sim = cirq.DensityMatrixSimulator(noise=noise_model)
        result = sim.simulate(circuit)
        return result.final_density_matrix

    return executor


def d4_2d_zne(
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
        d4_2d_circuit(i, n, m, list(range(nq)))

    cirq_circuit = _tape_to_cirq(tape, nq)
    executor = _make_executor(noise_level)

    if factory is None:
        factory = RichardsonFactory(scale_factors=list(scale_factors))
    if folding_method is None:
        folding_method = fold_global

    def _exec_obs(circuit):
        return observable_fn(executor(circuit))

    return zne.execute_with_zne(
        circuit=cirq_circuit,
        executor=_exec_obs,
        factory=factory,
        scale_noise=folding_method,
    )


def d4_1d_zne(
    k,
    observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
):
    tape = qml.tape.QuantumTape()
    with tape:
        d4_1d_circuit(k, list(range(k)))

    cirq_circuit = _tape_to_cirq(tape, k)
    executor = _make_executor(noise_level)

    if factory is None:
        factory = RichardsonFactory(scale_factors=list(scale_factors))
    if folding_method is None:
        folding_method = fold_global

    def _exec_obs(circuit):
        return observable_fn(executor(circuit))

    return zne.execute_with_zne(
        circuit=cirq_circuit,
        executor=_exec_obs,
        factory=factory,
        scale_noise=folding_method,
    )


def d4_2d_mitigated_density_matrix(
    i,
    n,
    m,
    input_state,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
):
    nq = n + m

    tape = qml.tape.QuantumTape()
    with tape:
        qml.QubitStateVector(input_state, wires=list(range(nq)))
        d4_2d_circuit(i, n, m, list(range(nq)))

    cirq_circuit = _tape_to_cirq(tape, nq)
    sfs = list(scale_factors)
    results = []
    noise_model = cirq.ConstantQubitNoiseModel(cirq.depolarize(noise_level))
    sim = cirq.DensityMatrixSimulator(noise=noise_model)

    for sf in sfs:
        scaled = fold_global(cirq_circuit, sf)
        r = sim.simulate(scaled)
        results.append(r.final_density_matrix)

    if len(sfs) == 1:
        return results[0]

    sfs_arr = np.array(sfs)
    dm_mitigated = np.zeros_like(results[0], dtype=complex)
    coeffs = []
    for k_idx, sk in enumerate(sfs_arr):
        num = np.prod([s for j, s in enumerate(sfs_arr) if j != k_idx])
        den = np.prod(
            [sk - s for j, s in enumerate(sfs_arr) if j != k_idx]
        )
        coeffs.append(num / den)

    for c, dm in zip(coeffs, results):
        dm_mitigated += c * dm

    return dm_mitigated


def d4_2d_pec_estimate(
    i,
    n,
    m,
    observable_fn,
    noise_level=0.005,
    num_samples=100,
):
    from mitiq import pec
    from mitiq.pec.representations import represent_operations_in_circuit_with_local_depolarizing_noise

    nq = n + m

    tape = qml.tape.QuantumTape()
    with tape:
        d4_2d_circuit(i, n, m, list(range(nq)))

    cirq_circuit = _tape_to_cirq(tape, nq)
    executor = _make_executor(noise_level)

    representations = (
        represent_operations_in_circuit_with_local_depolarizing_noise(
            cirq_circuit, noise_level
        )
    )

    def _exec_obs(circuit):
        return observable_fn(executor(circuit))

    result = pec.execute_with_pec(
        circuit=cirq_circuit,
        executor=_exec_obs,
        representations=representations,
        num_samples=num_samples,
    )
    return result
