import numpy as np
import pennylane as qml
from scipy.linalg import block_diag as _bdiag
from functools import lru_cache
import warnings
import math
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
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
)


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


@lru_cache(maxsize=256)
def W_haar_1d(k):
    if k <= 0:
        return np.array([[1]], dtype=complex)
    return _P(2 ** (k - 1), 2) @ np.kron(_I(k - 1), _H)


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


def _R2(n, m):
    P1 = _P(2**n, 2 ** (m - 1))
    P2 = _P(2 ** (n - 1), 2**m)
    return _embed(np.kron(_I(1), P1) @ np.kron(_I(1), P2), n, m)


def hf_kernel_1d(i, k, W_fn=None):
    if W_fn is None:
        W_fn = W_haar_1d
    if i <= 0:
        return _I(k)
    if k <= 0:
        return np.array([[1]], dtype=complex)
    if i == 1:
        return W_fn(k)
    prev = hf_kernel_1d(i - 1, k - 1, W_fn)
    embedded = _bdiag(prev, np.eye(2 ** (k - 1), dtype=complex)).astype(complex)
    return embedded @ W_fn(k)


def qwpt_1d(i, k, W_fn=None):
    if W_fn is None:
        W_fn = W_haar_1d
    if i <= 0:
        return _I(k)
    if k <= 0:
        return np.array([[1]], dtype=complex)
    if i == 1:
        return W_fn(k)
    prev = qwpt_1d(i - 1, k - 1, W_fn)
    return _bdiag(prev, prev).astype(complex) @ W_fn(k)


def qwpt_2d_haar(i, n, m):
    return np.kron(qwpt_1d(i, n, W_haar_1d), qwpt_1d(i, m, W_haar_1d))


def qwpt_2d_d4(i, n, m):
    return np.kron(qwpt_1d(i, n, W_d4_1d), qwpt_1d(i, m, W_d4_1d))


def hf_kernel_haar_2d(i, n, m):
    if i == 1:
        return np.kron(W_haar_1d(n), W_haar_1d(m))
    H_prev = hf_kernel_haar_2d(i - 1, n - 1, m - 1)
    perm = np.kron(np.kron(_I(1), _P(2 ** (n - 1), 2)), _I(m - 1))
    WW = np.kron(W_haar_1d(n), W_haar_1d(m))
    return _R2(n, m) @ _embed(H_prev, n, m) @ perm @ WW


def hf_kernel_d4_2d(i, n, m):
    if i == 1:
        return np.kron(W_d4_1d(n), W_d4_1d(m))
    F_prev = hf_kernel_d4_2d(i - 1, n - 1, m - 1)
    perm = np.kron(np.kron(_I(1), _P(2 ** (n - 1), 2)), _I(m - 1))
    WW = np.kron(W_d4_1d(n), W_d4_1d(m))
    return _R2(n, m) @ _embed(F_prev, n, m) @ perm @ WW


def V_matrix(U, k_parity, n_total):
    sz_U = U.shape[0]
    m = int(round(np.log2(sz_U)))
    n_ctrl = int(n_total - m)
    N = 2**n_total
    mat = np.zeros((N, N), dtype=complex)
    for ctrl in range(2**n_ctrl):
        parity = bin(ctrl).count("1") % 2
        blk = U if parity == k_parity else np.eye(sz_U, dtype=complex)
        mat[ctrl * sz_U : (ctrl + 1) * sz_U, ctrl * sz_U : (ctrl + 1) * sz_U] = blk
    return mat


def V_H(n_total=4):
    return V_matrix(np.kron(_H, np.eye(2, dtype=complex)), 0, n_total)


def V_S0(n_total=4):
    return V_matrix(np.kron(_S0, np.eye(2, dtype=complex)), 0, n_total)


def V_S1(n_total=4):
    return V_matrix(np.kron(_S1, np.eye(2, dtype=complex)), 0, n_total)


def V_Swap(n_total=4):
    if n_total < 3:
        raise ValueError(f"V_Swap requires n_total >= 3; got {n_total}")
    return V_matrix(np.kron(_SWAP, np.eye(2, dtype=complex)), 1, n_total)


def V_H_circuit(wires):
    ctrl, tgt = wires[0], wires[1]
    qml.Hadamard(wires=tgt)
    qml.RZ(-np.pi / 2, wires=tgt)
    qml.CNOT(wires=[ctrl, tgt])
    qml.RZ(np.pi / 2, wires=tgt)


def V_S0_circuit(wires):
    ctrl, tgt = wires[0], wires[1]
    qml.RZ(2 * np.pi / 3, wires=tgt)
    qml.CNOT(wires=[ctrl, tgt])
    qml.RZ(-2 * np.pi / 3, wires=tgt)


def V_S1_circuit(wires):
    ctrl, tgt = wires[0], wires[1]
    qml.RZ(5 * np.pi / 12, wires=tgt)
    qml.CNOT(wires=[ctrl, tgt])
    qml.RZ(-5 * np.pi / 12, wires=tgt)


def _nisq_qwpt_1d_fwd(i, wire_map, W_fn_type):
    k = len(wire_map)
    if i <= 0 or k <= 0:
        return wire_map
    if k == 1:
        if W_fn_type == "haar":
            qml.Hadamard(wires=wire_map[0])
        else:
            qml.QubitUnitary(_S1 @ _S0i, wires=[wire_map[0]])
        return wire_map
    if W_fn_type == "haar":
        qml.Hadamard(wires=wire_map[k - 1])
        wire_map[:] = wire_map[1:] + [wire_map[0]]
    else:
        ctrl = wire_map[0]
        targets = wire_map[1:]
        for tgt in reversed(targets):
            qml.CNOT(wires=[ctrl, tgt])
        for tgt in targets:
            qml.QubitUnitary(_S0, wires=[tgt])
        for tgt in targets:
            qml.CNOT(wires=[ctrl, tgt])
        for tgt in targets:
            qml.QubitUnitary(_S1, wires=[tgt])
        wire_map[:] = wire_map[1:] + [wire_map[0]]
    if i == 1:
        return wire_map
    half = k - 1
    lo = wire_map[:half]
    hi = wire_map[half:]
    _nisq_qwpt_1d_fwd(i - 1, lo, W_fn_type)
    _nisq_qwpt_1d_fwd(i - 1, hi, W_fn_type)
    wire_map[:half] = lo
    wire_map[half:] = hi
    return wire_map


def _nisq_qwpt_1d_inv(i, wire_map, W_fn_type):
    k = len(wire_map)
    if i <= 0 or k <= 0:
        return wire_map
    if k == 1:
        if W_fn_type == "haar":
            qml.Hadamard(wires=wire_map[0])
        else:
            qml.QubitUnitary((_S1 @ _S0i).conj().T, wires=[wire_map[0]])
        return wire_map
    if i > 1:
        half = k - 1
        lo = wire_map[:half]
        hi = wire_map[half:]
        _nisq_qwpt_1d_inv(i - 1, lo, W_fn_type)
        _nisq_qwpt_1d_inv(i - 1, hi, W_fn_type)
        wire_map[:half] = lo
        wire_map[half:] = hi
    if W_fn_type == "haar":
        wire_map[:] = [wire_map[-1]] + wire_map[:-1]
        qml.Hadamard(wires=wire_map[k - 1])
    else:
        wire_map[:] = [wire_map[-1]] + wire_map[:-1]
        ctrl = wire_map[0]
        targets = wire_map[1:]
        for tgt in targets:
            qml.QubitUnitary(_S1i, wires=[tgt])
        for tgt in reversed(targets):
            qml.CNOT(wires=[ctrl, tgt])
        for tgt in targets:
            qml.QubitUnitary(_S0i, wires=[tgt])
        for tgt in targets:
            qml.CNOT(wires=[ctrl, tgt])
    return wire_map


def _absorb_R2_fwd(n, m, wire_map):
    sub = wire_map[1:]
    sub = _shuffle_map(sub, n - 1, m)
    sub = _shuffle_map(sub, n, m - 1)
    wire_map[1:] = sub
    return wire_map


def _absorb_R2_inv(n, m, wire_map):
    sub = wire_map[1:]
    sub = _shuffle_map(sub, m - 1, n)
    sub = _shuffle_map(sub, m, n - 1)
    wire_map[1:] = sub
    return wire_map


def _absorb_perm_fwd(n, wire_map):
    sub = wire_map[1:n]
    sub = _shuffle_map(sub, n - 1, 1)
    wire_map[1:n] = sub
    return wire_map


def _absorb_perm_inv(n, wire_map):
    sub = wire_map[1:n]
    sub = _shuffle_map(sub, 1, n - 1)
    wire_map[1:n] = sub
    return wire_map


def _apply_W_fwd(k, wire_map, W_fn_type):
    if k <= 0:
        return wire_map
    sub = wire_map[:k]
    if W_fn_type == "haar":
        if k == 1:
            qml.Hadamard(wires=sub[0])
        else:
            qml.Hadamard(wires=sub[k - 1])
            sub[:] = sub[1:] + [sub[0]]
    else:
        if k == 1:
            qml.QubitUnitary(_S1 @ _S0i, wires=[sub[0]])
        else:
            ctrl = sub[0]
            targets = sub[1:]
            for tgt in reversed(targets):
                qml.CNOT(wires=[ctrl, tgt])
            for tgt in targets:
                qml.QubitUnitary(_S0, wires=[tgt])
            for tgt in targets:
                qml.CNOT(wires=[ctrl, tgt])
            for tgt in targets:
                qml.QubitUnitary(_S1, wires=[tgt])
            sub[:] = sub[1:] + [sub[0]]
    wire_map[:k] = sub
    return wire_map


def _apply_W_inv(k, wire_map, W_fn_type):
    if k <= 0:
        return wire_map
    sub = wire_map[:k]
    if W_fn_type == "haar":
        if k == 1:
            qml.Hadamard(wires=sub[0])
        else:
            sub[:] = [sub[-1]] + sub[:-1]
            qml.Hadamard(wires=sub[k - 1])
    else:
        if k == 1:
            qml.QubitUnitary((_S1 @ _S0i).conj().T, wires=[sub[0]])
        else:
            sub[:] = [sub[-1]] + sub[:-1]
            ctrl = sub[0]
            targets = sub[1:]
            for tgt in targets:
                qml.QubitUnitary(_S1i, wires=[tgt])
            for tgt in reversed(targets):
                qml.CNOT(wires=[ctrl, tgt])
            for tgt in targets:
                qml.QubitUnitary(_S0i, wires=[tgt])
            for tgt in targets:
                qml.CNOT(wires=[ctrl, tgt])
    wire_map[:k] = sub
    return wire_map


def _hf_kernel_fwd(i, n, m, wire_map, W_fn_type):
    if i <= 0 or n <= 0 or m <= 0:
        return wire_map
    row_map = wire_map[:n]
    col_map = wire_map[n : n + m]
    _apply_W_fwd(n, row_map, W_fn_type)
    _apply_W_fwd(m, col_map, W_fn_type)
    wire_map[:n] = row_map
    wire_map[n : n + m] = col_map
    if i == 1:
        return wire_map
    _absorb_perm_fwd(n, wire_map)
    _hf_kernel_fwd(i - 1, n - 1, m - 1, wire_map, W_fn_type)
    _absorb_R2_fwd(n, m, wire_map)
    return wire_map


def _hf_kernel_inv(i, n, m, wire_map, W_fn_type):
    if i <= 0 or n <= 0 or m <= 0:
        return wire_map
    if i > 1:
        _absorb_R2_inv(n, m, wire_map)
        _hf_kernel_inv(i - 1, n - 1, m - 1, wire_map, W_fn_type)
        _absorb_perm_inv(n, wire_map)
    row_map = wire_map[:n]
    col_map = wire_map[n : n + m]
    _apply_W_inv(n, row_map, W_fn_type)
    _apply_W_inv(m, col_map, W_fn_type)
    wire_map[:n] = row_map
    wire_map[n : n + m] = col_map
    return wire_map


def qwpt_haar_2d_circuit(i, n, m, wires, inverse=False):
    row_map = list(wires[:n])
    col_map = list(wires[n:])
    if not inverse:
        _nisq_qwpt_1d_fwd(i, row_map, "haar")
        _nisq_qwpt_1d_fwd(i, col_map, "haar")
    else:
        _nisq_qwpt_1d_inv(i, row_map, "haar")
        _nisq_qwpt_1d_inv(i, col_map, "haar")


def qwpt_d4_2d_circuit(i, n, m, wires, inverse=False, clip=True):
    p_cnot = 0.005
    if clip:
        n_max = int(math.log(0.80) / math.log(1 - p_cnot))
        i_use = i
        while i_use > 1:
            row_c = sum(2 ** (l - 1) * 2 * max(0, n - l) for l in range(1, i_use + 1))
            col_c = sum(2 ** (l - 1) * 2 * max(0, m - l) for l in range(1, i_use + 1))
            if row_c + col_c <= n_max:
                break
            i_use -= 1
        if i_use < i:
            warnings.warn(
                f"qwpt_d4_2d_circuit: clipping {i}→{i_use} levels to keep F≥0.80",
                UserWarning,
                stacklevel=2,
            )
    else:
        i_use = i
    row_map = list(wires[:n])
    col_map = list(wires[n:])
    if not inverse:
        _nisq_qwpt_1d_fwd(i_use, row_map, "d4")
        _nisq_qwpt_1d_fwd(i_use, col_map, "d4")
    else:
        _nisq_qwpt_1d_inv(i_use, row_map, "d4")
        _nisq_qwpt_1d_inv(i_use, col_map, "d4")


def hf_haar_circuit(i, n, m, wires, inverse=False):
    wire_map = list(wires)
    if not inverse:
        _hf_kernel_fwd(i, n, m, wire_map, "haar")
    else:
        _hf_kernel_inv(i, n, m, wire_map, "haar")


def hf_d4_circuit(i, n, m, wires, inverse=False):
    wire_map = list(wires)
    if not inverse:
        _hf_kernel_fwd(i, n, m, wire_map, "d4")
    else:
        _hf_kernel_inv(i, n, m, wire_map, "d4")


def cnot_count_qwpt_haar(i, n, m):
    return 0


def cnot_count_qwpt_d4(i, n, m):
    def n1d(lvl, k):
        return sum(2 ** (l - 1) * 2 * max(0, k - l) for l in range(1, lvl + 1))

    return n1d(i, n) + n1d(i, m)


def cnot_count_hf_haar(i, n, m):
    return 0


def cnot_count_hf_d4(i, n, m):
    return sum(2 * max(0, n - l) + 2 * max(0, m - l) for l in range(1, i + 1))


def fidelity_bound_qwpt_haar(i, n, m, p_1q=0.001):
    return (1.0 - p_1q) ** (2 * i)


def fidelity_bound_qwpt_d4(i, n, m, p_cnot=0.005, p_1q=0.001):
    return (1 - p_cnot) ** cnot_count_qwpt_d4(i, n, m)


def fidelity_bound_hf_d4(i, n, m, p_cnot=0.005, p_1q=0.001):
    return (1 - p_cnot) ** cnot_count_hf_d4(i, n, m)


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


def _zne_run(circuit_fn, nq, observable_fn, noise_level, scale_factors, factory, folding_method):
    tape = qml.tape.QuantumTape()
    with tape:
        circuit_fn()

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


def qwpt_haar_2d_zne(
    i, n, m, observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
):
    nq = n + m
    return _zne_run(
        lambda: qwpt_haar_2d_circuit(i, n, m, list(range(nq))),
        nq, observable_fn, noise_level, scale_factors, factory, folding_method,
    )


def qwpt_d4_2d_zne(
    i, n, m, observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
    clip=True,
):
    nq = n + m
    return _zne_run(
        lambda: qwpt_d4_2d_circuit(i, n, m, list(range(nq)), clip=clip),
        nq, observable_fn, noise_level, scale_factors, factory, folding_method,
    )


def hf_haar_zne(
    i, n, m, observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
):
    nq = n + m
    return _zne_run(
        lambda: hf_haar_circuit(i, n, m, list(range(nq))),
        nq, observable_fn, noise_level, scale_factors, factory, folding_method,
    )


def hf_d4_zne(
    i, n, m, observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
):
    nq = n + m
    return _zne_run(
        lambda: hf_d4_circuit(i, n, m, list(range(nq))),
        nq, observable_fn, noise_level, scale_factors, factory, folding_method,
    )


def qwpt_d4_2d_mitigated_density_matrix(
    i, n, m, input_state,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    clip=True,
):
    nq = n + m

    tape = qml.tape.QuantumTape()
    with tape:
        qml.QubitStateVector(input_state, wires=list(range(nq)))
        qwpt_d4_2d_circuit(i, n, m, list(range(nq)), clip=clip)

    cirq_circuit = _tape_to_cirq(tape, nq)
    sfs = list(scale_factors)
    noise_model = cirq.ConstantQubitNoiseModel(cirq.depolarize(noise_level))
    sim = cirq.DensityMatrixSimulator(noise=noise_model)

    results = []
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
        den = np.prod([sk - s for j, s in enumerate(sfs_arr) if j != k_idx])
        coeffs.append(num / den)

    for c, dm in zip(coeffs, results):
        dm_mitigated += c * dm

    return dm_mitigated


def V_H_zne(wires, observable_fn, noise_level=0.005, scale_factors=(1.0, 2.0, 3.0)):
    nq = max(wires) + 1
    return _zne_run(
        lambda: V_H_circuit(wires),
        nq, observable_fn, noise_level, scale_factors, None, None,
    )


def V_S0_zne(wires, observable_fn, noise_level=0.005, scale_factors=(1.0, 2.0, 3.0)):
    nq = max(wires) + 1
    return _zne_run(
        lambda: V_S0_circuit(wires),
        nq, observable_fn, noise_level, scale_factors, None, None,
    )


def V_S1_zne(wires, observable_fn, noise_level=0.005, scale_factors=(1.0, 2.0, 3.0)):
    nq = max(wires) + 1
    return _zne_run(
        lambda: V_S1_circuit(wires),
        nq, observable_fn, noise_level, scale_factors, None, None,
    )
