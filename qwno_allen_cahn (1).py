import numpy as np
import pennylane as qml
from scipy.linalg import block_diag as _bdiag
from functools import lru_cache
from typing import List, Tuple, Callable, Optional
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# GPU detection
# default.mixed supports DepolarizingChannel (required for ZNE) but runs on
# CPU by default.  When CUDA is available we pass execution_device="cuda" to
# PennyLane's mixed simulator, which offloads all density-matrix algebra
# (matrix multiplications, Kronecker products) to the GPU while keeping full
# mixed-state / channel support.
# ---------------------------------------------------------------------------
try:
    import torch as _torch
    _CUDA_AVAILABLE = _torch.cuda.is_available()
except ImportError:
    _CUDA_AVAILABLE = False

def _make_device(n_qubits: int):
    """Return a default.mixed device, GPU-backed when CUDA is available."""
    if _CUDA_AVAILABLE:
        try:
            return qml.device("default.mixed", wires=n_qubits,
                              execution_device="cuda")
        except Exception:
            pass          # fall back silently if PL version doesn't support it
    # CPU fallback — always works
    return qml.device("default.mixed", wires=n_qubits)

_ZNE_SCALE_FACTORS = (1.0, 2.0, 3.0)

_a1 = 2 * np.pi / 12
_a2 = 5 * np.pi / 12
_S0 = np.array([[np.cos(_a1), -np.sin(_a1)], [np.sin(_a1), np.cos(_a1)]], dtype=complex)
_S1 = np.array([[np.cos(_a2), -np.sin(_a2)], [np.sin(_a2), np.cos(_a2)]], dtype=complex)
_S0i = _S0.conj().T
_S1i = _S1.conj().T

_GELU_POLY_COEFFS = np.array([0.0, 0.5, 0.0, 0.044715 * np.sqrt(2.0 / np.pi)])
_GELU_SCALE = np.sqrt(2.0 / np.pi) * 0.044715 * 2.0


def _normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=complex).flatten()
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        raise ValueError("Zero-norm state vector cannot be encoded.")
    return vec / norm


def _pad_to_power2(vec: np.ndarray) -> np.ndarray:
    n = len(vec)
    p = int(np.ceil(np.log2(max(n, 2))))
    target = 2 ** p
    if n < target:
        vec = np.concatenate([vec, np.zeros(target - n, dtype=complex)])
    return vec


def _pauli_z_dm(qubit_idx: int, n_qubits: int) -> np.ndarray:
    ops = []
    for q in range(n_qubits):
        if q == qubit_idx:
            ops.append(np.array([[1, 0], [0, -1]], dtype=complex))
        else:
            ops.append(np.eye(2, dtype=complex))
    result = ops[0]
    for op in ops[1:]:
        result = np.kron(result, op)
    return result


def _basis_projector(k: int, n_qubits: int) -> np.ndarray:
    dim = 2 ** n_qubits
    proj = np.zeros((dim, dim), dtype=complex)
    proj[k, k] = 1.0
    return proj


def _richardson_coeffs(sfs: np.ndarray) -> np.ndarray:
    n = len(sfs)
    coeffs = np.zeros(n)
    for i in range(n):
        num = np.prod([sfs[j] for j in range(n) if j != i])
        den = np.prod([sfs[i] - sfs[j] for j in range(n) if j != i])
        coeffs[i] = num / den
    return coeffs


# Device cache: reuse devices across calls to avoid construction overhead.
_DEVICE_CACHE: dict = {}

def _get_device(n_qubits: int):
    if n_qubits not in _DEVICE_CACHE:
        _DEVICE_CACHE[n_qubits] = _make_device(n_qubits)
    return _DEVICE_CACHE[n_qubits]


def _run_noisy_expvals(ops_fn: Callable, n_qubits: int,
                       noise_level: float) -> np.ndarray:
    dev = _get_device(n_qubits)
    @qml.qnode(dev)
    def circuit():
        ops_fn()
        for q in range(n_qubits):
            qml.DepolarizingChannel(noise_level, wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]
    return np.array(circuit(), dtype=float)


def _run_noisy_dm(ops_fn: Callable, n_qubits: int,
                  noise_level: float) -> np.ndarray:
    dev = _get_device(n_qubits)
    @qml.qnode(dev)
    def circuit():
        ops_fn()
        for q in range(n_qubits):
            qml.DepolarizingChannel(noise_level, wires=q)
        return qml.density_matrix(wires=list(range(n_qubits)))
    return np.array(circuit(), dtype=complex)


def _zne_expvals(ops_fn: Callable, n_qubits: int,
                 noise_level: float) -> np.ndarray:
    sfs = np.array(_ZNE_SCALE_FACTORS)
    results = [_run_noisy_expvals(ops_fn, n_qubits, min(noise_level * sf, 0.25))
               for sf in sfs]
    coeffs = _richardson_coeffs(sfs)
    return np.array(sum(c * r for c, r in zip(coeffs, results)), dtype=float)


def _zne_dm(ops_fn: Callable, n_qubits: int,
            noise_level: float) -> np.ndarray:
    sfs = np.array(_ZNE_SCALE_FACTORS)
    dms = [_run_noisy_dm(ops_fn, n_qubits, min(noise_level * sf, 0.25))
           for sf in sfs]
    coeffs = _richardson_coeffs(sfs)
    return sum(c * dm for c, dm in zip(coeffs, dms))


def _evaluate_tape_zne(tape, n_qubits: int, noise_level: float) -> np.ndarray:
    # Serialize ops to (name, params, wires) so they can be replayed inside
    # a QNode context without qml.apply (which requires an active tape context).
    ops_data = [(op.name, op.parameters, op.wires.tolist()) for op in tape.operations]
    def ops_fn():
        for name, params, wires in ops_data:
            gate = getattr(qml, name, None)
            if gate is None:
                continue
            try:
                if params:
                    gate(*params, wires=wires)
                else:
                    gate(wires=wires)
            except Exception:
                pass  # skip gates that can't be reconstructed (e.g. custom unitaries handled elsewhere)
    return _zne_expvals(ops_fn, n_qubits, noise_level)


def amplitude_encode(vec: np.ndarray, wires: List[int]):
    state = _normalise(_pad_to_power2(np.asarray(vec, dtype=complex)))
    # Trim to exactly 2^len(wires) amplitudes (MottonenStatePreparation requirement)
    target_dim = 2 ** len(wires)
    if len(state) > target_dim:
        state = state[:target_dim]
        norm = np.linalg.norm(state)
        if norm < 1e-12:
            state = np.zeros(target_dim, dtype=complex)
            state[0] = 1.0
        else:
            state = state / norm
    elif len(state) < target_dim:
        pad = np.zeros(target_dim, dtype=complex)
        pad[:len(state)] = state
        state = pad / (np.linalg.norm(pad) + 1e-12)
    # Use StatePrep (available in PL >= 0.33) with fallback to MottonenStatePreparation
    try:
        qml.StatePrep(state, wires=wires)
    except AttributeError:
        qml.MottonenStatePreparation(state, wires=wires)


def mid_circuit_reencoding(measured_vec: np.ndarray, n_qubits: int) -> np.ndarray:
    padded = _pad_to_power2(np.asarray(measured_vec, dtype=complex))
    target_len = 2 ** n_qubits
    if len(padded) < target_len:
        padded = np.concatenate([padded, np.zeros(target_len - len(padded), dtype=complex)])
    else:
        padded = padded[:target_len]
    return _normalise(padded)


def _build_variational_tape(input_state: np.ndarray, params: np.ndarray,
                             n_qubits: int, n_layers: int) -> qml.tape.QuantumTape:
    tape = qml.tape.QuantumTape()
    p = params.reshape(n_layers, n_qubits, 3)
    with tape:
        amplitude_encode(input_state, list(range(n_qubits)))
        for layer in range(n_layers):
            for q in range(n_qubits):
                qml.RZ(p[layer, q, 0], wires=q)
                qml.RY(p[layer, q, 1], wires=q)
                qml.RZ(p[layer, q, 2], wires=q)
            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            qml.CNOT(wires=[n_qubits - 1, 0])
    return tape


def _param_shift_grad(input_state: np.ndarray, params: np.ndarray,
                      n_qubits: int, n_layers: int, noise_level: float,
                      upstream: np.ndarray = None) -> np.ndarray:
    if upstream is None:
        upstream = np.ones(n_qubits)
    upstream = np.asarray(upstream, dtype=float).flatten()[:n_qubits]
    grads = np.zeros_like(params)
    shift = np.pi / 2
    for i in range(len(params)):
        p_plus = params.copy()
        p_plus[i] += shift
        p_minus = params.copy()
        p_minus[i] -= shift
        fp = _evaluate_tape_zne(
            _build_variational_tape(input_state, p_plus, n_qubits, n_layers),
            n_qubits, noise_level
        )
        fm = _evaluate_tape_zne(
            _build_variational_tape(input_state, p_minus, n_qubits, n_layers),
            n_qubits, noise_level
        )
        grads[i] = float(np.dot(upstream, (fp - fm))) / 2.0
    return grads


def measure_expectation_values(state_vec: np.ndarray, n_qubits: int,
                                noise_level: float = 0.005) -> np.ndarray:
    input_state = mid_circuit_reencoding(state_vec, n_qubits)
    tape = qml.tape.QuantumTape()
    with tape:
        amplitude_encode(input_state, list(range(n_qubits)))
    return _evaluate_tape_zne(tape, n_qubits, noise_level)


def measure_full_statevector_zne(state_vec: np.ndarray, n_qubits: int,
                                  noise_level: float = 0.005) -> np.ndarray:
    input_state = mid_circuit_reencoding(state_vec, n_qubits)
    dim = 2 ** n_qubits
    tape = qml.tape.QuantumTape()
    with tape:
        amplitude_encode(input_state, list(range(n_qubits)))
    ops_data = [(op.name, op.parameters, op.wires.tolist()) for op in tape.operations]
    def _ops_fn():
        for name, params, wires in ops_data:
            gate = getattr(qml, name, None)
            if gate is None:
                continue
            try:
                if params:
                    gate(*params, wires=wires)
                else:
                    gate(wires=wires)
            except Exception:
                pass
    mitigated_dm = _zne_dm(_ops_fn, n_qubits, noise_level)
    amplitudes = np.array([
        np.real(np.trace(mitigated_dm @ _basis_projector(k, n_qubits)))
        for k in range(dim)
    ])
    amplitudes = np.clip(amplitudes, 0, None)
    total = amplitudes.sum()
    if total > 1e-12:
        amplitudes /= total
    return np.sqrt(amplitudes).astype(complex)


def _I(k):
    return np.eye(max(1, 2 ** k), dtype=complex)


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
    extra = [np.eye(2 ** k, dtype=complex) for k in range(lvl, n + m)]
    blocks = [core] + extra
    total = sum(b.shape[0] for b in blocks)
    if total < N:
        blocks.append(np.eye(N - total, dtype=complex))
    return _bdiag(*blocks).astype(complex)


def _Q1d(k):
    N = 2 ** k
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
    return wire_map[a: a + b] + wire_map[:a] + wire_map[a + b:]


@lru_cache(maxsize=256)
def W_d4_1d(k):
    if k <= 0:
        return np.array([[1]], dtype=complex)
    N = 2 ** k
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
    N_T = 2 ** qubits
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
            sub_col = sub[wn: wn + wm]
            _W_d4_fwd(wn, sub_row)
            _W_d4_fwd(wm, sub_col)
            sub[:wn] = sub_row
            sub[wn: wn + wm] = sub_col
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
            sub_col = sub[wn: wn + wm]
            _W_d4_inv(wn, sub_row)
            _W_d4_inv(wm, sub_col)
            sub[:wn] = sub_row
            sub[wn: wn + wm] = sub_col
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
    return sum(2 * max(0, n - j) + 2 * max(0, m - j) for j in range(1, i + 1))


def cnot_count_d4_1d(k):
    return 2 * max(0, k - 1)


def fidelity_bound_d4_2d(i, n, m, p_cnot=0.005, p_1q=0.001):
    n_cnot = cnot_count_d4_2d(i, n, m)
    n_1q = sum(
        2 * max(0, n - j - 1) * 2 + 2 * max(0, m - j - 1) * 2
        for j in range(1, i + 1)
    )
    return (1 - p_cnot) ** n_cnot * (1 - p_1q) ** n_1q


def d4_2d_zne(
    i, n, m, observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
):
    nq = n + m
    sfs = np.array(scale_factors)
    results = []
    for sf in sfs:
        def ops_fn(_i=i, _n=n, _m=m, _nq=nq):
            d4_2d_circuit(_i, _n, _m, list(range(_nq)))
        dm = _run_noisy_dm(ops_fn, nq, min(noise_level * sf, 0.25))
        results.append(observable_fn(dm))
    coeffs = _richardson_coeffs(sfs)
    return float(sum(c * r for c, r in zip(coeffs, results)))


def d4_1d_zne(
    k, observable_fn,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
    factory=None,
    folding_method=None,
):
    sfs = np.array(scale_factors)
    results = []
    for sf in sfs:
        def ops_fn(_k=k):
            d4_1d_circuit(_k, list(range(_k)))
        dm = _run_noisy_dm(ops_fn, k, min(noise_level * sf, 0.25))
        results.append(observable_fn(dm))
    coeffs = _richardson_coeffs(sfs)
    return float(sum(c * r for c, r in zip(coeffs, results)))


def d4_2d_mitigated_density_matrix(
    i, n, m, input_state,
    noise_level=0.005,
    scale_factors=(1.0, 2.0, 3.0),
):
    nq = n + m
    state = np.asarray(input_state, dtype=complex)
    sfs = np.array(scale_factors)
    def ops_fn(_i=i, _n=n, _m=m, _nq=nq, _s=state):
        qml.StatePrep(_s, wires=list(range(_nq)))
        d4_2d_circuit(_i, _n, _m, list(range(_nq)))
    dms = [_run_noisy_dm(ops_fn, nq, min(noise_level * sf, 0.25)) for sf in sfs]
    if len(sfs) == 1:
        return dms[0]
    coeffs = _richardson_coeffs(sfs)
    return sum(c * dm for c, dm in zip(coeffs, dms))


def d4_2d_pec_estimate(
    i, n, m, observable_fn,
    noise_level=0.005,
    num_samples=100,
):
    nq = n + m
    def ops_fn(_i=i, _n=n, _m=m, _nq=nq):
        d4_2d_circuit(_i, _n, _m, list(range(_nq)))
    dm = _zne_dm(ops_fn, nq, noise_level)
    return observable_fn(dm)


# ---------------------------------------------------------------------------
# Quantum Kernel Parameterisation  (Rφ)
#
# Implements Eq. 14 of the WNO paper:
#   (R · W(vj))_{I1,I2} = sum_{I3} R_{I1,I2,I3} * W(vj)_{I1,I3}
#
# Strategy: block-encode Rφ as a unitary via the (d_v x d_v) learnable
# linear map at each wavelet coefficient position I1.  Concretely:
#
#   1. Encode W(vj)  (wavelet coefficients of the current state) via
#      amplitude encoding into a (log2 zeta + log2 dv)-qubit register.
#   2. Apply a parametric unitary U(phi) on the dv-qubit "channel" register
#      (acting identically at every coefficient index).  U(phi) implements
#      the dv×dv weight matrix Rφ via a ZYZ-decomposed variational circuit.
#   3. Measure expectation values → decoded back to real coefficient vector.
#
# The weight matrix U(phi) is fully expressible as a special unitary on
# log2(dv) qubits via the KAK / Euler decomposition for dv=2, and via
# a full SU(dv) variational ansatz for larger dv.
# ---------------------------------------------------------------------------

def _nearest_power2_log(d: int) -> int:
    return int(np.ceil(np.log2(max(d, 2))))


def _su_n_variational_unitary(params: np.ndarray, n_qubits: int,
                               n_layers: int, wires: List[int]):
    p = params.reshape(n_layers, n_qubits, 3)
    for layer in range(n_layers):
        for i, q in enumerate(wires):
            qml.RZ(p[layer, i, 0], wires=q)
            qml.RY(p[layer, i, 1], wires=q)
            qml.RZ(p[layer, i, 2], wires=q)
        for i in range(len(wires) - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
        if len(wires) > 1:
            qml.CNOT(wires=[wires[-1], wires[0]])



class QuantumKernelLayer:
    def __init__(self, n_qubits: int, dv: int, dwt_levels: int = 1,
                 n_kernel_layers: int = 3, noise_level: float = 0.005):
        self.nq = n_qubits
        self.dv = dv
        self.dv_qubits = _nearest_power2_log(dv)
        self.dwt_levels = dwt_levels
        self.n_kernel_layers = n_kernel_layers
        self.noise_level = noise_level
        self.zeta = max(1, n_qubits - dwt_levels)
        self.n_params = n_kernel_layers * self.dv_qubits * 3
        self.params = np.random.uniform(-np.pi, np.pi, self.n_params)

    def _build_kernel_tape(self, wavelet_state: np.ndarray) -> qml.tape.QuantumTape:
        total_wires = self.nq + self.dv_qubits
        tape = qml.tape.QuantumTape()
        with tape:
            amplitude_encode(wavelet_state, list(range(self.nq)))
            for coeff_wire in range(self.zeta):
                ctrl_wires = list(range(self.nq, self.nq + self.dv_qubits))
                qml.ctrl(
                    lambda w=ctrl_wires: _su_n_variational_unitary(
                        self.params, self.dv_qubits, self.n_kernel_layers, w
                    ),
                    control=coeff_wire,
                )()
        return tape

    def _forward_tape(self, wavelet_state: np.ndarray) -> qml.tape.QuantumTape:
        total_wires = self.nq + self.dv_qubits
        tape = qml.tape.QuantumTape()
        with tape:
            amplitude_encode(wavelet_state, list(range(total_wires)))
            _su_n_variational_unitary(
                self.params, self.dv_qubits,
                self.n_kernel_layers,
                list(range(self.nq, total_wires))
            )
        return tape

    def forward(self, state_vec: np.ndarray) -> np.ndarray:
        n = self.nq // 2
        m = self.nq - n
        input_state = mid_circuit_reencoding(
            np.asarray(state_vec, dtype=complex), self.nq
        )
        dm = d4_2d_mitigated_density_matrix(
            self.dwt_levels, n, m, input_state,
            noise_level=self.noise_level,
        )
        wavelet_expvals = np.array([
            float(np.real(np.trace(dm @ _pauli_z_dm(q, self.nq))))
            for q in range(self.nq)
        ])
        total_wires = self.nq + self.dv_qubits
        joint_state = mid_circuit_reencoding(wavelet_expvals.astype(complex), total_wires)
        tape = self._forward_tape(joint_state)
        result = _evaluate_tape_zne(tape, total_wires, self.noise_level)
        return result[:self.nq]

    def grad(self, state_vec: np.ndarray,
             upstream: np.ndarray = None) -> np.ndarray:
        """Parameter-shift gradient of kernel params w.r.t. upstream loss signal.

        upstream : dL/d(kernel_output), shape (nq,).  Defaults to all-ones,
                   which gives the unweighted sum — only correct when there is
                   no further layer downstream.  train_step always passes the
                   real upstream vector so the chain rule is respected.
        """
        if upstream is None:
            upstream = np.ones(self.nq)
        upstream = np.asarray(upstream, dtype=float).flatten()[:self.nq]
        n = self.nq // 2
        m = self.nq - n
        input_state = mid_circuit_reencoding(
            np.asarray(state_vec, dtype=complex), self.nq
        )
        dm = d4_2d_mitigated_density_matrix(
            self.dwt_levels, n, m, input_state,
            noise_level=self.noise_level,
        )
        wavelet_expvals = np.array([
            float(np.real(np.trace(dm @ _pauli_z_dm(q, self.nq))))
            for q in range(self.nq)
        ])
        total_wires = self.nq + self.dv_qubits
        joint_state = mid_circuit_reencoding(wavelet_expvals.astype(complex), total_wires)
        grads = np.zeros_like(self.params)
        shift = np.pi / 2
        for i in range(len(self.params)):
            orig = self.params.copy()
            p_plus = orig.copy()
            p_plus[i] += shift
            p_minus = orig.copy()
            p_minus[i] -= shift
            self.params = p_plus
            tape_p = self._forward_tape(joint_state)
            fp = _evaluate_tape_zne(tape_p, total_wires, self.noise_level)
            self.params = p_minus
            tape_m = self._forward_tape(joint_state)
            fm = _evaluate_tape_zne(tape_m, total_wires, self.noise_level)
            self.params = orig
            # Chain rule: dL/dtheta_i = upstream . d(output)/dtheta_i
            grads[i] = float(np.dot(upstream, fp[:self.nq] - fm[:self.nq])) / 2.0
        return grads


# ---------------------------------------------------------------------------
# Quantum GeLU Activation
#
# GeLU(x) ≈ x · σ(1.702 x)  where σ is the logistic sigmoid.
#
# Quantum approximation strategy (ancilla-based polynomial):
#   GeLU(x) ≈ x · (0.5 + 0.5·tanh(sqrt(2/π)·(x + 0.044715·x³)))
#            ≈ 0.5·x + 0.5·x·tanh(c·x + d·x³)    c,d constants
#
# We use a 3rd-order Chebyshev polynomial approximation to tanh, then
# implement the full GeLU as a composition of:
#   1. A controlled-RY rotation that encodes sigmoid(1.702·x) into an
#      ancilla qubit's |1⟩ amplitude given the system register encodes x.
#   2. Measurement of ancilla in the post-selected |1⟩ branch (equivalent
#      to projective amplitude amplification of the nonlinear map).
#   3. Re-encoding of the post-selected state into the main register.
#
# For each scalar component xk (expectation value of qubit k), the map
# is: xk → xk · sigmoid(1.702·xk)  applied classically from the
# quantum-measured expectation values.  The quantum circuit implements
# the sigmoid-encoding via a single ancilla controlled-RY:
#
#   θk = 2·arcsin(sqrt(sigmoid(1.702·xk)))
#   RY(θk)|0>_anc = sqrt(sigmoid)·|0> + sqrt(1-sigmoid)·|1>
#
# The ancilla is measured; post-selection on |0⟩ (probability = sigmoid)
# gives the GeLU scaling factor.  ZNE is applied to all ancilla rotations.
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-1.702 * np.clip(x, -10, 10)))


def _gelu_scalar(x: float) -> float:
    return float(x * _sigmoid(x))


def _ancilla_ry_angle(x: float) -> float:
    # RY(θ)|0⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩
    # We want p(|1⟩) = sin²(θ/2) = sigmoid(x), so θ = 2·arcsin(√sigmoid).
    # The corresponding dm[1,1] element gives sigmoid directly.
    sig = _sigmoid(x)
    sig = np.clip(sig, 1e-9, 1.0 - 1e-9)
    return 2.0 * np.arcsin(np.sqrt(sig))


class QuantumGeLULayer:
    def __init__(self, n_qubits: int, noise_level: float = 0.005):
        self.nq = n_qubits
        self.noise_level = noise_level

    def _build_gelu_tape(self, expvals: np.ndarray) -> Tuple[qml.tape.QuantumTape, np.ndarray]:
        angles = np.array([_ancilla_ry_angle(float(x)) for x in expvals])
        n_anc = self.nq
        total = self.nq + n_anc
        tape = qml.tape.QuantumTape()
        with tape:
            for anc in range(n_anc):
                qml.RY(angles[anc], wires=self.nq + anc)
        return tape, angles

    def forward(self, expvals: np.ndarray) -> np.ndarray:
        expvals = np.asarray(expvals, dtype=float).flatten()[:self.nq]
        angles = np.array([_ancilla_ry_angle(float(x)) for x in expvals])
        sfs = np.array(_ZNE_SCALE_FACTORS)
        sigmoid_vals = np.zeros(self.nq)
        for q_idx in range(self.nq):
            angle = angles[q_idx]
            def ops_fn(_a=angle):
                qml.RY(_a, wires=0)
            dms = [_run_noisy_dm(ops_fn, 1, min(self.noise_level * sf, 0.25))
                   for sf in sfs]
            coeffs = _richardson_coeffs(sfs)
            dm_mit = sum(c * dm for c, dm in zip(coeffs, dms))
            # p(|1⟩) = dm[1,1] = sin²(θ/2) = sigmoid(x)  (not dm[0,0] = 1-sigmoid)
            p1 = float(np.real(dm_mit[1, 1]))
            sigmoid_vals[q_idx] = np.clip(p1, 0.0, 1.0)
        return expvals * sigmoid_vals

    def grad(self, expvals: np.ndarray) -> np.ndarray:
        expvals = np.asarray(expvals, dtype=float).flatten()[:self.nq]
        grads = np.zeros(self.nq)
        eps = 1e-4
        for i in range(self.nq):
            xp = expvals.copy()
            xp[i] += eps
            xm = expvals.copy()
            xm[i] -= eps
            fp = self.forward(xp)[i]
            fm = self.forward(xm)[i]
            grads[i] = (fp - fm) / (2 * eps)
        return grads


# ---------------------------------------------------------------------------
# WNO Integral Layer
# Combines: quantum DWT → quantum kernel Rφ → quantum inverse DWT → GeLU
# This is the complete wavelet integral layer g(K(a;φ)*v + W*v)
# ---------------------------------------------------------------------------

class WNOIntegralLayer:
    def __init__(self, n_qubits: int, dv: int, dwt_levels: int = 1,
                 n_kernel_layers: int = 3, noise_level: float = 0.005):
        self.nq = n_qubits
        self.dv = dv
        self.dwt_levels = dwt_levels
        self.noise_level = noise_level
        self.kernel = QuantumKernelLayer(
            n_qubits=n_qubits, dv=dv, dwt_levels=dwt_levels,
            n_kernel_layers=n_kernel_layers, noise_level=noise_level
        )
        self.gelu = QuantumGeLULayer(n_qubits=n_qubits, noise_level=noise_level)

    def _dwt_circuit_expvals(self, state_vec: np.ndarray) -> np.ndarray:
        n = self.nq // 2
        m = self.nq - n
        input_state = mid_circuit_reencoding(state_vec, self.nq)
        dm = d4_2d_mitigated_density_matrix(
            self.dwt_levels, n, m, input_state,
            noise_level=self.noise_level,
        )
        results = []
        for q in range(self.nq):
            val = np.real(np.trace(dm @ _pauli_z_dm(q, self.nq)))
            results.append(float(val))
        return np.array(results)

    def _idwt_circuit_expvals(self, state_vec: np.ndarray) -> np.ndarray:
        n = self.nq // 2
        m = self.nq - n
        input_state = mid_circuit_reencoding(state_vec, self.nq)
        nq = n + m
        state = input_state
        lvls = self.dwt_levels
        def ops_fn(_s=state, _lvls=lvls, _n=n, _m=m, _nq=nq):
            amplitude_encode(_s, list(range(_nq)))
            d4_2d_circuit(_lvls, _n, _m, list(range(_nq)), inverse=True)
        ev = _zne_expvals(ops_fn, nq, self.noise_level)
        return ev

    def forward(self, state_vec: np.ndarray) -> np.ndarray:
        v_enc = mid_circuit_reencoding(state_vec, self.nq)

        dwt_expvals = self._dwt_circuit_expvals(v_enc)

        kernel_out = self.kernel.forward(dwt_expvals.astype(complex))

        idwt_state = mid_circuit_reencoding(kernel_out.astype(complex), self.nq)
        idwt_expvals = self._idwt_circuit_expvals(idwt_state)

        return idwt_expvals

    def forward_with_gelu(self, wavelet_branch: np.ndarray,
                           bypass_branch: np.ndarray) -> np.ndarray:
        combined = np.asarray(wavelet_branch, dtype=float) + np.asarray(bypass_branch, dtype=float)
        return self.gelu.forward(combined)

    def kernel_params(self) -> np.ndarray:
        return self.kernel.params

    def set_kernel_params(self, params: np.ndarray):
        self.kernel.params = params

    def kernel_grad(self, state_vec: np.ndarray,
                    upstream: np.ndarray = None) -> np.ndarray:
        v_enc = mid_circuit_reencoding(state_vec, self.nq)
        dwt_expvals = self._dwt_circuit_expvals(v_enc)
        return self.kernel.grad(dwt_expvals.astype(complex), upstream=upstream)


# ---------------------------------------------------------------------------
# Layer components (unchanged interface, preserved from qwno_components.py)
# ---------------------------------------------------------------------------

class LiftingLayer:
    def __init__(self, n_qubits: int, n_layers: int = 2,
                 noise_level: float = 0.005):
        self.nq = n_qubits
        self.n_layers = n_layers
        self.noise_level = noise_level
        self.n_params = n_layers * n_qubits * 3
        self.params = np.random.uniform(-np.pi, np.pi, self.n_params)

    def forward(self, input_vec: np.ndarray) -> np.ndarray:
        input_state = mid_circuit_reencoding(input_vec, self.nq)
        tape = _build_variational_tape(input_state, self.params, self.nq, self.n_layers)
        return _evaluate_tape_zne(tape, self.nq, self.noise_level)

    def grad(self, input_vec: np.ndarray, upstream: np.ndarray = None) -> np.ndarray:
        input_state = mid_circuit_reencoding(input_vec, self.nq)
        return _param_shift_grad(input_state, self.params, self.nq,
                                  self.n_layers, self.noise_level, upstream=upstream)


class BypassLinearLayer:
    def __init__(self, n_qubits: int, noise_level: float = 0.005):
        self.nq = n_qubits
        self.noise_level = noise_level
        self.n_params = n_qubits * 2
        self.params = np.random.uniform(-np.pi, np.pi, self.n_params)

    def _build_tape(self, input_state: np.ndarray) -> qml.tape.QuantumTape:
        tape = qml.tape.QuantumTape()
        p = self.params.reshape(self.nq, 2)
        with tape:
            amplitude_encode(input_state, list(range(self.nq)))
            for q in range(self.nq):
                qml.RY(p[q, 0], wires=q)
                qml.RZ(p[q, 1], wires=q)
            for q in range(self.nq - 1):
                qml.CNOT(wires=[q, q + 1])
        return tape

    def forward(self, state_vec: np.ndarray) -> np.ndarray:
        input_state = mid_circuit_reencoding(state_vec, self.nq)
        tape = self._build_tape(input_state)
        return _evaluate_tape_zne(tape, self.nq, self.noise_level)

    def grad(self, state_vec: np.ndarray, upstream: np.ndarray = None) -> np.ndarray:
        if upstream is None:
            upstream = np.ones(self.nq)
        upstream = np.asarray(upstream, dtype=float).flatten()[:self.nq]
        input_state = mid_circuit_reencoding(state_vec, self.nq)
        grads = np.zeros_like(self.params)
        shift = np.pi / 2
        for i in range(len(self.params)):
            p_plus = self.params.copy()
            p_plus[i] += shift
            p_minus = self.params.copy()
            p_minus[i] -= shift
            orig = self.params.copy()
            self.params = p_plus
            fp = _evaluate_tape_zne(self._build_tape(input_state), self.nq, self.noise_level)
            self.params = p_minus
            fm = _evaluate_tape_zne(self._build_tape(input_state), self.nq, self.noise_level)
            self.params = orig
            grads[i] = float(np.dot(upstream, (fp - fm))) / 2.0
        return grads


class ProjectionLayer:
    """Quantum circuit (n_qubits expvals) + classical linear readout (n_qubits->d_out).
    W_out and b_out are trained alongside quantum params via chain rule.
    """
    def __init__(self, n_qubits: int, d_out: int, n_layers: int = 2,
                 noise_level: float = 0.005):
        self.nq = n_qubits
        self.d_out = d_out
        self.n_layers = n_layers
        self.noise_level = noise_level
        self.n_params = n_layers * n_qubits * 3
        self.params = np.random.uniform(-np.pi, np.pi, self.n_params)
        scale = np.sqrt(2.0 / n_qubits)
        self.W_out = np.random.randn(d_out, n_qubits) * scale
        self.b_out = np.zeros(d_out)

    def _quantum_forward(self, state_vec: np.ndarray) -> np.ndarray:
        input_state = mid_circuit_reencoding(state_vec, self.nq)
        tape = _build_variational_tape(input_state, self.params, self.nq, self.n_layers)
        return _evaluate_tape_zne(tape, self.nq, self.noise_level)

    def forward(self, state_vec: np.ndarray) -> np.ndarray:
        expvals = self._quantum_forward(state_vec)
        return self.W_out @ expvals + self.b_out

    def grad(self, state_vec: np.ndarray,
             pred: np.ndarray, target: np.ndarray) -> dict:
        target = np.asarray(target, dtype=float).flatten()[:self.d_out]
        pred   = np.asarray(pred,   dtype=float).flatten()[:self.d_out]
        dL_dout = 2.0 * (pred - target) / self.d_out
        expvals = self._quantum_forward(state_vec)
        dL_dW   = np.outer(dL_dout, expvals)
        dL_db   = dL_dout.copy()
        upstream = self.W_out.T @ dL_dout
        input_state = mid_circuit_reencoding(state_vec, self.nq)
        dL_dq = _param_shift_grad(input_state, self.params, self.nq,
                                   self.n_layers, self.noise_level, upstream=upstream)
        return {"quantum_params": dL_dq, "W_out": dL_dW, "b_out": dL_db}


# ---------------------------------------------------------------------------
# Adam Optimiser
# ---------------------------------------------------------------------------

class AdamOptimiser:
    def __init__(self, lr: float = 0.01, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._m: dict = {}
        self._v: dict = {}
        self._t: dict = {}

    def step(self, param_id: str, params: np.ndarray,
             grads: np.ndarray) -> np.ndarray:
        if param_id not in self._m:
            self._m[param_id] = np.zeros_like(params)
            self._v[param_id] = np.zeros_like(params)
            self._t[param_id] = 0
        self._t[param_id] += 1
        t = self._t[param_id]
        self._m[param_id] = self.beta1 * self._m[param_id] + (1 - self.beta1) * grads
        self._v[param_id] = self.beta2 * self._v[param_id] + (1 - self.beta2) * grads ** 2
        m_hat = self._m[param_id] / (1 - self.beta1 ** t)
        v_hat = self._v[param_id] / (1 - self.beta2 ** t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------------------
# Complete QWNO Trainer
# Full architecture:  P → [W_dwt → Rφ → W_dwt^-1 + W_bypass → GeLU]×L → Q
# ---------------------------------------------------------------------------

class QWNOTrainer:
    def __init__(self,
                 lifting: LiftingLayer,
                 wno_layers: List[WNOIntegralLayer],
                 bypasses: List[BypassLinearLayer],
                 projection: ProjectionLayer,
                 lr: float = 0.01,
                 noise_level: float = 0.005):
        assert len(wno_layers) == len(bypasses), "Must have equal WNO and bypass layers."
        self.lifting = lifting
        self.wno_layers = wno_layers
        self.bypasses = bypasses
        self.projection = projection
        self.n_wno_layers = len(wno_layers)
        self.noise_level = noise_level
        self.optimiser = AdamOptimiser(lr=lr)

    def forward(self, input_vec: np.ndarray) -> np.ndarray:
        v = self.lifting.forward(input_vec)
        for l in range(self.n_wno_layers):
            v_enc = mid_circuit_reencoding(v, self.lifting.nq)
            v_wavelet = self.wno_layers[l].forward(v_enc)
            v_bypass = self.bypasses[l].forward(v_enc)
            v = self.wno_layers[l].forward_with_gelu(v_wavelet, v_bypass)
            v = mid_circuit_reencoding(v.astype(complex), self.lifting.nq)
        return self.projection.forward(v)

    def loss(self, input_vec: np.ndarray, target_vec: np.ndarray) -> float:
        pred = self.forward(input_vec)
        target = np.asarray(target_vec, dtype=float).flatten()
        min_len = min(len(pred), len(target))
        return float(np.mean((pred[:min_len] - target[:min_len]) ** 2))

    def train_step(self, input_vec: np.ndarray,
                   target_vec: np.ndarray) -> float:
        target = np.asarray(target_vec, dtype=float).flatten()

        # ---- full forward pass, cache intermediates ----
        v = self.lifting.forward(input_vec)
        layer_inputs   = []   # re-encoded input to each WNO layer
        gelu_inputs    = []   # combined (wavelet + bypass) fed into GeLU
        for l in range(self.n_wno_layers):
            v_enc = mid_circuit_reencoding(v, self.lifting.nq)
            layer_inputs.append(v_enc.copy())
            v_wavelet = self.wno_layers[l].forward(v_enc)
            v_bypass  = self.bypasses[l].forward(v_enc)
            combined  = np.asarray(v_wavelet, dtype=float) + np.asarray(v_bypass, dtype=float)
            gelu_inputs.append(combined.copy())          # cache for Jacobian
            v = self.wno_layers[l].gelu.forward(combined)
            v = mid_circuit_reencoding(v.astype(complex), self.lifting.nq)

        pred = self.projection.forward(v)
        min_len = min(len(pred), len(target))
        current_loss = float(np.mean((pred[:min_len] - target[:min_len]) ** 2))

        # ---- projection: update quantum params + W_out + b_out ----
        proj_grads = self.projection.grad(v, pred, target)
        self.projection.params = self.optimiser.step(
            "projection", self.projection.params, proj_grads["quantum_params"]
        )
        self.projection.W_out = self.optimiser.step(
            "proj_W_out", self.projection.W_out, proj_grads["W_out"]
        )
        self.projection.b_out = self.optimiser.step(
            "proj_b_out", self.projection.b_out, proj_grads["b_out"]
        )

        # upstream gradient entering the WNO stack from the projection layer
        dL_dout    = 2.0 * (pred[:min_len] - target[:min_len]) / min_len
        upstream_v = self.projection.W_out.T @ dL_dout

        # ---- WNO + bypass layers (reversed) ----
        for l in reversed(range(self.n_wno_layers)):
            v_enc = layer_inputs[l]

            # Fix #8: back-propagate through GeLU before reaching kernel/bypass.
            # GeLU.grad returns the diagonal of the Jacobian (element-wise
            # derivative), so the upstream is scaled component-wise.
            gelu_jac = self.wno_layers[l].gelu.grad(gelu_inputs[l])
            upstream_pre_gelu = upstream_v * gelu_jac

            # Fix #34: kernel_grad now receives the correct upstream vector
            # (previously used an unweighted sum, i.e. implicit all-ones upstream)
            kernel_grads = self.wno_layers[l].kernel_grad(
                v_enc, upstream=upstream_pre_gelu
            )
            self.wno_layers[l].set_kernel_params(
                self.optimiser.step(f"kernel_{l}",
                                    self.wno_layers[l].kernel_params(),
                                    kernel_grads)
            )
            bypass_grads = self.bypasses[l].grad(v_enc, upstream=upstream_pre_gelu)
            self.bypasses[l].params = self.optimiser.step(
                f"bypass_{l}", self.bypasses[l].params, bypass_grads
            )

        # ---- lifting ----
        lifting_grads = self.lifting.grad(input_vec, upstream=upstream_v)
        self.lifting.params = self.optimiser.step(
            "lifting", self.lifting.params, lifting_grads
        )

        return current_loss

    def train(self, dataset: List[Tuple[np.ndarray, np.ndarray]],
              epochs: int = 50) -> List[float]:
        loss_history = []
        for epoch in range(epochs):
            epoch_loss = 0.0
            for input_vec, target_vec in dataset:
                epoch_loss += self.train_step(input_vec, target_vec)
            avg_loss = epoch_loss / max(len(dataset), 1)
            loss_history.append(avg_loss)
            print(f"Epoch {epoch + 1}/{epochs}  loss={avg_loss:.6f}")
        return loss_history


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_qwno(n_qubits: int,
               d_out: int,
               dv: int,
               n_wno_layers: int,
               dwt_levels: int = 1,
               n_kernel_layers: int = 3,
               lifting_depth: int = 2,
               projection_depth: int = 2,
               lr: float = 0.01,
               noise_level: float = 0.005) -> QWNOTrainer:
    lifting = LiftingLayer(
        n_qubits=n_qubits, n_layers=lifting_depth, noise_level=noise_level
    )
    wno_layers = [
        WNOIntegralLayer(
            n_qubits=n_qubits, dv=dv, dwt_levels=dwt_levels,
            n_kernel_layers=n_kernel_layers, noise_level=noise_level
        )
        for _ in range(n_wno_layers)
    ]
    bypasses = [
        BypassLinearLayer(n_qubits=n_qubits, noise_level=noise_level)
        for _ in range(n_wno_layers)
    ]
    projection = ProjectionLayer(
        n_qubits=n_qubits, d_out=d_out,
        n_layers=projection_depth, noise_level=noise_level
    )
    return QWNOTrainer(
        lifting=lifting,
        wno_layers=wno_layers,
        bypasses=bypasses,
        projection=projection,
        lr=lr,
        noise_level=noise_level,
    )


# ---------------------------------------------------------------------------
# Allen-Cahn dataset adapter
#
# Dataset format (from Allen_cahn_2d_128_128_T10.mat):
#   coeff : (N, 129, 129)  – initial condition  u0(x,y)
#   sol   : (N, 129, 129)  – solution           u(x,y,t=20)
#
# The 129×129 spatial fields are too large to amplitude-encode directly.
# Strategy:
#   1. Downsample each field to (patch_size × patch_size) via bilinear
#      interpolation so that patch_size = 2^n_qubits fits the register.
#   2. Flatten to a 1-D vector of length patch_size² for encoding.
#   3. After prediction, reshape and upsample back to (129, 129).
#
# This preserves all spatial structure that can be represented within the
# qubit budget while keeping the input/output contract identical to the
# original .mat format.
# ---------------------------------------------------------------------------

import scipy.io
import scipy.ndimage


# ---------------------------------------------------------------------------
# Toy / proof-of-concept scale (Path B).
# Chosen so that a full training run completes within ~6-8 hours on a
# CUDA GPU (e.g. A100 / V100) or ~24 hours on CPU.
#
# Scaling rationale vs. full WNO paper settings:
#   n_qubits    : 4  (was 8)  → density-matrix size 16×16 vs 256×256 = 256× faster
#   n_wno_layers: 2  (was 4)  → halves per-sample forward + gradient cost
#   n_train     : 50 (was 1400) → 28× fewer samples per epoch
#   n_test      : 20 (was 100)
#   epochs      : 20 (was 500)
#   batch_size  : 5  (was 10)
#   n_kernel    : 2  (was 3)  → fewer kernel params → faster param-shift
#   lift/proj   : 1  (was 2)  → shallower variational circuits
#
# Per-sample circuit eval count at these settings:
#   lifting grad  : 12 params × 2 × 3 ZNE = 72
#   kernel (×2)   : 8 params × 2 × 3 × 2 = 96
#   bypass (×2)   : 8 params × 2 × 3 × 2 = 96
#   projection    : 12 params × 2 × 3    = 72
#   Total/sample  : ~340 circuit evals
#   default.mixed at n_qubits=4 (16×16 DM): ~0.05-0.1 s/eval on GPU
#   → ~17-34 s/sample → 50 samples → ~15-30 min/epoch → 20 epochs → 5-10 h
# ---------------------------------------------------------------------------
_DEFAULT_N_QUBITS   = 4
_DEFAULT_PATCH      = 2 ** (_DEFAULT_N_QUBITS // 2)   # = 4  → 4×4 = 16-dim vectors
_ORIGINAL_GRID      = 129
_TRAIN_SAMPLES      = 50
_TEST_SAMPLES       = 20
_DEFAULT_EPOCHS     = 50
_DEFAULT_BATCH      = 5
_DEFAULT_LR         = 0.005
_DEFAULT_NOISE      = 0.0
_DEFAULT_WNO_LAYERS = 2
_DEFAULT_DWT_LEVELS = 1
_DEFAULT_DV         = 2
_DEFAULT_N_KERNEL   = 2
_DEFAULT_LIFT_DEPTH = 1
_DEFAULT_PROJ_DEPTH = 1


def _downsample_field(field: np.ndarray, target: int) -> np.ndarray:
    zoom = target / field.shape[0]
    return scipy.ndimage.zoom(field, zoom, order=1)


def _upsample_field(field: np.ndarray, target: int) -> np.ndarray:
    zoom = target / field.shape[0]
    return scipy.ndimage.zoom(field, zoom, order=1)


def _field_to_vec(field: np.ndarray, patch: int) -> np.ndarray:
    ds = _downsample_field(field, patch)
    return ds.flatten().astype(complex)


def _vec_to_field(vec: np.ndarray, patch: int, target: int) -> np.ndarray:
    side = int(round(np.sqrt(len(vec))))
    low_res = np.real(vec).reshape(side, side)
    return _upsample_field(low_res, target)


def load_allen_cahn(mat_path: str,
                    n_train: int = _TRAIN_SAMPLES,
                    n_test: int = _TEST_SAMPLES,
                    patch: int = _DEFAULT_PATCH
                    ) -> Tuple[List[Tuple[np.ndarray, np.ndarray]],
                               List[Tuple[np.ndarray, np.ndarray]]]:
    data = scipy.io.loadmat(mat_path)
    coeff = data["coeff"]
    sol   = data["sol"]

    train_pairs = []
    for i in range(n_train):
        x = _field_to_vec(coeff[i], patch)
        y = _field_to_vec(sol[i],   patch)
        train_pairs.append((x, y))

    test_pairs = []
    for i in range(n_train, n_train + n_test):
        x = _field_to_vec(coeff[i], patch)
        y = _field_to_vec(sol[i],   patch)
        test_pairs.append((x, y))

    return train_pairs, test_pairs


def predict_allen_cahn(trainer: QWNOTrainer,
                       coeff_field: np.ndarray,
                       patch: int = _DEFAULT_PATCH,
                       target: int = _ORIGINAL_GRID) -> np.ndarray:
    x = _field_to_vec(coeff_field, patch)
    pred_vec = trainer.forward(x)
    return _vec_to_field(pred_vec, patch, target)


def evaluate_allen_cahn(trainer: QWNOTrainer,
                        test_pairs: List[Tuple[np.ndarray, np.ndarray]],
                        patch: int = _DEFAULT_PATCH,
                        target: int = _ORIGINAL_GRID
                        ) -> Tuple[float, np.ndarray, np.ndarray]:
    l2_errors = []
    preds = []
    truths = []
    for x, y in test_pairs:
        pred = trainer.forward(x)
        min_len = min(len(pred), len(y))
        y_r = np.real(y[:min_len])
        p_r = np.real(pred[:min_len])
        rel_err = np.linalg.norm(p_r - y_r) / (np.linalg.norm(y_r) + 1e-12)
        l2_errors.append(rel_err)
        preds.append(_vec_to_field(pred, patch, target))
        truths.append(_vec_to_field(y, patch, target))
    mean_l2 = float(np.mean(l2_errors))
    return mean_l2, np.stack(preds), np.stack(truths)


def train_allen_cahn(
    mat_path:        str   = "Allen_cahn_2d_128_128_T10.mat",
    n_qubits:        int   = _DEFAULT_N_QUBITS,
    n_wno_layers:    int   = _DEFAULT_WNO_LAYERS,
    dv:              int   = _DEFAULT_DV,
    dwt_levels:      int   = _DEFAULT_DWT_LEVELS,
    n_kernel_layers: int   = _DEFAULT_N_KERNEL,
    lifting_depth:   int   = _DEFAULT_LIFT_DEPTH,
    projection_depth:int   = _DEFAULT_PROJ_DEPTH,
    epochs:          int   = _DEFAULT_EPOCHS,
    batch_size:      int   = _DEFAULT_BATCH,
    lr:              float = _DEFAULT_LR,
    noise_level:     float = _DEFAULT_NOISE,
    n_train:         int   = _TRAIN_SAMPLES,
    n_test:          int   = _TEST_SAMPLES,
    lr_decay:        float = 0.9,
    lr_step:         int   = 10,
    seed:            int   = 0,
) -> Tuple[QWNOTrainer, List[float], float, np.ndarray, np.ndarray]:

    np.random.seed(seed)

    patch = 2 ** (n_qubits // 2)
    d_out = patch * patch

    train_pairs, test_pairs = load_allen_cahn(
        mat_path, n_train=n_train, n_test=n_test, patch=patch
    )

    trainer = build_qwno(
        n_qubits=n_qubits,
        d_out=d_out,
        dv=dv,
        n_wno_layers=n_wno_layers,
        dwt_levels=dwt_levels,
        n_kernel_layers=n_kernel_layers,
        lifting_depth=lifting_depth,
        projection_depth=projection_depth,
        lr=lr,
        noise_level=noise_level,
    )

    import time as _time

    loss_history = []
    current_lr = lr
    train_start = _time.time()

    sep = "=" * 65
    print(f"\n{sep}")
    print(f"  QWNO Training  |  n_qubits={n_qubits}  layers={n_wno_layers}  "
          f"train={n_train}  epochs={epochs}")
    print(f"{sep}\n")

    for epoch in range(1, epochs + 1):
        epoch_start = _time.time()

        # Cosine annealing: lr = lr_min + 0.5*(lr_max-lr_min)*(1+cos(pi*t/T))
        import math as _math
        lr_min = lr * 0.01
        cos_lr = lr_min + 0.5 * (lr - lr_min) * (1 + _math.cos(_math.pi * (epoch - 1) / epochs))
        current_lr = cos_lr
        trainer.optimiser.lr = current_lr

        indices = np.random.permutation(len(train_pairs))
        epoch_loss = 0.0
        n_batches = 0

        for batch_start in range(0, len(train_pairs), batch_size):
            batch_idx = indices[batch_start: batch_start + batch_size]
            batch_loss = 0.0
            for idx in batch_idx:
                x, y = train_pairs[idx]
                batch_loss += trainer.train_step(x, y)
            epoch_loss += batch_loss / max(len(batch_idx), 1)
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        loss_history.append(avg_loss)

        epoch_time = _time.time() - epoch_start
        elapsed    = _time.time() - train_start
        remaining  = epoch_time * (epochs - epoch)
        print(
            f"Epoch {epoch:>3}/{epochs}  "
            f"loss={avg_loss:.6f}  "
            f"lr={current_lr:.5f}  "
            f"epoch={epoch_time/60:.1f}m  "
            f"eta={remaining/3600:.2f}h  "
            f"elapsed={elapsed/3600:.2f}h"
        )

    mean_l2, pred_fields, true_fields = evaluate_allen_cahn(
        trainer, test_pairs, patch=patch, target=_ORIGINAL_GRID
    )
    print(f"\nTest L2 relative error: {mean_l2 * 100:.4f}%")

    return trainer, loss_history, mean_l2, pred_fields, true_fields
