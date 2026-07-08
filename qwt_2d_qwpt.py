"""
2-D Haar and D4 Quantum Wavelet Packet Transforms  (2D-HQWPT / 2D-D4QWPT)
and V^k_n Simulated-Network Gates
===========================================================================
IEEE #9337176 — Li et al., "Multilevel 2-D Quantum Wavelet Transforms"

QWPT vs QWT
-----------
QWT  (other files): applies the 1-D wavelet only to the LL (approximation)
     subband at each level.
QWPT (this file):   applies the 1-D wavelet to ALL subbands simultaneously,
     forming a full binary-tree decomposition.

Gate hierarchy
--------------
V^k_n simulated-network gates (Fig 19):
    V_matrix(U, k_parity, n)  general parity-controlled gate matrix
    V_H(n), V_S0(n),          named instances from Fig 19(a–d)
    V_S1(n), V_Swap(n)
    V_gate                    generic PennyLane gate (QubitUnitary)
    V_H_decomposed            Rz(±π/2) + CNOT circuit for V^0(H ⊗ I)
    V_S0_decomposed           Rz(±2π/3) + CNOT circuit for V^0(S0 ⊗ I)
    V_S1_decomposed           Rz(±5π/12) + CNOT circuit for V^0(S1 ⊗ I)

1-D multilevel QWT (Fig 16):
    H1D_matrix(i, k)          H^i_k  — approximation-subband-only recursion

1-D and 2-D QWPT:
    HQWPT_1D(i, k)            full binary-tree 1-D QWPT
    HQWPT_2D(i, n, m)         2-D Haar QWPT = HQWPT_1D(i,n) ⊗ HQWPT_1D(i,m)  (Fig 17)
    D4QWPT_2D(i, n, m)        2-D D4 QWPT = same with D4 kernel  (Fig 18)

Usage
-----
    from qwt_2d_qwpt import HQWPT_2D_gate, D4QWPT_2D_gate
    import pennylane as qml

    dev = qml.device("default.qubit", wires=11)

    @qml.qnode(dev)
    def circuit():
        qml.AmplitudeEmbedding(image_vec, wires=range(11), normalize=True)
        HQWPT_2D_gate(i=4, n=5, m=6, wires=range(11))   # Fig 17 circuit
        return qml.state()

    # D4 variant (Fig 18):
    D4QWPT_2D_gate(i=4, n=5, m=6, wires=range(11))

    # V gates (Fig 19) — QubitUnitary path:
    V_gate(U=np.kron(_H, np.eye(2)), k_parity=0, n_total=4, wires=range(4))

    # V gates — native Rz+CNOT decomposition:
    V_H_decomposed(wires=[ctrl, target])
    V_S0_decomposed(wires=[ctrl, target])
    V_S1_decomposed(wires=[ctrl, target])
"""

import numpy as np
import pennylane as qml
from scipy.linalg import block_diag as _bdiag
from functools import lru_cache

_a1   = 2 * np.pi / 12
_a2   = 5 * np.pi / 12
_S0   = np.array([[np.cos(_a1), -np.sin(_a1)], [np.sin(_a1),  np.cos(_a1)]], dtype=complex)
_S1   = np.array([[np.cos(_a2), -np.sin(_a2)], [np.sin(_a2),  np.cos(_a2)]], dtype=complex)
_H    = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0],
                  [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


def _I(k: int) -> np.ndarray:
    return np.eye(max(1, 2**k), dtype=complex)


def _P(a: int, b: int) -> np.ndarray:
    a, b = max(1, a), max(1, b)
    if a == 1: return np.eye(b, dtype=complex)
    if b == 1: return np.eye(a, dtype=complex)
    M = np.zeros((a * b, a * b), dtype=complex)
    for v in range(b):
        for z in range(a):
            M[z * b + v, v * a + z] = 1.0
    return M


def _Q1d(k: int) -> np.ndarray:
    N = 2**k
    Q = np.zeros((N, N), dtype=complex)
    for s in range(N):
        ctrl = s & 1
        ns   = s
        for i in range(1, k):
            b  = (s >> i) & 1
            ns = (ns & ~(1 << i)) | ((b ^ ctrl) << i)
        Q[ns, s] = 1.0
    return Q


@lru_cache(maxsize=128)
def W_haar_1d(k: int) -> np.ndarray:
    if k <= 0: return np.array([[1]], dtype=complex)
    return _P(2**(k - 1), 2) @ np.kron(_I(k - 1), _H)


@lru_cache(maxsize=128)
def W_d4_1d(k: int) -> np.ndarray:
    if k <= 0: return np.array([[1]], dtype=complex)
    N  = 2**k
    Ih = _I(k - 1)
    Q  = _Q1d(k)
    Qi = Q.conj().T
    Dp = np.kron(Ih, _S1) @ Q @ np.kron(Ih, _S0) @ Qi
    return _P(N // 2, 2) @ Dp


def V_matrix(U: np.ndarray, k_parity: int, n_total: int) -> np.ndarray:
    """
    V^k_parity_{n_total}(U): parity-controlled simulated-network gate (Fig 19).
    Applies U to the top m qubits when XOR-parity of the bottom (n_total - m)
    control qubits equals k_parity.  m = log2(dim U).
    Ref: Mottonen et al. [34] / Plesch-Brukner [45].

    Parameters
    ----------
    U        : target unitary, shape (2^m, 2^m)
    k_parity : 0 or 1 — which XOR parity of control bits activates U
    n_total  : total number of qubits (n_total - m are control qubits)
    """
    sz_U   = U.shape[0]
    m      = int(round(np.log2(sz_U)))
    n_ctrl = n_total - m
    N      = 2**n_total
    mat    = np.zeros((N, N), dtype=complex)
    for ctrl in range(2**n_ctrl):
        parity = bin(ctrl).count('1') % 2
        blk    = U if parity == k_parity else np.eye(sz_U, dtype=complex)
        mat[ctrl * sz_U:(ctrl + 1) * sz_U,
            ctrl * sz_U:(ctrl + 1) * sz_U] = blk
    return mat


def V_H(n_total: int = 4) -> np.ndarray:
    """
    V^0_n(H ⊗ I_2) matrix — Fig 19(a).

    Parameters
    ----------
    n_total : total number of qubits (default 4 as shown in figure)
    """
    return V_matrix(np.kron(_H, np.eye(2, dtype=complex)), 0, n_total)


def V_S0(n_total: int = 4) -> np.ndarray:
    """
    V^0_n(S_0 ⊗ I_2) matrix — Fig 19(b).

    Parameters
    ----------
    n_total : total number of qubits
    """
    return V_matrix(np.kron(_S0, np.eye(2, dtype=complex)), 0, n_total)


def V_S1(n_total: int = 4) -> np.ndarray:
    """
    V^0_n(S_1 ⊗ I_2) matrix — Fig 19(c).

    Parameters
    ----------
    n_total : total number of qubits
    """
    return V_matrix(np.kron(_S1, np.eye(2, dtype=complex)), 0, n_total)


def V_Swap(n_total: int = 4) -> np.ndarray:
    """
    V^1_n(SWAP ⊗ I_2) matrix — Fig 19(d).

    Parameters
    ----------
    n_total : total number of qubits
    """
    return V_matrix(np.kron(_SWAP, np.eye(2, dtype=complex)), 1, n_total)


def V_gate(U: np.ndarray, k_parity: int, n_total: int, wires, inverse: bool = False):
    """
    PennyLane gate for V^k_parity_{n_total}(U) via QubitUnitary.

    Parameters
    ----------
    U        : target unitary (2^m, 2^m)
    k_parity : 0 or 1
    n_total  : total number of qubits
    wires    : list of n_total wire labels
    inverse  : apply V† if True
    """
    M = V_matrix(U, k_parity, n_total)
    qml.QubitUnitary(M.conj().T if inverse else M, wires=list(wires))


def V_H_decomposed(wires):
    """
    Native-gate decomposition of V^0(H ⊗ I_2) — Fig 19(a).
    Circuit on (ctrl, target): H -> Rz(-π/2) -> CNOT -> Rz(+π/2).
    Angles: ±2π/4 = ±π/2  (read directly from figure).

    Parameters
    ----------
    wires : [ctrl, target] — exactly 2 wire labels
    """
    ctrl, tgt = wires[0], wires[1]
    qml.Hadamard(wires=tgt)
    qml.RZ(-np.pi / 2, wires=tgt)
    qml.CNOT(wires=[ctrl, tgt])
    qml.RZ(np.pi / 2, wires=tgt)


def V_S0_decomposed(wires):
    """
    Native-gate decomposition of V^0(S_0 ⊗ I_2) — Fig 19(b).
    Circuit on (ctrl, target): Rz(+2π/3) -> CNOT -> Rz(-2π/3).

    Parameters
    ----------
    wires : [ctrl, target] — exactly 2 wire labels
    """
    ctrl, tgt = wires[0], wires[1]
    qml.RZ(2 * np.pi / 3, wires=tgt)
    qml.CNOT(wires=[ctrl, tgt])
    qml.RZ(-2 * np.pi / 3, wires=tgt)


def V_S1_decomposed(wires):
    """
    Native-gate decomposition of V^0(S_1 ⊗ I_2) — Fig 19(c).
    Circuit on (ctrl, target): Rz(+5π/12) -> CNOT -> Rz(-5π/12).

    Parameters
    ----------
    wires : [ctrl, target] — exactly 2 wire labels
    """
    ctrl, tgt = wires[0], wires[1]
    qml.RZ(5 * np.pi / 12, wires=tgt)
    qml.CNOT(wires=[ctrl, tgt])
    qml.RZ(-5 * np.pi / 12, wires=tgt)


def H1D_matrix(i: int, k: int, W_fn=None) -> np.ndarray:
    """
    H^i_k: i-level 1-D multilevel QWT on k qubits (Fig 16).
    Approximation-only recursion — only the LL subband is further decomposed.
    H^1_k = W(k)
    H^i_k = block_diag(H^{i-1}_{k-1}, I_{2^{k-1}}) . W(k)

    Parameters
    ----------
    i    : number of decomposition levels
    k    : number of qubits (2^k amplitudes)
    W_fn : 1-D wavelet callable; defaults to W_haar_1d
    """
    if W_fn is None:
        W_fn = W_haar_1d
    if i <= 0: return _I(k)
    if k <= 0: return np.array([[1]], dtype=complex)
    if i == 1: return W_fn(k)
    prev     = H1D_matrix(i - 1, k - 1, W_fn)
    embedded = _bdiag(prev, np.eye(2**(k - 1), dtype=complex)).astype(complex)
    return embedded @ W_fn(k)


def H1D_gate(i: int, k: int, wires, W_fn=None, inverse: bool = False):
    """
    PennyLane gate for H^i_k (1-D multilevel QWT, Fig 16).

    Parameters
    ----------
    i, k  : see H1D_matrix
    wires : list of k wire labels
    W_fn  : 1-D wavelet callable; defaults to W_haar_1d
    inverse : apply inverse transform if True
    """
    U = H1D_matrix(i, k, W_fn)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def HQWPT_1D(i: int, k: int, W_fn=None) -> np.ndarray:
    """
    i-level 1-D QWPT on k qubits — full binary-tree, all-subband decomposition.
    HQWPT(1, k) = W(k)
    HQWPT(i, k) = block_diag(HQWPT(i-1,k-1), HQWPT(i-1,k-1)) . W(k)

    Parameters
    ----------
    i    : number of decomposition levels
    k    : number of qubits (2^k amplitudes)
    W_fn : 1-D wavelet callable; defaults to W_haar_1d
    """
    if W_fn is None:
        W_fn = W_haar_1d
    if i <= 0: return _I(k)
    if k <= 0: return np.array([[1]], dtype=complex)
    if i == 1: return W_fn(k)
    prev = HQWPT_1D(i - 1, k - 1, W_fn)
    both = _bdiag(prev, prev).astype(complex)
    return both @ W_fn(k)


def HQWPT_1D_gate(i: int, k: int, wires, W_fn=None, inverse: bool = False):
    """
    PennyLane gate for HQWPT_1D (1-D all-subband QWPT).

    Parameters
    ----------
    i, k  : see HQWPT_1D
    wires : list of k wire labels
    W_fn  : 1-D wavelet callable; defaults to W_haar_1d
    inverse : apply inverse transform if True
    """
    U = HQWPT_1D(i, k, W_fn)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def HQWPT_2D(i: int, n: int, m: int, W_fn=None) -> np.ndarray:
    """
    i-level 2-D Haar QWPT on n+m qubits (Fig 17).
    HQWPT_2D(i, n, m) = HQWPT_1D(i, n) ⊗ HQWPT_1D(i, m)

    Parameters
    ----------
    i    : number of decomposition levels
    n, m : row/column qubit counts; image is 2^n x 2^m pixels
    W_fn : 1-D wavelet callable; defaults to W_haar_1d
    """
    if W_fn is None:
        W_fn = W_haar_1d
    return np.kron(HQWPT_1D(i, n, W_fn), HQWPT_1D(i, m, W_fn))


def HQWPT_2D_gate(i: int, n: int, m: int, wires, W_fn=None, inverse: bool = False):
    """
    PennyLane gate for the 2-D Haar QWPT (Fig 17).

    Parameters
    ----------
    i, n, m : see HQWPT_2D
    wires   : list of n+m wire labels
    W_fn    : 1-D wavelet callable; defaults to W_haar_1d
    inverse : apply inverse transform if True
    """
    U = HQWPT_2D(i, n, m, W_fn)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def D4QWPT_2D(i: int, n: int, m: int) -> np.ndarray:
    """
    i-level 2-D D4 QWPT on n+m qubits (Fig 18).
    D4QWPT_2D(i, n, m) = HQWPT_1D(i, n, W_d4) ⊗ HQWPT_1D(i, m, W_d4)

    Parameters
    ----------
    i    : number of decomposition levels
    n, m : row/column qubit counts; image is 2^n x 2^m pixels
    """
    return HQWPT_2D(i, n, m, W_fn=W_d4_1d)


def D4QWPT_2D_gate(i: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for the 2-D D4 QWPT (Fig 18).

    Parameters
    ----------
    i, n, m : see D4QWPT_2D
    wires   : list of n+m wire labels
    inverse : apply inverse transform if True
    """
    U = D4QWPT_2D(i, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))
