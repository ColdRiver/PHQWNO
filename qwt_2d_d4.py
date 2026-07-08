"""
2-D Daubechies-D4 Quantum Wavelet Transform  (2D-D4QWT)
========================================================
IEEE #9337176 — Li et al., "Multilevel 2-D Quantum Wavelet Transforms"

Gate hierarchy
--------------
W_d4_1d(k)             single-level 1-D D4 QWT, eq 12 / Fig 5
T_core(j, n, m)        T^j_{n,m},  eq 15  — core block, 2^(n+m-2j+4) qubits
R_core(j, n, m)        R^j_{n,m},  eq 16  — core block, 2^(n+m-2j+4) qubits
D_multilevel(j, n, m)  D^j_{n,m},  eq 18  — full 2^(n+m) operator  [D4 kernel]
L_multilevel(j, n, m)  L^j_{n,m},  eq 18  — full 2^(n+m) operator  [kernel-free]
Q_i(i, n, m)           Q_i,        eq 17  — D^i . ... . D^1  [D4 kernel]
Q_i_prime(i, n, m)     Q'_i,       eq 17  — L^i . ... . L^1
W2D_d4(i, n, m)        full i-level 2D-D4QWT, Theorem 1 / eq 22

Usage
-----
    from qwt_2d_d4 import W2D_d4, W2D_d4_gate
    import pennylane as qml

    M = W2D_d4(i=2, n=3, m=3)            # 64x64 unitary matrix

    dev = qml.device("default.qubit", wires=6)

    @qml.qnode(dev)
    def circuit():
        qml.AmplitudeEmbedding(image_vec, wires=range(6), normalize=True)
        W2D_d4_gate(i=2, n=3, m=3, wires=range(6))
        return qml.state()
"""

import numpy as np
import pennylane as qml
from scipy.linalg import block_diag as _bdiag
from functools import lru_cache

_a1  = 2 * np.pi / 12
_a2  = 5 * np.pi / 12
_S0  = np.array([[np.cos(_a1), -np.sin(_a1)], [np.sin(_a1),  np.cos(_a1)]], dtype=complex)
_S1  = np.array([[np.cos(_a2), -np.sin(_a2)], [np.sin(_a2),  np.cos(_a2)]], dtype=complex)
_S0i = _S0.conj().T
_S1i = _S1.conj().T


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


def _embed(core: np.ndarray, n: int, m: int) -> np.ndarray:
    N = 2**(n + m)
    if core.shape[0] == N:
        return core
    lvl    = int(round(np.log2(core.shape[0])))
    extra  = [np.eye(2**k, dtype=complex) for k in range(lvl, n + m)]
    blocks = [core] + extra
    total  = sum(b.shape[0] for b in blocks)
    if total < N:
        blocks.append(np.eye(N - total, dtype=complex))
    return _bdiag(*blocks).astype(complex)


@lru_cache(maxsize=128)
def W_d4_1d(k: int) -> np.ndarray:
    """
    Single-level 1-D D4 QWT matrix.
    F_{2^k} = P_{2^(k-1), 2} . D^p_{2^k}
    D^p_{2^k} = (I ⊗ S1) Q (I ⊗ S0) Q^{-1}

    Parameters
    ----------
    k : number of qubits
    """
    if k <= 0: return np.array([[1]], dtype=complex)
    N  = 2**k
    Ih = _I(k - 1)
    Q  = _Q1d(k)
    Qi = Q.conj().T
    Dp = np.kron(Ih, _S1) @ Q @ np.kron(Ih, _S0) @ Qi
    return _P(N // 2, 2) @ Dp


def W_d4_1d_gate(k: int, wires, inverse: bool = False):
    """
    PennyLane gate for F_{2^k} (single-level 1-D D4 QWT, eq 12 / Fig 5).

    Parameters
    ----------
    k       : number of qubits
    wires   : list of k wire labels
    inverse : apply F^{-1} if True
    """
    U = W_d4_1d(k)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def W_d4_1d_gate_decomposed(k: int, wires, inverse: bool = False):
    """
    Native-gate decomposition of F_{2^k} using CNOT + S0/S1 rotations + SWAP
    cascade (Fig 5).
    Forward : Q^{-1} -> (I⊗S0) -> Q -> (I⊗S1) -> P_{2^(k-1),2} cascade
    Inverse : P_{2,2^(k-1)} cascade -> (I⊗S1^{-1}) -> Q^{-1} -> (I⊗S0^{-1}) -> Q

    Parameters
    ----------
    k       : number of qubits
    wires   : list of k wire labels
    inverse : apply inverse circuit if True
    """
    wires     = list(wires)
    ctrl_wire = wires[0]
    tgt_wires = wires[1:]

    def _Q():
        for t in tgt_wires:
            qml.CNOT(wires=[ctrl_wire, t])

    def _Qi():
        for t in reversed(tgt_wires):
            qml.CNOT(wires=[ctrl_wire, t])

    def _P_fwd():
        for i in range(k - 1, 0, -1):
            qml.SWAP(wires=[wires[i], wires[i - 1]])

    def _P_inv():
        for i in range(k - 1):
            qml.SWAP(wires=[wires[i], wires[i + 1]])

    if not inverse:
        _Qi()
        for t in tgt_wires:
            qml.QubitUnitary(_S0, wires=[t])
        _Q()
        for t in tgt_wires:
            qml.QubitUnitary(_S1, wires=[t])
        _P_fwd()
    else:
        _P_inv()
        for t in tgt_wires:
            qml.QubitUnitary(_S1i, wires=[t])
        _Qi()
        for t in tgt_wires:
            qml.QubitUnitary(_S0i, wires=[t])
        _Q()


def T_core(j: int, n: int, m: int) -> np.ndarray:
    """
    T^j_{n,m} core block (eq 15) with D4 kernel. Acts on 2^(n+m-2j+4) qubits.
    T^j = Diag(F_{2^(n-j+1)} ⊗ F_{2^(m-j+1)}, I_{r2}, I_{r3})
          . (I_4 ⊗ P_{2^(n-j), 2^(m-j+1)})
          . (I_2 ⊗ P_{2^(n-j+1), 2^(m-j)})

    Parameters
    ----------
    j    : decomposition level, j >= 2
    n, m : row/column qubit counts of the full image register
    """
    qubits = n + m - 2 * j + 4
    N_T    = 2**qubits
    wn, wm = n - j + 1, m - j + 1
    if wn < 1 or wm < 1:
        return np.eye(N_T, dtype=complex)
    WW    = np.kron(W_d4_1d(wn), W_d4_1d(wm))
    sz_r2 = 2**(n + m - 2 * j + 2)
    sz_r3 = 2**(n + m - 2 * j + 3)
    diag  = _bdiag(WW, np.eye(sz_r2), np.eye(sz_r3)).astype(complex)
    sz_Pa = max(1, 2**(n - j + 1)) * max(1, 2**(m - j))
    step1 = (np.kron(_I(1), _P(max(1, 2**(n - j + 1)), max(1, 2**(m - j))))
             if sz_Pa * 2 == N_T else np.eye(N_T, dtype=complex))
    sz_Pb = max(1, 2**(n - j)) * max(1, 2**(m - j + 1))
    step2 = (np.kron(_I(2), _P(max(1, 2**(n - j)), max(1, 2**(m - j + 1))))
             if sz_Pb * 4 == N_T else np.eye(N_T, dtype=complex))
    return diag @ step2 @ step1


def T_gate(j: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for T^j_{n,m} (D4 kernel).

    Parameters
    ----------
    j, n, m : see T_core
    wires   : list of n+m-2j+4 wire labels
    inverse : apply T† if True
    """
    U = T_core(j, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def R_core(j: int, n: int, m: int) -> np.ndarray:
    """
    R^j_{n,m} core block (eq 16). Kernel-independent. Acts on 2^(n+m-2j+4) qubits.
    R^j = (I_2 ⊗ P_{2^(n-j+2), 2^(m-j+1)}) . (I_2 ⊗ P_{2^(n-j+1), 2^(m-j+2)})

    Parameters
    ----------
    j    : decomposition level, j >= 2
    n, m : row/column qubit counts
    """
    P1 = _P(2**(n - j + 2), 2**(m - j + 1))
    P2 = _P(2**(n - j + 1), 2**(m - j + 2))
    return np.kron(_I(1), P1) @ np.kron(_I(1), P2)


def R_gate(j: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for R^j_{n,m}.

    Parameters
    ----------
    j, n, m : see R_core
    wires   : list of n+m-2j+4 wire labels
    inverse : apply R† if True
    """
    U = R_core(j, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def D_multilevel(j: int, n: int, m: int) -> np.ndarray:
    """
    D^j_{n,m} full-space operator (eq 18) with D4 kernel. Size 2^(n+m).
    D^1 = F_{2^n} ⊗ F_{2^m}
    D^j = embed(T^j_{n,m})  for j >= 2

    Parameters
    ----------
    j    : level index, j >= 1
    n, m : row/column qubit counts
    """
    if j == 1:
        return np.kron(W_d4_1d(n), W_d4_1d(m))
    return _embed(T_core(j, n, m), n, m)


def D_gate(j: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for D^j_{n,m} (D4 kernel).

    Parameters
    ----------
    j, n, m : see D_multilevel
    wires   : list of n+m wire labels
    inverse : apply D† if True
    """
    U = D_multilevel(j, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def L_multilevel(j: int, n: int, m: int) -> np.ndarray:
    """
    L^j_{n,m} full-space operator (eq 18). Kernel-independent. Size 2^(n+m).
    L^1 = I
    L^j = embed(R^j_{n,m})  for j >= 2

    Parameters
    ----------
    j    : level index, j >= 1
    n, m : row/column qubit counts
    """
    N = 2**(n + m)
    if j == 1:
        return np.eye(N, dtype=complex)
    return _embed(R_core(j, n, m), n, m)


def L_gate(j: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for L^j_{n,m}.

    Parameters
    ----------
    j, n, m : see L_multilevel
    wires   : list of n+m wire labels
    inverse : apply L† if True
    """
    U = L_multilevel(j, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def Q_i(i: int, n: int, m: int) -> np.ndarray:
    """
    Q_i(2^n, 2^m) from eq 17 with D4 kernel: D^i . D^{i-1} . ... . D^1.

    Parameters
    ----------
    i    : number of levels
    n, m : row/column qubit counts
    """
    N = 2**(n + m)
    Q = np.eye(N, dtype=complex)
    for j in range(1, i + 1):
        Q = D_multilevel(j, n, m) @ Q
    return Q


def Q_i_prime(i: int, n: int, m: int) -> np.ndarray:
    """
    Q'_i(2^n, 2^m) from eq 17: L^i . L^{i-1} . ... . L^1.

    Parameters
    ----------
    i    : number of levels
    n, m : row/column qubit counts
    """
    N  = 2**(n + m)
    Qp = np.eye(N, dtype=complex)
    for j in range(1, i + 1):
        Qp = L_multilevel(j, n, m) @ Qp
    return Qp


def Q_gate(i: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for Q_i (D4 kernel).

    Parameters
    ----------
    i, n, m : see Q_i
    wires   : list of n+m wire labels
    inverse : apply Q_i† if True
    """
    U = Q_i(i, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def Q_prime_gate(i: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for Q'_i.

    Parameters
    ----------
    i, n, m : see Q_i_prime
    wires   : list of n+m wire labels
    inverse : apply (Q'_i)† if True
    """
    U = Q_i_prime(i, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def W2D_d4(i: int, n: int, m: int) -> np.ndarray:
    """
    Full i-level 2D-D4QWT matrix (Theorem 1, eq 22).
    W^i_{2D} = Q'_i(2^n, 2^m) . Q_i(2^n, 2^m)  [D4 kernel]

    Parameters
    ----------
    i    : number of decomposition levels
    n, m : row/column qubit counts; image is 2^n x 2^m pixels
    """
    return Q_i_prime(i, n, m) @ Q_i(i, n, m)


def W2D_d4_gate(i: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for the full i-level 2D-D4QWT.

    Parameters
    ----------
    i, n, m : see W2D_d4
    wires   : list of n+m wire labels
    inverse : apply inverse transform if True
    """
    U = W2D_d4(i, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))
