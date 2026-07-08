"""
2-D Haar Quantum Wavelet Transform  (2D-HQWT)
==============================================
IEEE #9337176 — Li et al., "Multilevel 2-D Quantum Wavelet Transforms"

Gate hierarchy
--------------
W_haar_1d(k)           single-level 1-D Haar QWT, eq 12 / Fig 3
T_core(j, n, m)        T^j_{n,m},  eq 15  — core block, 2^(n+m-2j+4) qubits
R_core(j, n, m)        R^j_{n,m},  eq 16  — core block, 2^(n+m-2j+4) qubits
D_multilevel(j, n, m)  D^j_{n,m},  eq 18  — full 2^(n+m) operator
L_multilevel(j, n, m)  L^j_{n,m},  eq 18  — full 2^(n+m) operator
Q_i(i, n, m)           Q_i,        eq 17  — D^i . ... . D^1
Q_i_prime(i, n, m)     Q'_i,       eq 17  — L^i . ... . L^1
W2D_haar(i, n, m)      full i-level 2D-HQWT, Theorem 1 / eq 22

Usage
-----
    from qwt_2d_haar import W2D_haar, W2D_haar_gate
    import pennylane as qml

    M = W2D_haar(i=2, n=3, m=3)          # 64x64 unitary matrix
    M_inv = W2D_haar(i=2, n=3, m=3).conj().T

    dev = qml.device("default.qubit", wires=6)

    @qml.qnode(dev)
    def circuit():
        qml.AmplitudeEmbedding(image_vec, wires=range(6), normalize=True)
        W2D_haar_gate(i=2, n=3, m=3, wires=range(6))
        return qml.state()
"""

import numpy as np
import pennylane as qml
from scipy.linalg import block_diag as _bdiag
from functools import lru_cache

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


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
def W_haar_1d(k: int) -> np.ndarray:
    """
    Single-level 1-D Haar QWT matrix.
    W^H_{2^k} = P_{2^(k-1), 2} . (I_{2^(k-1)} ⊗ H)

    Parameters
    ----------
    k : number of qubits
    """
    if k <= 0: return np.array([[1]], dtype=complex)
    return _P(2**(k - 1), 2) @ np.kron(_I(k - 1), _H)


def W_haar_1d_gate(k: int, wires, inverse: bool = False):
    """
    PennyLane gate for W^H_{2^k}.

    Parameters
    ----------
    k       : number of qubits
    wires   : list of k wire labels
    inverse : apply (W^H)^{-1} = (W^H)† if True
    """
    U = W_haar_1d(k)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def W_haar_1d_gate_decomposed(k: int, wires, inverse: bool = False):
    """
    Native-gate decomposition of W^H_{2^k} using H + SWAP cascade (Fig 3).
    Forward  : H on last qubit, then SWAP cascade (P_{2^(k-1),2}).
    Inverse  : reverse SWAP cascade (P_{2,2^(k-1)}), then H on last qubit.

    Parameters
    ----------
    k       : number of qubits
    wires   : list of k wire labels
    inverse : apply inverse circuit if True
    """
    wires = list(wires)

    def _P_fwd():
        for i in range(k - 1, 0, -1):
            qml.SWAP(wires=[wires[i], wires[i - 1]])

    def _P_inv():
        for i in range(k - 1):
            qml.SWAP(wires=[wires[i], wires[i + 1]])

    if not inverse:
        qml.Hadamard(wires=wires[-1])
        _P_fwd()
    else:
        _P_inv()
        qml.Hadamard(wires=wires[-1])


def T_core(j: int, n: int, m: int) -> np.ndarray:
    """
    T^j_{n,m} core block (eq 15). Acts on 2^(n+m-2j+4) qubits.
    T^j = Diag(W_{2^(n-j+1)} ⊗ W_{2^(m-j+1)}, I_{r2}, I_{r3})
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
    WW    = np.kron(W_haar_1d(wn), W_haar_1d(wm))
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
    PennyLane gate for T^j_{n,m}.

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
    R^j_{n,m} core block (eq 16). Acts on 2^(n+m-2j+4) qubits.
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
    D^j_{n,m} full-space operator (eq 18). Size 2^(n+m).
    D^1 = W^H_{2^n} ⊗ W^H_{2^m}
    D^j = embed(T^j_{n,m})  for j >= 2

    Parameters
    ----------
    j    : level index, j >= 1
    n, m : row/column qubit counts
    """
    if j == 1:
        return np.kron(W_haar_1d(n), W_haar_1d(m))
    return _embed(T_core(j, n, m), n, m)


def D_gate(j: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for D^j_{n,m}.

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
    L^j_{n,m} full-space operator (eq 18). Size 2^(n+m).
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
    Q_i(2^n, 2^m) from eq 17: D^i . D^{i-1} . ... . D^1  (D^1 applied first).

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
    Q'_i(2^n, 2^m) from eq 17: L^i . L^{i-1} . ... . L^1  (L^1 applied first).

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
    PennyLane gate for Q_i.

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


def W2D_haar(i: int, n: int, m: int) -> np.ndarray:
    """
    Full i-level 2D-HQWT matrix (Theorem 1, eq 22).
    W^i_{2D} = Q'_i(2^n, 2^m) . Q_i(2^n, 2^m)

    Parameters
    ----------
    i    : number of decomposition levels
    n, m : row/column qubit counts; image is 2^n x 2^m pixels
    """
    return Q_i_prime(i, n, m) @ Q_i(i, n, m)


def W2D_haar_gate(i: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for the full i-level 2D-HQWT.

    Parameters
    ----------
    i, n, m : see W2D_haar
    wires   : list of n+m wire labels
    inverse : apply inverse transform if True
    """
    U = W2D_haar(i, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))
