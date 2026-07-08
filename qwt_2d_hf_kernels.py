"""
2-D HQWT and 2-D D4QWT — H^i / F^i kernel recursion
======================================================
IEEE #9337176 — Li et al., "Multilevel 2-D Quantum Wavelet Transforms"

This file implements the compact recursive kernel formulation (eq 32, 34, 35)
as an alternative to the D/L/Q operator-stack formulation in the other files.
Both formulations produce valid unitary 2-D wavelet transforms; they differ in
circuit structure and in which subbands the permutation operator R^2 is applied.

Gate hierarchy
--------------
Dh_matrix(j, n, m)    Dh^j_{n,m}, eq above eq 32  — Haar level-j block
Df_matrix(j, n, m)    Df^j_{n,m}  — D4 variant of Dh
Q_fH(i, n, m)         Q^i_{fH} = Dh^i . ... . Dh^1
Q_fD(i, n, m)         Q^i_{fD} = Df^i . ... . Df^1
Q_prime_i(i, n, m)    Q'_i reconstruction operator
H_matrix(i, n, m)     H^i_{n,m}, eq 32  — full i-level 2D-HQWT kernel
F_matrix(i, n, m)     F^i_{n,m}         — full i-level 2D-D4QWT kernel

Usage
-----
    from qwt_2d_hf_kernels import H_matrix, F_matrix, H_gate, F_gate
    import pennylane as qml

    M_haar = H_matrix(i=2, n=3, m=3)     # 64x64 unitary
    M_d4   = F_matrix(i=2, n=3, m=3)

    dev = qml.device("default.qubit", wires=6)

    @qml.qnode(dev)
    def circuit():
        qml.AmplitudeEmbedding(image_vec, wires=range(6), normalize=True)
        H_gate(i=2, n=3, m=3, wires=range(6))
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
_H   = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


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


def _R2(n: int, m: int) -> np.ndarray:
    P1 = _P(2**n,       2**(m - 1))
    P2 = _P(2**(n - 1), 2**m)
    return _embed(np.kron(_I(1), P1) @ np.kron(_I(1), P2), n, m)


def Dh_matrix(j: int, n: int, m: int, W_fn=None) -> np.ndarray:
    """
    Dh^j_{n,m}: level-j block for the HQWT kernel recursion (eq above eq 32).
    Dh^1 = W^H_{2^n} ⊗ W^H_{2^m}
    Dh^2 = embed(Dh^1_{n-1,m-1}) . (I_2 ⊗ P_{2^(n-1),2} ⊗ I_{2^(m-1)})
    Dh^j = embed(Dh^{j-1}_{n-1,m-1})  for j >= 3

    Parameters
    ----------
    j    : level index, j >= 1
    n, m : row/column qubit counts of the full image register
    W_fn : 1-D wavelet callable W_fn(k) -> (2^k, 2^k) matrix;
           defaults to W_haar_1d; pass W_d4_1d for D4
    """
    if W_fn is None:
        W_fn = W_haar_1d
    if j == 1:
        return np.kron(W_fn(n), W_fn(m))
    if j == 2:
        inner = np.kron(W_fn(n - 1), W_fn(m - 1))
        perm  = np.kron(np.kron(_I(1), _P(2**(n - 1), 2)), _I(m - 1))
        return _embed(inner, n, m) @ perm
    return _embed(Dh_matrix(j - 1, n - 1, m - 1, W_fn), n, m)


def Df_matrix(j: int, n: int, m: int) -> np.ndarray:
    """
    Df^j_{n,m}: D4 variant of Dh^j (identical structure, D4 kernel).

    Parameters
    ----------
    j    : level index, j >= 1
    n, m : row/column qubit counts
    """
    return Dh_matrix(j, n, m, W_fn=W_d4_1d)


def Dh_gate(j: int, n: int, m: int, wires, W_fn=None, inverse: bool = False):
    """
    PennyLane gate for Dh^j_{n,m}.

    Parameters
    ----------
    j, n, m : see Dh_matrix
    wires   : list of n+m wire labels
    W_fn    : 1-D wavelet callable; defaults to W_haar_1d
    inverse : apply Dh† if True
    """
    U = Dh_matrix(j, n, m, W_fn)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def Df_gate(j: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for Df^j_{n,m} (D4 kernel).

    Parameters
    ----------
    j, n, m : see Df_matrix
    wires   : list of n+m wire labels
    inverse : apply Df† if True
    """
    U = Df_matrix(j, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def Q_fH(i: int, n: int, m: int, W_fn=None) -> np.ndarray:
    """
    Q^i_{fH}(2^n, 2^m): forward HQWT stack = Dh^i . ... . Dh^1  (Dh^1 applied first).

    Parameters
    ----------
    i    : number of levels
    n, m : row/column qubit counts
    W_fn : 1-D wavelet callable; defaults to W_haar_1d
    """
    if W_fn is None:
        W_fn = W_haar_1d
    N = 2**(n + m)
    Q = np.eye(N, dtype=complex)
    for j in range(1, i + 1):
        Q = Dh_matrix(j, n, m, W_fn) @ Q
    return Q


def Q_fD(i: int, n: int, m: int) -> np.ndarray:
    """
    Q^i_{fD}(2^n, 2^m): forward D4QWT stack = Df^i . ... . Df^1.

    Parameters
    ----------
    i    : number of levels
    n, m : row/column qubit counts
    """
    return Q_fH(i, n, m, W_fn=W_d4_1d)


def Q_fH_gate(i: int, n: int, m: int, wires, W_fn=None, inverse: bool = False):
    """
    PennyLane gate for Q^i_{fH}.

    Parameters
    ----------
    i, n, m : see Q_fH
    wires   : list of n+m wire labels
    W_fn    : 1-D wavelet callable; defaults to W_haar_1d
    inverse : apply (Q^i_{fH})† if True
    """
    U = Q_fH(i, n, m, W_fn)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def Q_fD_gate(i: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for Q^i_{fD}.

    Parameters
    ----------
    i, n, m : see Q_fD
    wires   : list of n+m wire labels
    inverse : apply (Q^i_{fD})† if True
    """
    U = Q_fD(i, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def Q_prime_i(i: int, n: int, m: int) -> np.ndarray:
    """
    Q'_i(2^n, 2^m): reconstruction operator.
    Q'_1 = I
    Q'_i = R^2_{n,m} . embed(Q'^{i-1}_{n-1,m-1})

    Parameters
    ----------
    i    : number of levels
    n, m : row/column qubit counts
    """
    N = 2**(n + m)
    if i == 1:
        return np.eye(N, dtype=complex)
    return _R2(n, m) @ _embed(Q_prime_i(i - 1, n - 1, m - 1), n, m)


def Q_prime_gate(i: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for Q'_i.

    Parameters
    ----------
    i, n, m : see Q_prime_i
    wires   : list of n+m wire labels
    inverse : apply (Q'_i)† if True
    """
    U = Q_prime_i(i, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def H_matrix(i: int, n: int, m: int, W_fn=None) -> np.ndarray:
    """
    H^i_{n,m}: full i-level 2D-HQWT kernel (eq 32).
    H^1 = W^H_{2^n} ⊗ W^H_{2^m}                                       (eq 35)
    H^i = R^2_{n,m} . embed(H^{i-1}_{n-1,m-1})
          . (I_2 ⊗ P_{2^(n-1),2} ⊗ I_{2^(m-1)})
          . (W^H_{2^n} ⊗ W^H_{2^m})

    Parameters
    ----------
    i    : number of decomposition levels
    n, m : row/column qubit counts; image is 2^n x 2^m pixels
    W_fn : 1-D wavelet callable; defaults to W_haar_1d
    """
    if W_fn is None:
        W_fn = W_haar_1d
    if i == 1:
        return np.kron(W_fn(n), W_fn(m))
    H_prev = H_matrix(i - 1, n - 1, m - 1, W_fn)
    perm   = np.kron(np.kron(_I(1), _P(2**(n - 1), 2)), _I(m - 1))
    WW     = np.kron(W_fn(n), W_fn(m))
    return _R2(n, m) @ _embed(H_prev, n, m) @ perm @ WW


def H_gate(i: int, n: int, m: int, wires, W_fn=None, inverse: bool = False):
    """
    PennyLane gate for H^i_{n,m} (2D-HQWT kernel, eq 32).

    Parameters
    ----------
    i, n, m : see H_matrix
    wires   : list of n+m wire labels
    W_fn    : 1-D wavelet callable; defaults to W_haar_1d
    inverse : apply inverse transform if True
    """
    U = H_matrix(i, n, m, W_fn)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))


def F_matrix(i: int, n: int, m: int) -> np.ndarray:
    """
    F^i_{n,m}: full i-level 2D-D4QWT kernel (eq 32 with D4 kernel).
    F^1 = F_{2^n} ⊗ F_{2^m}                                            (eq 35 analogue)
    F^i = R^2_{n,m} . embed(F^{i-1}_{n-1,m-1})
          . (I_2 ⊗ P_{2^(n-1),2} ⊗ I_{2^(m-1)})
          . (F_{2^n} ⊗ F_{2^m})

    Parameters
    ----------
    i    : number of decomposition levels
    n, m : row/column qubit counts; image is 2^n x 2^m pixels
    """
    return H_matrix(i, n, m, W_fn=W_d4_1d)


def F_gate(i: int, n: int, m: int, wires, inverse: bool = False):
    """
    PennyLane gate for F^i_{n,m} (2D-D4QWT kernel).

    Parameters
    ----------
    i, n, m : see F_matrix
    wires   : list of n+m wire labels
    inverse : apply inverse transform if True
    """
    U = F_matrix(i, n, m)
    qml.QubitUnitary(U.conj().T if inverse else U, wires=list(wires))
