import numpy as np
import pennylane as qml
from typing import List

def gamma_2n(wires: List[int]):
    n = len(wires)
    for i in range(n // 2):
        qml.SWAP(wires=[wires[i], wires[n - 1 - i]])

def gamma_2n_inverse(wires: List[int]):
    n = len(wires)
    for i in range(n // 2):
        qml.SWAP(wires=[wires[i], wires[n - 1 - i]])

def P_2n_minus_1_2(wires: List[int]):
    n = len(wires)
    if n == 1:
        return
    
    gamma_2n(wires[:-1])
    gamma_2n(wires)

def P_2_2n_minus_1(wires: List[int]):
    n = len(wires)
    if n == 1:
        return
    
    gamma_2n(wires)
    gamma_2n(wires[:-1])

def W_2n_haar(wires: List[int]):
    n = len(wires)
    if n == 1:
        qml.Hadamard(wires=wires[0])
        return
    
    qml.Hadamard(wires=wires[-1])
    P_2n_minus_1_2(wires)

def W_2n_haar_inverse(wires: List[int]):
    n = len(wires)
    if n == 1:
        qml.Hadamard(wires=wires[0])
        return
    
    P_2_2n_minus_1(wires)
    qml.Hadamard(wires=wires[-1])

def R_2n_k_haar(wires: List[int], k: int):
    n = len(wires)
    
    if k < 1 or k > n:
        raise ValueError(f"Level k must be between 1 and {n}")
    
    if k == 1:
        W_2n_haar(wires)
        return
    
    if k == n - 1:
        for i in range(n):
            qml.Hadamard(wires=wires[i])
        return
    
    qml.Hadamard(wires=wires[-1])
    
    R_2n_k_haar(wires[:-1], k - 1)
    
    P_2n_minus_1_2(wires)

def R_2n_k_haar_inverse(wires: List[int], k: int):
    n = len(wires)
    
    if k < 1 or k > n:
        raise ValueError(f"Level k must be between 1 and {n}")
    
    if k == 1:
        W_2n_haar_inverse(wires)
        return
    
    if k == n - 1:
        for i in range(n):
            qml.Hadamard(wires=wires[i])
        return
    
    P_2_2n_minus_1(wires)
    
    R_2n_k_haar_inverse(wires[:-1], k - 1)
    
    qml.Hadamard(wires=wires[-1])

def multi_level_haar_qwt(wires: List[int], level: int):
    R_2n_k_haar(wires, level)

def multi_level_haar_inverse_qwt(wires: List[int], level: int):
    R_2n_k_haar_inverse(wires, level)

def packet_haar_qwt(wires: List[int], level: int):
    n = len(wires)
    if level < 1 or level > n:
        raise ValueError(f"Level must be between 1 and {n}")
    
    for current_level in range(1, level + 1):
        block_size = n - current_level + 1
        num_blocks = 2 ** (current_level - 1)
        
        for block_idx in range(num_blocks):
            start = block_idx * block_size
            end = start + block_size
            if end <= n:
                block_wires = wires[start:end]
                W_2n_haar(block_wires)

def packet_haar_inverse_qwt(wires: List[int], level: int):
    n = len(wires)
    if level < 1 or level > n:
        raise ValueError(f"Level must be between 1 and {n}")
    
    for current_level in range(level, 0, -1):
        block_size = n - current_level + 1
        num_blocks = 2 ** (current_level - 1)
        
        for block_idx in range(num_blocks - 1, -1, -1):
            start = block_idx * block_size
            end = start + block_size
            if end <= n:
                block_wires = wires[start:end]
                W_2n_haar_inverse(block_wires)

def P_2m_minus_1_2n(m_wires: List[int], n_wires: List[int]):
    m = len(m_wires)
    n = len(n_wires)
    all_wires = m_wires + n_wires
    total = m + n
    
    if total == 1:
        return
    if total == 2:
        qml.SWAP(wires=[all_wires[0], all_wires[1]])
        return
    
    P_2_2n_minus_1(n_wires)
    if m > 1:
        P_2m_minus_1_2n(m_wires[:-1], [m_wires[-1]] + n_wires)

def P_2n_2m_minus_1(n_wires: List[int], m_wires: List[int]):
    n = len(n_wires)
    m = len(m_wires)
    all_wires = n_wires + m_wires
    total = n + m
    
    if total == 1:
        return
    if total == 2:
        qml.SWAP(wires=[all_wires[0], all_wires[1]])
        return
    
    if m > 1:
        P_2n_2m_minus_1([n_wires[0]] + m_wires[:-1], [m_wires[-1]])
    P_2n_minus_1_2(n_wires)

def haar_qwt_2d_separable(row_wires: List[int], col_wires: List[int], level: int):
    multi_level_haar_qwt(row_wires, min(level, len(row_wires)))
    multi_level_haar_qwt(col_wires, min(level, len(col_wires)))

def haar_inverse_qwt_2d_separable(row_wires: List[int], col_wires: List[int], level: int):
    multi_level_haar_inverse_qwt(col_wires, min(level, len(col_wires)))
    multi_level_haar_inverse_qwt(row_wires, min(level, len(row_wires)))

def haar_qwt_2d_tensor(m_wires: List[int], n_wires: List[int]):
    m = len(m_wires)
    n = len(n_wires)
    all_wires = m_wires + n_wires
    
    for wire in all_wires:
        qml.Hadamard(wires=wire)
    
    P_2m_minus_1_2n(m_wires, n_wires)

def haar_inverse_qwt_2d_tensor(m_wires: List[int], n_wires: List[int]):
    m = len(m_wires)
    n = len(n_wires)
    all_wires = m_wires + n_wires
    
    P_2n_2m_minus_1(n_wires, m_wires)
    
    for wire in all_wires:
        qml.Hadamard(wires=wire)

def haar_packet_qwt_2d(m_wires: List[int], n_wires: List[int], level: int):
    packet_haar_qwt(m_wires, min(level, len(m_wires)))
    packet_haar_qwt(n_wires, min(level, len(n_wires)))

def haar_packet_inverse_qwt_2d(m_wires: List[int], n_wires: List[int], level: int):
    packet_haar_inverse_qwt(n_wires, min(level, len(n_wires)))
    packet_haar_inverse_qwt(m_wires, min(level, len(m_wires)))

if __name__ == "__main__":
    n_qubits = 8
    m_qubits = 4
    n_qubits_col = 4
    level = 3
    
    dev = qml.device('default.qubit', wires=n_qubits)
    
    @qml.qnode(dev)
    def test_1d_haar():
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
        
        wires = list(range(n_qubits))
        multi_level_haar_qwt(wires, level)
        
        return qml.state()
    
    dev_2d = qml.device('default.qubit', wires=m_qubits + n_qubits_col)
    
    @qml.qnode(dev_2d)
    def test_2d_separable():
        for i in range(m_qubits + n_qubits_col):
            qml.Hadamard(wires=i)
        
        row_wires = list(range(m_qubits))
        col_wires = list(range(m_qubits, m_qubits + n_qubits_col))
        
        haar_qwt_2d_separable(row_wires, col_wires, level)
        
        return qml.state()
    
    @qml.qnode(dev_2d)
    def test_2d_tensor():
        for i in range(m_qubits + n_qubits_col):
            qml.Hadamard(wires=i)
        
        row_wires = list(range(m_qubits))
        col_wires = list(range(m_qubits, m_qubits + n_qubits_col))
        
        haar_qwt_2d_tensor(row_wires, col_wires)
        
        return qml.state()
    
    print("Li et al. (2018) Haar QWPT - TRULY FINAL CORRECTED")
    print("Eq 24: Γ_{2^n}|j_n...j_1⟩ = |j_1...j_n⟩ (FULL REVERSAL)")
    print("Eq 28: P_{2^{n-1},2} = Γ_{2^n}(Γ_{2^{n-1}} ⊗ I_2)")
    print("Eq 37: R_{2^n}^k = P_{2^{n-1},2}(R_{2^{n-1}}^{k-1} ⊗ I_2)(I_{2^{n-1}} ⊗ H)")
    print("GAMMA NOW CORRECTLY REVERSES ALL QUBITS!")
