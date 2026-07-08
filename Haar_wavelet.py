import numpy as np
import pennylane as qml
from typing import List, Tuple, Optional

# Haar is Daubechies order 2
def get_haar_filters() -> Tuple[np.ndarray, float]:
    h = np.array([1/np.sqrt(2), 1/np.sqrt(2)])
    assert np.abs(np.sum(h) - np.sqrt(2)) < 1e-10, "Filter must sum to √2"
    assert np.abs(np.sum(h**2) - 1.0) < 1e-10, "Filter must have unit norm"
    h_sum = np.sum(np.abs(h))
    return h, h_sum

def get_g_filter(h: np.ndarray) -> np.ndarray:
    M = len(h)
    g = np.array([(-1)**ell * h[M-1-ell] for ell in range(M)])
    return g

def qft(wires: List[int]):
    n = len(wires)
    for j in range(n):
        qml.Hadamard(wires=wires[j])
        for k in range(j+1, n):
            angle = 2 * np.pi / (2**(k-j+1))
            qml.ctrl(qml.RZ(angle, wires=wires[k]), control=wires[j])

def qft_inverse(wires: List[int]):
    qml.adjoint(qft)(wires)

def quantum_add_constant(wires: List[int], const: int):
    n = len(wires)
    N = 2**n
    const = const % N
    qft(wires)
    for j in range(n):
        angle = 2 * np.pi * const / (2**(n - j))
        qml.RZ(angle, wires=wires[j])
    qft_inverse(wires)

def quantum_subtract_constant(wires: List[int], const: int):
    n = len(wires)
    N = 2**n
    quantum_add_constant(wires, (N - const) % N)

def maj(c, a, b):
    qml.CNOT(wires=[a, b])
    qml.CNOT(wires=[c, b])
    qml.Toffoli(wires=[a, b, c])

def uma(c, a, b):
    qml.Toffoli(wires=[a, b, c])
    qml.CNOT(wires=[c, b])
    qml.CNOT(wires=[a, b])

def quantum_add(control_wires: List[int], target_wires: List[int], ancilla: int):
    m = len(control_wires)
    n = len(target_wires)
    if m > n:
        raise ValueError("Control register too large for target.")
    # For Haar, m=1, simplified
    for i in range(n):
        if i < m:
            a = control_wires[i]
            maj(ancilla if i==0 else target_wires[i-1], a, target_wires[i])
    qml.CNOT(wires=[target_wires[n-1], ancilla])  # Overflow if needed, but for small, adjust
    for i in range(n-1, -1, -1):
        if i < m:
            a = control_wires[i]
            uma(ancilla if i==0 else target_wires[i-1], a, target_wires[i])

def quantum_subtract(control_wires: List[int], target_wires: List[int], ancilla: int):
    qml.adjoint(quantum_add)(control_wires, target_wires, ancilla)

def perfect_shuffle(wires: List[int]):
    n = len(wires)
    for i in range(n-1):
        qml.SWAP(wires=[wires[i], wires[i+1]])

def compute_parity(parity_qubit: int, ell_lsb: int, j_lsb: int):
    qml.CNOT(wires=[ell_lsb, parity_qubit])
    qml.CNOT(wires=[j_lsb, parity_qubit])

def erase_parity(parity_qubit: int, j_msb: int):
    qml.CNOT(wires=[j_msb, parity_qubit])

def linprep(ancilla_wires: List[int], h: np.ndarray):
    # For Haar, M=2, m=1, simple preparation
    M = len(h)
    m = len(ancilla_wires)
    assert m == 1 and M == 2, "Haar specific"
    rotation_angles = compute_rotation_angles(h)
    qml.PauliX(wires=ancilla_wires[-1])
    for k, angle in enumerate(rotation_angles):
        apply_parallel_rotation(ancilla_wires, angle)

def compute_rotation_angles(h: np.ndarray) -> List[float]:
    # For Haar
    M = len(h)
    assert M == 2
    K = M // 2
    angles = []
    v = h.copy()
    for k in range(K-1, -1, -1):
        pairs = v.reshape(-1, 2)
        sum0 = pairs[:,0].sum()
        sum1 = pairs[:,1].sum()
        angle = np.arctan2(sum1, sum0)
        angles.append(angle)
        cos = np.cos(angle)
        sin = np.sin(angle)
        new0 = cos * pairs[:,0] + sin * pairs[:,1]
        new1 = -sin * pairs[:,0] + cos * pairs[:,1]
        v = new0.copy()  # Since pairs[:,1] not used further
    return list(reversed(angles))

def apply_parallel_rotation(wires: List[int], angle: float):
    # For m=1, simple rotation
    qml.RY(2 * angle, wires=wires[0])  # Adjusted for Haar

def increment_gate(wires: List[int]):
    quantum_add_constant(wires, 1)

def decrement_gate(wires: List[int]):
    quantum_subtract_constant(wires, 1)

def prep(ancilla_wires: List[int], h: np.ndarray, extra_ancilla: int):
    # For Haar, uniform superposition + phase
    M = len(h)
    m = len(ancilla_wires)
    assert m == 1 and M == 2
    qml.Hadamard(wires=ancilla_wires[0])
    h_sum = np.sum(np.abs(h))
    theta_list = []
    for ell in range(M):
        cos_theta = np.sqrt(np.abs(h[ell]) / h_sum)
        theta = np.arccos(cos_theta)
        if h[ell] < 0:
            theta = -theta
        theta_list.append(2 * theta)
    # Since m=1, simple controlled RY
    qml.RY(theta_list[0], wires=extra_ancilla)
    qml.ctrl(qml.RY(theta_list[1] - theta_list[0], wires=extra_ancilla), control=ancilla_wires[0])
    return 1/np.sqrt(M)

def unprep(ancilla_wires: List[int], h: np.ndarray):
    qml.adjoint(lambda: prep(ancilla_wires, h, None))()

def select(parity_qubit: int, ancilla_wires: List[int], system_wires: List[int], add_ancilla: int):
    m = len(ancilla_wires)
    n = len(system_wires)
    qml.PauliX(wires=ancilla_wires[0])
    qml.ctrl(qml.PauliZ(wires=system_wires[-1]), control=ancilla_wires[0])
    qml.PauliX(wires=ancilla_wires[0])
    compute_parity(parity_qubit, ancilla_wires[0], system_wires[0])
    qml.PauliX(wires=parity_qubit)
    qml.ctrl(quantum_subtract, control=parity_qubit)(ancilla_wires, system_wires, add_ancilla)
    qml.PauliX(wires=parity_qubit)
    qml.ctrl(quantum_add, control=parity_qubit)(ancilla_wires, system_wires, add_ancilla)
    perfect_shuffle(system_wires)
    erase_parity(parity_qubit, system_wires[-1])

def ushift(system_wires: List[int], K: int):
    quantum_add_constant(system_wires, K - 1)

def controlled_ushift(control: int, system_wires: List[int], K: int, add_ancillae: List[int]):
    qml.ctrl(ushift, control=control)(system_wires, K)

def single_level_qwt(system_wires: List[int], use_linear_prep: bool = True):
    n = len(system_wires)
    M = 2  # Haar
    K = 1
    m = 1  # ceil(log2(2))
    h, h_sum = get_haar_filters()
    ancilla_reg = [n]  # Single ancilla for m=1
    parity_qubit = n + 1
    amp_amp_qubit = n + 2
    add_ancilla = n + 3
    all_ancillae = ancilla_reg + [parity_qubit, amp_amp_qubit, add_ancilla]
    sin_alpha = 1 / np.sqrt(M)
    t = int(np.floor(0.5 * (np.pi / (2 * np.arcsin(sin_alpha)) - 1)))
    target_amplitude = np.sin(np.pi / (2 * (2*t + 1)))
    theta = np.arccos(target_amplitude / sin_alpha) if sin_alpha > target_amplitude else 0
    qml.RY(2 * theta, wires=amp_amp_qubit)  # Simplified unitary for single qubit
    def pqwt():
        if use_linear_prep:
            linprep(ancilla_reg, h)
            qml.Hadamard(wires=ancilla_reg[0])
        else:
            prep(ancilla_reg, h, amp_amp_qubit)
        select(parity_qubit, ancilla_reg, system_wires, add_ancilla)
        if use_linear_prep:
            qml.Hadamard(wires=ancilla_reg[0])
            qml.adjoint(linprep)(ancilla_reg, h)
        else:
            unprep(ancilla_reg, h)
        controlled_ushift(ancilla_reg[0], system_wires, K, [add_ancilla])
    pqwt()
    reflection_wires = ancilla_reg + [amp_amp_qubit]
    def reflect_zero():
        for wire in reflection_wires:
            qml.PauliX(wires=wire)
        qml.ctrl(qml.PauliZ(wires=reflection_wires[-1]), control=reflection_wires[:-1])
        for wire in reflection_wires:
            qml.PauliX(wires=wire)
    def amp_amp_operator():
        reflect_zero()
        qml.adjoint(pqwt)()
        qml.adjoint(qml.RY(2 * theta, wires=amp_amp_qubit))()
        reflect_zero()
        qml.RY(2 * theta, wires=amp_amp_qubit)
        pqwt()
        qml.GlobalPhase(-np.pi)
    for _ in range(t):
        amp_amp_operator()
    return len(all_ancillae)

def multi_level_qwt(system_wires: List[int], level: int):
    n = len(system_wires)
    d = level
    assert d <= n, f"Level {d} cannot exceed n={n}"
    control_wires = system_wires[n-d+1:n]
    for wire in control_wires:
        qml.PauliX(wires=wire)
    single_level_qwt(system_wires)
    if d >= 2:
        control = system_wires[n-1]
        target_wires = system_wires[:n-1]
        qml.ctrl(single_level_qwt, control=control)(target_wires)
    for s in range(3, d+1):
        controls = system_wires[n-s+1:n]
        targets = system_wires[:n-s+1]
        multi_controlled_qwt(controls, targets)
    for wire in control_wires:
        qml.PauliX(wires=wire)

def multi_controlled_qwt(control_wires: List[int], target_wires: List[int]):
    r = len(control_wires)
    n = len(target_wires)
    n_total = r + n
    toffoli_ancilla = n_total
    multi_bit_toffoli(control_wires, toffoli_ancilla)
    qml.ctrl(single_level_qwt, control=toffoli_ancilla)(target_wires)
    qml.adjoint(multi_bit_toffoli)(control_wires, toffoli_ancilla)

def multi_bit_toffoli(control_wires: List[int], target: int):
    m = len(control_wires)
    if m == 1:
        qml.CNOT(wires=[control_wires[0], target])
    elif m == 2:
        qml.Toffoli(wires=control_wires + [target])
    else:
        ancillae = list(range(target+1, target+1+m-2))
        qml.Toffoli(wires=[control_wires[0], control_wires[1], ancillae[0]])
        for i in range(1, m-2):
            qml.Toffoli(wires=[control_wires[i+1], ancillae[i-1], ancillae[i]])
        qml.Toffoli(wires=[control_wires[m-1], ancillae[m-3], target])
        for i in range(m-3, 0, -1):
            qml.Toffoli(wires=[control_wires[i+1], ancillae[i-1], ancillae[i]])
        qml.Toffoli(wires=[control_wires[0], control_wires[1], ancillae[0]])

def packet_qwt(system_wires: List[int], level: int):
    n = len(system_wires)
    d = level
    assert d <= n, f"Level {d} cannot exceed n={n}"
    single_level_qwt(system_wires)
    for s in range(2, d+1):
        n_target = n - s + 1
        n_groups = 2**(s-1)
        for g in range(n_groups):
            start_idx = g * n_target
            if start_idx + n_target <= n:
                group_wires = system_wires[start_idx:start_idx + n_target]
                single_level_qwt(group_wires)

def qwt_2d(image_wires: List[int], m_qubits: int, n_qubits: int, level: int, packet: bool = False):
    assert len(image_wires) == m_qubits + n_qubits
    row_wires = image_wires[:m_qubits]
    col_wires = image_wires[m_qubits:]
    qwt_func = packet_qwt if packet else multi_level_qwt
    qwt_func(row_wires, min(level, m_qubits))
    qwt_func(col_wires, min(level, n_qubits))

def verify_wavelet_normalization(h: np.ndarray) -> bool:
    M = len(h)
    sum_check = np.abs(np.sum(h) - np.sqrt(2)) < 1e-10
    norm_check = np.abs(np.sum(h**2) - 1.0) < 1e-10
    return sum_check and norm_check

if __name__ == "__main__":
    n_qubits = 8
    transform_level = 2
    dev = qml.device('default.qubit', wires=n_qubits + 4)  # Reduced ancilla for Haar
    @qml.qnode(dev)
    def example_circuit():
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
        system_wires = list(range(n_qubits))
        multi_level_qwt(system_wires, transform_level)
        return qml.state()
    print("Haar QWT implementation according to the 2024 paper (specialized for order=2).")
