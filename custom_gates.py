import torch
import pennylane as qml

def encode_matrix(matrix):
    norm = torch.linalg.norm(torch.tensor(matrix))
    if norm > 0:
        matrix = matrix / norm
    theta = matrix.flatten()
    return theta.to(torch.complex64), norm

def decode_matrix(circuit_fn, m, n, norm):
    statevector = circuit_fn()
    matrix = torch.reshape(statevector, (2**m, 2**n)).real
    return matrix * norm


def P(wires):
    for i in range(len(wires) - 1):
        qml.SWAP(wires=[wires[i], wires[i + 1]])

def D_p(wires):
    n = len(wires)

    qml.PauliX(wires=wires[0])
    for i in range(1, n):
        ctrl_wires = wires[:i]
        target_wire = wires[i]
        qml.ctrl(qml.PauliX, control=ctrl_wires)(wires=target_wire)

    theta_s0 = 2 * torch.pi / 3
    matrix_s0 = torch.stack([
        torch.stack([torch.sin(theta_s0),  torch.cos(theta_s0)]),
        torch.stack([torch.cos(theta_s0), -torch.sin(theta_s0)])
    ], dim=0).to(dtype=torch.complex64)

    qml.QubitUnitary(matrix_s0, wires=wires[0])

    for i in range(n - 1, 0, -1):
        ctrl_wires = wires[:i]
        target_wire = wires[i]
        qml.ctrl(qml.PauliX, control=ctrl_wires)(wires=target_wire)

    qml.PauliX(wires=wires[0])

    theta_s1 = 5 * torch.pi / 12
    matrix_s1 = torch.stack([
        torch.stack([-torch.sin(theta_s1), torch.cos(theta_s1)]),
        torch.stack([ torch.cos(theta_s1), torch.sin(theta_s1)])
    ], dim=0).to(dtype=torch.complex64)

    qml.QubitUnitary(matrix_s1, wires=wires[0])

def F(wires):
    D_p(wires)
    P(wires)

def T(m, n, j, wires):
    P_wires = wires[m : m + n - j + 2]
    control = [m+n-j+1, m-j+1]
    F1_targets = wires[0 : m - j + 1]
    F2_targets = wires[m : m + n - j + 1]
    P(P_wires)
    def double_controlled_F(target_wires):
        ctrl1 = control[0]
        ctrl2 = control[1]
        ctrl_f = qml.ctrl(F, control=[ctrl2])
        double_ctrl_f = qml.ctrl(ctrl_f, control=[ctrl1])
        double_ctrl_f(target_wires)
    double_controlled_F(F1_targets)
    double_controlled_F(F2_targets)

def R(m, n, j, wires):
    P_wires = wires[m : m + n - j + 2]
    qml.adjoint(P)(P_wires)

def D(m, n, j, wires):
    if j < 2:
        F(wires[:m])
        F(wires[m:])
    else:
        num_controls = 2*j - 4
        control_1 = wires[m-j+2 : m]
        control_2 = wires[m+n-j+2 : m+n]
        control_wires = list(control_1) + list(control_2)
        target_1 = wires[0 : m-j+2]
        target_2 = wires[m : m+n-j+2]
        target_wires = list(target_1) + list(target_2)
        def controlled_T():
            T(m, n, j, wires)
        ctrl_gate = controlled_T
        for cw in reversed(control_wires):
            ctrl_gate = qml.ctrl(ctrl_gate, control=cw)
        ctrl_gate()

def L(m, n, j, wires):
    control_1 = wires[m - j + 2 : m]
    control_2 = wires[m + n - j + 2 : m + n]
    control_wires = list(control_1) + list(control_2)
    target_1 = wires[0 : m - j + 2]
    target_2 = wires[m : m + n - j + 2]
    target_wires = list(target_1) + list(target_2)
    def controlled_R():
        R(m, n, j, wires)
    ctrl_gate = controlled_R
    for cw in reversed(control_wires):
        ctrl_gate = qml.ctrl(ctrl_gate, control=cw)
    ctrl_gate()

def QWT(m, n, i, wires):
    if n==0:
        F(wires)
    else:
        D(m, n, 1, wires)
        T(m, n, 2, wires)
        for j in range(3, i + 1):
            D(m, n, j, wires)
        for k in range(i, 2, -1):
            L(m, n, k, wires)
        R(m, n, 2, wires)

def QFCL(m, n, params, wires):
    num_qubits = m + n
    for i in range(num_qubits - 1):
        qml.CNOT(wires=[wires[i], wires[i + 1]])
    for j in range(num_qubits):
        qml.RY(params[j], wires=wires[j])
    for i in range(num_qubits - 1):
        qml.CNOT(wires=[wires[i], wires[i + 1]])
    for j in range(num_qubits):
        qml.RY(params[j + num_qubits], wires=wires[j])
    for i in range(num_qubits - 1):
        qml.CNOT(wires=[wires[i], wires[i + 1]])
    for j in range(num_qubits):
        qml.RY(params[j + 2 * num_qubits], wires=wires[j])

def custom_qft(wires):
    n = len(wires)
    for i in range(n):
        qml.Hadamard(wires=wires[i])
        for j in range(i + 1, n):
            angle = torch.pi / (2 ** (j - i))
            qml.ControlledPhaseShift(angle, wires=[wires[j], wires[i]])
    for i in range(n // 2):
        qml.SWAP(wires=[wires[i], wires[n - i - 1]])

def custom_inverse_qft(wires):
    n = len(wires)
    for i in range(n // 2):
        qml.SWAP(wires=[wires[i], wires[n - i - 1]])
    for i in reversed(range(n)):
        for j in reversed(range(i + 1, n)):
            angle = -torch.pi / (2 ** (j - i))
            qml.ControlledPhaseShift(angle, wires=[wires[j], wires[i]])
        qml.Hadamard(wires=wires[i])

def QCNN(m, n, params, wires):
    num_qubits = m + n
    custom_qft(wires)
    for i in range(num_qubits):
        qml.RY(params[i], wires=wires[i])
    for i in range(num_qubits - 1):
        qml.CNOT(wires=[wires[i], wires[i + 1]])
    for i in range(num_qubits):
        qml.RY(params[i + num_qubits], wires=wires[i])
    custom_inverse_qft(wires)

def fourier_filter_layer_2d(omega_2d, wires, m, n):
    row_wires = wires[:m]
    col_wires = wires[m:]
    for i in range(m):
        qml.RZ(omega_2d[i].sum(), wires=row_wires[i])
    for j in range(n):
        qml.RZ(omega_2d[:, j].sum(), wires=col_wires[j])

def quantum_fourier_convolution(omega, wires, m, n):
    qml.QFT(wires=wires)
    fourier_filter_layer_2d(omega, wires, m, n)
    qml.adjoint(qml.QFT)(wires=wires)