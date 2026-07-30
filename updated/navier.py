import numpy as np
import jax
import jax.numpy as jnp
import pennylane as qml
from functools import lru_cache, partial
from typing import List, Tuple, Dict
import scipy.ndimage
import time
import warnings
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from IPython.display import Image, display

# --- Global JAX and Device Configurations ---
warnings.filterwarnings("ignore")
jax.config.update("jax_enable_x64", True)

# Set the default JAX device to GPU
try:
    jax.config.update('jax_platform_name', 'gpu')
    print("[Device Checked] JAX successfully targeted GPU device.")
except Exception as e:
    print(f"[Warning] GPU initialization failed: {e}. Falling back to CPU.")

_DEV_CACHE: dict = {}

def _dev(n_wires: int):
    if n_wires not in _DEV_CACHE:
        _DEV_CACHE[n_wires] = qml.device("default.qubit", wires=n_wires)
    return _DEV_CACHE[n_wires]


# --- Unary Basis Mapping Utilities ---
def _unary_encode(vec: np.ndarray) -> Tuple[np.ndarray, float]:
    x = np.asarray(vec, dtype=float).flatten()
    N = len(x)
    norm = float(np.linalg.norm(x))
    if norm < 1e-14:
        u = np.zeros(N); u[0] = 1.0; norm = 0.0
    else:
        u = x / norm
    state = np.zeros(2 ** N, dtype=complex)
    for i, v in enumerate(u):
        state[1 << (N - 1 - i)] = v
    return state, norm


# --- Daubechies-4 2D Wavelet Matrix Construction ---
_a1, _a2 = 2 * np.pi / 12, 5 * np.pi / 12
_S0 = np.array([[np.cos(_a1), -np.sin(_a1)], [np.sin(_a1), np.cos(_a1)]], dtype=float)
_S1 = np.array([[np.cos(_a2), -np.sin(_a2)], [np.sin(_a2), np.cos(_a2)]], dtype=float)

def _I(k): return np.eye(max(1, 2 ** k), dtype=float)

def _P(a, b):
    a, b = max(1, a), max(1, b)
    if a == 1: return np.eye(b, dtype=float)
    if b == 1: return np.eye(a, dtype=float)
    M = np.zeros((a * b, a * b), dtype=float)
    for v in range(b):
        for z in range(a):
            M[z * b + v, v * a + z] = 1.0
    return M

def _Q1d(k):
    N = 2 ** k
    Q = np.zeros((N, N), dtype=float)
    for s in range(N):
        ctrl = s & 1; ns = s
        for i in range(1, k):
            b = (s >> i) & 1
            ns = (ns & ~(1 << i)) | ((b ^ ctrl) << i)
        Q[ns, s] = 1.0
    return Q

@lru_cache(maxsize=256)
def _W_d4_1d(k):
    if k <= 0: return np.array([[1.0]])
    N = 2 ** k
    Ih = _I(k - 1); Q = _Q1d(k); Qi = Q.T
    Dp = np.kron(Ih, _S1) @ Q @ np.kron(Ih, _S0) @ Qi
    return _P(N // 2, 2) @ Dp

def _embed_matrix(core, n, m):
    N = 2 ** (n + m)
    if core.shape[0] == N: return core
    lvl = int(round(np.log2(max(core.shape[0], 1))))
    extra = [np.eye(2 ** k, dtype=float) for k in range(lvl, n + m)]
    blocks = [core] + extra
    total = sum(b.shape[0] for b in blocks)
    if total < N: blocks.append(np.eye(N - total, dtype=float))
    return _bdiag(*blocks)

def _T_core_d4(j, n, m):
    qubits = n + m - 2 * j + 4
    N_T = 2 ** qubits
    wn, wm = n - j + 1, m - j + 1
    if wn < 1 or wm < 1: return np.eye(N_T, dtype=float)
    WW = np.kron(_W_d4_1d(wn), _W_d4_1d(wm))
    sz_r2 = 2 ** (n + m - 2 * j + 2)
    sz_r3 = 2 ** (n + m - 2 * j + 3)
    diag = _bdiag(WW, np.eye(sz_r2), np.eye(sz_r3))
    sz_Pa = max(1, 2 ** (n - j + 1)) * max(1, 2 ** (m - j))
    step1 = (np.kron(_I(1), _P(max(1, 2 ** (n - j + 1)), max(1, 2 ** (m - j))))
             if sz_Pa * 2 == N_T else np.eye(N_T, dtype=float))
    sz_Pb = max(1, 2 ** (n - j)) * max(1, 2 ** (m - j + 1))
    step2 = (np.kron(_I(2), _P(max(1, 2 ** (n - j)), max(1, 2 ** (m - j + 1))))
             if sz_Pb * 4 == N_T else np.eye(N_T, dtype=float))
    return diag @ step2 @ step1

def _R_core(j, n, m):
    P1 = _P(2 ** (n - j + 2), 2 ** (m - j + 1))
    P2 = _P(2 ** (n - j + 1), 2 ** (m - j + 2))
    return np.kron(_I(1), P1) @ np.kron(_I(1), P2)

def _D_multilevel_d4(j, n, m):
    if j == 1: return np.kron(_W_d4_1d(n), _W_d4_1d(m))
    return _embed_matrix(_T_core_d4(j, n, m), n, m)

def _L_multilevel(j, n, m):
    N = 2 ** (n + m)
    if j == 1: return np.eye(N, dtype=float)
    return _embed_matrix(_R_core(j, n, m), n, m)

@lru_cache(maxsize=64)
def _d4_2d_matrix(levels, n, m):
    N = 2 ** (n + m)
    Q = np.eye(N, dtype=float)
    for j in range(1, levels + 1):
        Q = _D_multilevel_d4(j, n, m) @ Q
    Qp = np.eye(N, dtype=float)
    for j in range(1, levels + 1):
        Qp = _L_multilevel(j, n, m) @ Qp
    return Qp @ Q


# --- Classical Givens Rotation Decomposition ---
@lru_cache(maxsize=128)
def _givens_decompose(W_flat: tuple, N: int) -> Tuple[List[Tuple[int, int, float]], List[int]]:
    R = np.array(W_flat, dtype=float).reshape(N, N)
    zeroing = []
    for col in range(N - 1):
        for row in range(N - 1, col, -1):
            a, b = R[row - 1, col], R[row, col]
            if abs(a) < 1e-14 and abs(b) < 1e-14: continue
            theta = np.arctan2(b, a)
            c, s = np.cos(theta), np.sin(theta)
            G = np.eye(N)
            G[row-1, row-1] = c;  G[row-1, row] = s
            G[row,   row-1] = -s; G[row,   row] = c
            R = G @ R
            zeroing.append((row-1, row, theta))
    sign_qubits = [i for i, v in enumerate(np.diag(R)) if v < 0]
    fwd_ops = [(i, j, -th) for i, j, th in reversed(zeroing)]
    return fwd_ops, sign_qubits

def _get_givens_2d(levels, n, m):
    W = _d4_2d_matrix(levels, n, m)
    N = 2 ** (n + m)
    return _givens_decompose(tuple(W.flatten()), N)

def _n_bwdg_params(N: int, n_layers: int) -> int:
    even_blocks = N // 2
    odd_blocks = (N - 1) // 2
    return n_layers * (even_blocks + odd_blocks)


# --- JAX-Differentiable Parallel QWNO Kernel with SO(8) Constraint ---
_CIRCUIT_CACHE: dict = {}

def _build_jax_circuits(N: int, row_n: int, col_m: int,
                        dwt_levels: int, n_rbs_layers: int):
    key = (N, row_n, col_m, dwt_levels, n_rbs_layers)
    if key in _CIRCUIT_CACHE:
        return _CIRCUIT_CACHE[key]

    dev = _dev(N)
    wires = list(range(N))
    idxs_np = np.array([1 << (N - 1 - i) for i in range(N)])
    idxs_jax = jnp.array(idxs_np)

    fwd_ops, sign_qubits = _get_givens_2d(dwt_levels, row_n, col_m)
    dwt_wp  = [(int(i), int(j)) for i, j, _ in fwd_ops]
    dwt_ang = [float(t) for _, _, t in fwd_ops]
    sign_ws = [int(q) for q in sign_qubits]

    idwt_wp  = [(int(i), int(j)) for i, j, _ in reversed(fwd_ops)]
    idwt_ang = [-float(t) for _, _, t in reversed(fwd_ops)]

    bwdg_pairs = []
    for _ in range(n_rbs_layers):
        for i in range(0, N - 1, 2):
            bwdg_pairs.append((int(i), int(i + 1)))
        for i in range(1, N - 1, 2):
            bwdg_pairs.append((int(i), int(i + 1)))

    def _make_qnode():
        @qml.qnode(dev, interface="jax", diff_method="backprop")
        def _circuit(sv: jnp.ndarray, kp: jnp.ndarray) -> jnp.ndarray:
            qml.StatePrep(sv, wires=wires)
            for q in sign_ws:
                qml.PauliZ(wires=q)
            # Forward Unary Quantum Wavelet Transform
            for (i, j), t in zip(dwt_wp, dwt_ang):
                qml.SingleExcitation(2.0 * t, wires=[i, j])
            # Real-valued SO(8) constrained BWDG Ansatz
            for idx, (w1, w2) in enumerate(bwdg_pairs):
                theta = kp[idx]
                qml.SingleExcitation(2.0 * theta, wires=[w1, w2])
            # Inverse Unary Quantum Wavelet Transform
            for (i, j), t in zip(idwt_wp, idwt_ang):
                qml.SingleExcitation(2.0 * t, wires=[i, j])
            for q in sign_ws:
                qml.PauliZ(wires=q)
            return qml.state()
        return _circuit

    _circuit = _make_qnode()
    _vmap_circuit = jax.vmap(_circuit, in_axes=(0, None))

    @jax.jit
    def _fwd_batch_jit(svs: jnp.ndarray, kp: jnp.ndarray) -> jnp.ndarray:
        states = _vmap_circuit(svs, kp)
        return jnp.real(states[:, idxs_jax])

    @jax.jit
    def _grad_kp_batch_jit(svs: jnp.ndarray, kp: jnp.ndarray, upstream: jnp.ndarray) -> jnp.ndarray:
        def _loss(p): return jnp.sum(_fwd_batch_jit(svs, p) * upstream)
        return jax.grad(_loss)(kp)

    @jax.jit
    def _grad_v_batch_jit(vs_batch: jnp.ndarray, kp: jnp.ndarray,
                           bypass: jnp.ndarray, log_scale: jnp.ndarray, upstream: jnp.ndarray) -> jnp.ndarray:
        def _loss(v):
            # Stable, differentiable norm calculation at 0.0 (prevents NaN gradients)
            in_norms = jnp.sqrt(jnp.sum(v**2, axis=1, keepdims=True) + 1e-14)
            v_unit = v / in_norms
            svs_inner = jnp.zeros((v.shape[0], 2**N), dtype=jnp.complex128)
            for i in range(N):
                svs_inner = svs_inner.at[:, 1 << (N-1-i)].set(v_unit[:, i])
            out_q = _fwd_batch_jit(svs_inner, kp)
            out_b = v_unit @ bypass.T
            scale = jnp.exp(log_scale[0])
            combined = scale * out_q + out_b
            x = combined
            # Stable Leaky-GELU activation function
            gelu_out = x * 0.5 * (1 + jnp.tanh(jnp.sqrt(2/jnp.pi)*(x + 0.044715*x**3))) + 0.01 * jnp.minimum(0.0, x)
            return jnp.sum(gelu_out * in_norms * upstream)
        return jax.grad(_loss)(vs_batch)

    result = (_fwd_batch_jit, _grad_kp_batch_jit, _grad_v_batch_jit, idxs_np)
    _CIRCUIT_CACHE[key] = result
    return result


# --- Numerically Stable Leaky-GELU Activations ---
def _gelu_jax(x: jnp.ndarray) -> jnp.ndarray:
    return x * 0.5 * (1.0 + jnp.tanh(jnp.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3))) + 0.01 * jnp.minimum(0.0, x)


class MultiScaleRFFEncoder:
    def __init__(self, in_dim: int = 3, out_dim: int = 8):
        # Create frequencies at multiple physical scales: low (pi) and high (4*pi)
        self.B1 = np.random.randn(out_dim // 2, in_dim) * (1.0 * np.pi)
        self.B2 = np.random.randn(out_dim - out_dim // 2, in_dim) * (4.0 * np.pi)
        self.B = np.concatenate([self.B1, self.B2], axis=0)

    def encode_batch(self, coords: jnp.ndarray) -> jnp.ndarray:
        proj = coords @ self.B.T
        return jnp.concatenate([jnp.sin(proj), jnp.cos(proj)], axis=-1)


def init_mlp_params(dims: List[int], key: jax.random.PRNGKey) -> List[Dict[str, jnp.ndarray]]:
    keys = jax.random.split(key, len(dims) - 1)
    params = []
    for i in range(len(dims) - 1):
        w_key, b_key = jax.random.split(keys[i], 2)
        std = jnp.sqrt(2.0 / dims[i])  # He initialization
        W = jax.random.normal(w_key, (dims[i+1], dims[i])) * std
        b = jnp.zeros((dims[i+1],))
        params.append({"W": W, "b": b})
    return params

def forward_mlp(params: List[Dict[str, jnp.ndarray]], x: jnp.ndarray, act_last: bool = False) -> jnp.ndarray:
    h = x
    n = len(params)
    for i, layer in enumerate(params):
        h = layer["W"] @ h + layer["b"]
        if i < n - 1 or act_last:
            h = _gelu_jax(h)
    return h


# --- JAX-Native Spatial Message Passing ---
def gather_batch_jax(grid: jnp.ndarray) -> jnp.ndarray:
    n_ = jnp.concatenate([grid[:1],    grid[:-1]],  axis=0)
    s_ = jnp.concatenate([grid[1:],    grid[-1:]],  axis=0)
    w_ = jnp.concatenate([grid[:, :1], grid[:, :-1]], axis=1)
    e_ = jnp.concatenate([grid[:, 1:], grid[:, -1:]], axis=1)
    return jnp.concatenate([grid, n_, s_, w_, e_], axis=-1)

def forward_msg_jax(mlp_params: List[Dict[str, jnp.ndarray]], grid: jnp.ndarray) -> jnp.ndarray:
    agg = gather_batch_jax(grid)
    vmap_mlp = jax.vmap(jax.vmap(lambda x: forward_mlp(mlp_params, x), in_axes=0), in_axes=0)
    return vmap_mlp(agg)


# --- JAX-Native Multigrid Global Context Learner ---
def forward_gcl_jax(gcl_params: List[Dict[str, jnp.ndarray]], lat_state: jnp.ndarray) -> jnp.ndarray:
    nr, nc, ch = lat_state.shape
    q_r, q_c = nr // 2, nc // 2
    coarse = jnp.mean(lat_state.reshape(2, q_r, 2, q_c, ch), axis=(1, 3))
    vmap_gcl = jax.vmap(jax.vmap(lambda x: forward_mlp(gcl_params, x), in_axes=0), in_axes=0)
    coarse_updated = vmap_gcl(coarse)
    # Upsample back using JAX-native repeats (extremely fast, zero overhead)
    upsampled = jnp.repeat(jnp.repeat(coarse_updated, q_r, axis=0), q_c, axis=1)
    return upsampled


# --- JAX-Native Model Parameter Initialization ---
def init_model_params(row_n, col_m, dwt_levels, n_rbs_layers, n_wno_layers, patch_side, d_v, key):
    N = 2 ** (row_n + col_m)
    ps2 = patch_side ** 2
    
    key, subkey = jax.random.split(key)
    # Lifting layer receives input size 32 (standardized pixels + multi-scale RFF coordinates)
    lifting_params = init_mlp_params([32, d_v * 3, d_v], subkey)
    
    kernels_params = []
    classical_weights = []
    msg_params = []
    
    for _ in range(n_wno_layers):
        key, k_key, c_key, m_key = jax.random.split(key, 4)
        
        # Real-valued SO(8) ansatz angles
        chunk = _n_bwdg_params(N, n_layers=2)
        kp = jax.random.uniform(k_key, (chunk,), minval=-jnp.pi/4, maxval=jnp.pi/4)
        bypass = jax.random.normal(c_key, (8, 8)) * jnp.sqrt(2.0 / 8)
        log_scale = jnp.zeros((1,))
        kernels_params.append({"kp": kp, "bypass": bypass, "log_scale": log_scale})
        
        # 56 Classical asymmetric channels (PH-QFNO 8/56 Split)
        cw = jax.random.normal(c_key, (56, 56)) * jnp.sqrt(2.0 / 56)
        classical_weights.append(cw)
        
        # Message passing over 64 total channels: input size 320 -> 64
        msg_params.append(init_mlp_params([320, 128, d_v], m_key))
        
    # GCL parameters: input 64 -> 64
    key, gcl_key = jax.random.split(key)
    gcl_mlp_params = init_mlp_params([d_v, d_v * 2, d_v], gcl_key)
    gcl_mlp_params = [{"W": l["W"] * 0.1, "b": l["b"] * 0.1} for l in gcl_mlp_params]
    
    # Projection layer: maps 64 channels to 16 output pixels
    key, proj_key = jax.random.split(key)
    projection_params = init_mlp_params([d_v, d_v * 2, ps2], proj_key)
    
    params = {
        "lifting": lifting_params,
        "gcl_mlp": gcl_mlp_params,
        "projection": projection_params,
        "kernels": kernels_params,
        "classical_weights": classical_weights,
        "msg": msg_params
    }
    return params


# --- Complete Differentiable JAX Space-Time Forward & Loss Methods ---
def get_global_coords_jax(nr, nc, t_normalized):
    r_coords = jnp.linspace(-1.0, 1.0, nr)
    c_coords = jnp.linspace(-1.0, 1.0, nc)
    R, C = jnp.meshgrid(r_coords, c_coords, indexing="ij")
    T = jnp.ones_like(R) * t_normalized
    return jnp.stack([R, C, T], axis=-1)

def forward_op_jax(params, u0_norm, t_normalized, trainer):
    H, W = u0_norm.shape
    ps = trainer.patch_side
    nr, nc = H // ps, W // ps
    flat_patches = u0_norm.reshape(nr, ps, nc, ps).transpose(0, 2, 1, 3).reshape(nr, nc, ps*ps)
    
    coords = get_global_coords_jax(nr, nc, t_normalized)
    proj_coords = coords @ trainer.rff.B.T
    rff_coords = jnp.concatenate([jnp.sin(proj_coords), jnp.cos(proj_coords)], axis=-1)
    
    combined_features = jnp.concatenate([flat_patches, rff_coords], axis=-1)
    
    vmap_lifting = jax.vmap(jax.vmap(lambda x: forward_mlp(params["lifting"], x), in_axes=0), in_axes=0)
    v = vmap_lifting(combined_features)
    
    for l in range(trainer.n_wno_layers):
        v_quantum = v[:, :, :trainer.d_v_quantum]
        v_classical = v[:, :, trainer.d_v_quantum:]
        
        flat_q = v_quantum.reshape(-1, trainer.d_v_quantum)
        in_norms = jnp.sqrt(jnp.sum(flat_q**2, axis=1, keepdims=True) + 1e-14)
        v_unit = flat_q / in_norms
        
        svs = jnp.zeros((flat_q.shape[0], 2**trainer.d_v_quantum), dtype=jnp.complex128)
        for i in range(trainer.d_v_quantum):
            svs = svs.at[:, 1 << (trainer.d_v_quantum - 1 - i)].set(v_unit[:, i])
            
        out_q = trainer._fwd_fn(svs, params["kernels"][l]["kp"])
        out_b = v_unit @ params["kernels"][l]["bypass"].T
        scale = jnp.exp(params["kernels"][l]["log_scale"][0])
        combined_q = scale * out_q + out_b
        
        qo_flat = combined_q * 0.5 * (1.0 + jnp.tanh(jnp.sqrt(2.0 / jnp.pi) * (combined_q + 0.044715 * combined_q ** 3))) + 0.01 * jnp.minimum(0.0, combined_q)
        qo = (qo_flat * in_norms).reshape(v_quantum.shape)
        
        co = v_classical @ params["classical_weights"][l].T
        
        combined_ch = jnp.concatenate([qo, co], axis=-1)
        v = forward_msg_jax(params["msg"][l], combined_ch)
        
    global_context = forward_gcl_jax(params["gcl_mlp"], v)
    x = v + global_context
    v = x * 0.5 * (1.0 + jnp.tanh(jnp.sqrt(2.0 / jnp.pi) * (x + 0.044715 * x ** 3))) + 0.01 * jnp.minimum(0.0, x)
    
    vmap_proj = jax.vmap(jax.vmap(lambda x: forward_mlp(params["projection"], x), in_axes=0), in_axes=0)
    pp = vmap_proj(v)
    return pp

def loss_fn_single(params, u0_norm, ut_norm, t_normalized, trainer):
    pp = forward_op_jax(params, u0_norm, t_normalized, trainer)
    H, W = ut_norm.shape
    ps = trainer.patch_side
    nr, nc = H // ps, W // ps
    tp = ut_norm.reshape(nr, ps, nc, ps).transpose(0, 2, 1, 3).reshape(nr, nc, ps*ps)
    return jnp.mean((pp - tp) ** 2)

def loss_fn_batch(params, u0_norm_batch, ut_norm_batch, t_norm_batch, trainer):
    # Vectorized GPU calculation
    vmap_loss = jax.vmap(lambda u0, ut, t: loss_fn_single(params, u0, ut, t, trainer), in_axes=(0, 0, 0))
    losses = vmap_loss(u0_norm_batch, ut_norm_batch, t_norm_batch)
    return jnp.mean(losses)


# --- JAX PyTree Adam Optimizer Step ---
@jax.jit
def adam_step_pytree(params, grads, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8, grad_clip=0.5, wd=1e-4):
    t_new = t + 1.0
    
    def leaf_update(p, g, m_val, v_val):
        g_norm = jnp.sqrt(jnp.sum(g**2) + 1e-14)
        g_clipped = jnp.where(g_norm > grad_clip, g * (grad_clip / g_norm), g)
        
        # Apply L2 Weight Decay regularly across the model
        g_clipped = g_clipped + wd * p
        
        m_new = b1 * m_val + (1.0 - b1) * g_clipped
        v_new = b2 * v_val + (1.0 - b2) * (g_clipped ** 2)
        
        m_hat = m_new / (1.0 - b1 ** t_new)
        v_hat = v_new / (1.0 - b2 ** t_new)
        
        p_new = p - lr * m_hat / (jnp.sqrt(v_hat) + eps)
        return p_new, m_new, v_new

    flat_p, tree_struct = jax.tree_util.tree_flatten(params)
    flat_g = jax.tree_util.tree_leaves(grads)
    flat_m = jax.tree_util.tree_leaves(m)
    flat_v = jax.tree_util.tree_leaves(v)
    
    new_p_list, new_m_list, new_v_list = [], [], []
    for p, g, m_val, v_val in zip(flat_p, flat_g, flat_m, flat_v):
        p_n, m_n, v_n = leaf_update(p, g, m_val, v_val)
        new_p_list.append(p_n)
        new_m_list.append(m_n)
        new_v_list.append(v_n)
        
    new_params = jax.tree_util.tree_unflatten(tree_struct, new_p_list)
    new_m = jax.tree_util.tree_unflatten(tree_struct, new_m_list)
    new_v = jax.tree_util.tree_unflatten(tree_struct, new_v_list)
    return new_params, new_m, new_v, t_new


# --- Unified GPU Batch Training Step ---
@partial(jax.jit, static_argnums=(7,))
def train_step_gpu(params, m, v, t, u0_batch, ut_batch, t_norm_batch, trainer, lr):
    # Vectorized scale normalization calculated natively on GPU/JAX
    def normalize_single(u0, ut):
        std_global = jnp.sqrt(jnp.var(u0) + 1e-14) + 1e-8
        return u0 / std_global, ut / std_global
        
    u0_norm_batch, ut_norm_batch = jax.vmap(normalize_single)(u0_batch, ut_batch)
    
    loss, grads = jax.value_and_grad(lambda p: loss_fn_batch(p, u0_norm_batch, ut_norm_batch, t_norm_batch, trainer))(params)
    
    new_params, new_m, new_v, t_new = adam_step_pytree(
        params, grads, m, v, t, lr=lr, grad_clip=0.5, wd=1e-4
    )
    return new_params, new_m, new_v, t_new, loss


# --- JAX-Native Trainer Wrapper class ---
class PHQWNOSpaceTimeTrainer:
    def __init__(self, row_n: int = 1, col_m: int = 2, patch_side: int = 4,
                 n_wno_layers: int = 3, lr: float = 0.004, grad_clip: float = 1.0):
        self.row_n, self.col_m, self.patch_side, self.n_wno_layers = row_n, col_m, patch_side, n_wno_layers
        self.N = 2 ** (row_n + col_m)
        self.d_v_quantum = 8
        self.d_v_classical = 56  # Asymmetric classical expansion
        self.lr = lr
        self.grad_clip = grad_clip
        
        # Symmetrical Multi-Scale Random Fourier Feature (MS-RFF) Coordinate Encoder
        self.rff = MultiScaleRFFEncoder(in_dim=3, out_dim=8)
        
        # QNode initialization
        self._fwd_fn, _, _, _ = _build_jax_circuits(self.N, row_n, col_m, dwt_levels=1, n_rbs_layers=2)

    def forward(self, params, u0: np.ndarray, t_normalized: float) -> np.ndarray:
        u0_jax = jnp.array(u0)
        std_global = jnp.sqrt(jnp.var(u0_jax) + 1e-14) + 1e-8
        u0_norm = u0_jax / std_global
        
        pp = forward_op_jax(params, u0_norm, t_normalized, self)
        
        # Unpatch natively on GPU/JAX
        ps = self.patch_side; nr, nc = pp.shape[:2]
        out_norm = pp.reshape(nr, nc, ps, ps).transpose(0, 2, 1, 3).reshape(u0.shape[0], u0.shape[1])
        return np.array(out_norm * std_global)


# --- Main Dataset Preparation and Execution Block ---
if __name__ == "__main__":
    try:
        assert 'output' in globals(), "Variable 'output' is missing."
        print("[Env Checked] Input and output arrays successfully detected.")
    except AssertionError as e:
        print(f"[Warning] {e}. Constructing mock fluid trajectories...")
        # (Timesteps, Grid_X, Grid_Y, N_Samples)
        output = np.random.randn(50, 64, 64, 420)

    vorticity_traj = np.transpose(output, (3, 0, 1, 2))

    # Conditioned hyperparameters for state-of-the-art accuracy
    N_TRAIN_INSTANCES = 400
    N_TEST_INSTANCES = 10
    TIMESTEPS = 50
    EPOCHS = 70
    BATCH_SIZE = 16  # Vectorized execution parallelized instantly on GPU
    warmup_epochs = 5

    # Downsample resolution to 32x32 for memory tracking
    vorticity_traj_32 = np.zeros((vorticity_traj.shape[0], TIMESTEPS, 32, 32))
    for i in range(len(vorticity_traj)):
        for t in range(TIMESTEPS):
            vorticity_traj_32[i, t] = vorticity_traj[i, t, ::2, ::2]

    # Instantiation of Space-Time Trainer (With stable Leaky-GELU, GCL, and 32-dim inputs)
    trainer = PHQWNOSpaceTimeTrainer(
        row_n=1, col_m=2,        # 8 system qubits total
        patch_side=4,
        n_wno_layers=3,          # 3 stage spatial-spectral hybrid operators
        lr=0.004,                # Bounded learning rate
        grad_clip=0.5
    )

    # Initialize PyTree variables natively in JAX
    key = jax.random.PRNGKey(0)
    params = init_model_params(1, 2, 1, 2, 3, 4, 64, key)
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    t = 0.0

    # Compile training pairs from continuous 3D Space-Time representations
    space_time_pairs = []
    for idx in range(N_TRAIN_INSTANCES):
        u0_inst = jnp.array(vorticity_traj_32[idx, 0])
        for t_step in range(TIMESTEPS):
            t_normalized = t_step / float(TIMESTEPS - 1)
            ut_inst = jnp.array(vorticity_traj_32[idx, t_step])
            space_time_pairs.append((u0_inst, ut_inst, t_normalized))

    lr_max = trainer.lr

    print(f"\n{'='*80}")
    print(f"  PH-QWNO Continuous Space-Time Operator for 2D Navier-Stokes")
    print(f"  Domain Grid: {32}x{32} | Local Patches: {64} | Qubits: {trainer.N}")
    print(f"  Classical-Quantum Partitioning: {trainer.d_v_classical} Classical / {trainer.d_v_quantum} Quantum Channels")
    print(f"  Ansatz Topology: Real-valued SO(8) Brick-Wall Dual-Givens (BWDG) | GCL Multigrid Active")
    print(f"  Total Space-Time Coordinates Sampled: {len(space_time_pairs)}")
    print(f"  GPU-Acceleration: 100% Unified JAX PyTree Auto-Diff JIT active")
    print(f"{'='*80}\n")

    print("JAX circuit compiling...")
    tw = time.time()
    # Trigger JIT compilation on a dummy batch
    dummy_u0 = jnp.stack([space_time_pairs[i][0] for i in range(BATCH_SIZE)])
    dummy_ut = jnp.stack([space_time_pairs[i][1] for i in range(BATCH_SIZE)])
    dummy_t  = jnp.stack([space_time_pairs[i][2] for i in range(BATCH_SIZE)])
    _ = train_step_gpu(params, m, v, t, dummy_u0, dummy_ut, dummy_t, trainer, 0.001)
    print(f"Warmup and GPU JIT Compilation complete in {time.time()-tw:.1f}s\n")

    for epoch in range(1, EPOCHS + 1):
        t_ep = time.time()
        if epoch <= warmup_epochs:
            current_lr = lr_max * epoch / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / max(1, EPOCHS - warmup_epochs)
            current_lr = 0.01 * lr_max + 0.5 * lr_max * (1.0 - 0.01) * (1.0 + np.cos(np.pi * progress))

        idx_perm = np.random.permutation(len(space_time_pairs))
        el = 0.0; nb = 0
        for s in range(0, len(space_time_pairs), BATCH_SIZE):
            b = idx_perm[s:s+BATCH_SIZE]
            if len(b) < BATCH_SIZE: continue  # Skip incomplete batches for stable JIT shapes
            
            # Stack batch inputs natively on GPU
            u0_b = jnp.stack([space_time_pairs[i][0] for i in b])
            ut_b = jnp.stack([space_time_pairs[i][1] for i in b])
            t_norm_b = jnp.stack([space_time_pairs[i][2] for i in b])
            
            # Execute vectorized batch train step
            params, m, v, t, loss = train_step_gpu(params, m, v, t, u0_b, ut_b, t_norm_b, trainer, current_lr)
            el += float(loss)
            nb += 1

        avg_loss = el / max(nb, 1)
        print(f"Epoch {epoch:>2}/{EPOCHS} | Global Space-Time Loss: {avg_loss:.6f} | LR: {current_lr:.6f} | Epoch Time: {time.time()-t_ep:.1f}s")
        jax.clear_caches()


    # 4. Global Space-Time Rollout & Super-Resolution Testing
    print("\n[Zero-Shot Super-Resolution] Evaluating temporal trajectory with global coordinate awareness...")
    test_idx = N_TRAIN_INSTANCES
    ground_truth_trajectory_64 = vorticity_traj[test_idx]
    initial_condition_32 = vorticity_traj_32[test_idx, 0]

    t_eval = time.time()
    predicted_trajectory_32 = np.zeros_like(vorticity_traj_32[test_idx])
    for t_step in range(TIMESTEPS):
        t_normalized = t_step / float(TIMESTEPS - 1)
        predicted_trajectory_32[t_step] = trainer.forward(params, initial_condition_32, t_normalized)

    # Upsample the predictions to the 64x64 grid to compute final errors
    predicted_trajectory_64 = np.zeros_like(ground_truth_trajectory_64)
    for t in range(TIMESTEPS):
        predicted_trajectory_64[t] = scipy.ndimage.zoom(predicted_trajectory_32[t], (2.0, 2.0), order=1)
        
    print(f"Rollout generation complete in {time.time()-t_eval:.1f}s")

    # Quantify L2 errors across unrolled trajectory
    trajectory_l2_errors = []
    for t in range(TIMESTEPS):
        ref_norm = np.linalg.norm(ground_truth_trajectory_64[t]) + 1e-12
        err = np.linalg.norm(predicted_trajectory_64[t] - ground_truth_trajectory_64[t]) / ref_norm
        trajectory_l2_errors.append(err)

    # 5. Diagnostic checks (Seen vs Unseen instances on 32x32 and 64x64 grids)
    def run_diagnostic_evaluation(trainer_instance, test_idx, label):
        gt_trajectory_64 = vorticity_traj[test_idx]
        init_condition_32 = vorticity_traj_32[test_idx, 0]
        
        pred_trajectory_32 = np.zeros_like(vorticity_traj_32[test_idx])
        for t_s in range(TIMESTEPS):
            t_norm = t_s / float(TIMESTEPS - 1)
            pred_trajectory_32[t_s] = trainer_instance.forward(params, init_condition_32, t_norm)
            
        pred_trajectory_64 = np.zeros_like(gt_trajectory_64)
        for t_s in range(TIMESTEPS):
            pred_trajectory_64[t_s] = scipy.ndimage.zoom(pred_trajectory_32[t_s], (2.0, 2.0), order=1)
            
        l2_errors_32 = []
        for t_s in range(TIMESTEPS):
            ref_n_32 = np.linalg.norm(vorticity_traj_32[test_idx, t_s]) + 1e-12
            err_32 = np.linalg.norm(pred_trajectory_32[t_s] - vorticity_traj_32[test_idx, t_s]) / ref_n_32
            l2_errors_32.append(err_32)
            
        l2_errors_64 = []
        for t_s in range(TIMESTEPS):
            ref_n_64 = np.linalg.norm(gt_trajectory_64[t_s]) + 1e-12
            err_64 = np.linalg.norm(pred_trajectory_64[t_s] - gt_trajectory_64[t_s]) / ref_n_64
            l2_errors_64.append(err_64)
            
        print(f"\n==============================================")
        print(f"  DIAGNOSTIC RESULTS FOR: {label} (Instance {test_idx})")
        print(f"  32x32 Resolution (Native) Avg L2 Error: {np.mean(l2_errors_32)*100:.4f}%")
        print(f"  64x64 Resolution (Super) Avg L2 Error: {np.mean(l2_errors_64)*100:.4f}%")
        print(f"==============================================")

    # Run verification on seen training instance
    run_diagnostic_evaluation(trainer, test_idx=0, label="SEEN TRAINING INSTANCE")

    # Run verification on unseen test instance
    run_diagnostic_evaluation(trainer, test_idx=N_TRAIN_INSTANCES, label="UNSEEN TEST INSTANCE")


    # --- Unified Animated Visualization Generation Script ---
    print("\n[Visualizer] Generating Actual vs. Prediction and Absolute Error Heatmap Video...")
    gif_path = "vorticity_rollout.gif"
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.tight_layout(pad=4.0)
    
    # Extract global color limits over ground truth to prevent colorbar scaling shift
    vmin = float(jnp.min(ground_truth_trajectory_64))
    vmax = float(jnp.max(ground_truth_trajectory_64))
    
    # Absolute error limit
    max_err = float(jnp.max(jnp.abs(predicted_trajectory_64 - ground_truth_trajectory_64)))
    
    # Initialize image blocks
    im0 = axes[0].imshow(ground_truth_trajectory_64[0], cmap="viridis", vmin=vmin, vmax=vmax, origin="lower")
    axes[0].set_title("Actual Vorticity", fontsize=14)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    
    im1 = axes[1].imshow(predicted_trajectory_64[0], cmap="viridis", vmin=vmin, vmax=vmax, origin="lower")
    axes[1].set_title("PH-QWNO Prediction", fontsize=14)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
    err_field = np.abs(predicted_trajectory_64[0] - ground_truth_trajectory_64[0])
    im2 = axes[2].imshow(err_field, cmap="coolwarm", vmin=0.0, vmax=max_err, origin="lower")
    axes[2].set_title("Absolute Error", fontsize=14)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    
    title_text = fig.suptitle(f"Space-Time Vorticity Rollout | Timestep: 0/50", fontsize=16, y=0.98)
    
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    def update_frame(t):
        im0.set_data(ground_truth_trajectory_64[t])
        im1.set_data(predicted_trajectory_64[t])
        im2.set_data(np.abs(predicted_trajectory_64[t] - ground_truth_trajectory_64[t]))
        title_text.set_text(f"Space-Time Vorticity Rollout (64x64) | Timestep: {t}/50")
        return [im0, im1, im2, title_text]

    # Construct and compile animation natively using PillowWriter (safest for Google Colab)
    anim = FuncAnimation(fig, update_frame, frames=TIMESTEPS, interval=150, blit=True)
    
    writer = PillowWriter(fps=6)
    anim.save(gif_path, writer=writer)
    plt.close(fig)
    print(f"[Success] Animated comparison successfully written and saved to: {gif_path}")
    
    # Inline notebook rendering in Google Colab
    try:
        display(Image(filename=gif_path))
    except Exception as e:
        print(f"Skipping inline rendering: {e}. Open the GIF file directly in your workspace.")