"""
PD-CNF: Primal-Dual Continuous Network Flow GPU Phase Unwrapper.

Solves the anisotropic L1 (total variation) phase unwrapping problem via
ADMM on GPU (JAX), with strict 2pi congruence enforcement via MST
integration on CPU (Numba).

v5 upgrades:
  - Statistical edge costs (Fisher-information-based variance weighting)
  - Truncated L1 proximal operator (non-convex, allows phase tears at faults)

References
----------
- Chen & Zebker (2001): Phase unwrapping for large SAR interferograms
- Boyd et al (2011): Distributed Optimization and Statistical Learning via ADMM
- Möllenhoff et al (2015): Sublabel-accurate relaxation of non-convex energies
"""

import time
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import numba as nb
from scipy import sparse
from scipy.sparse.csgraph import minimum_spanning_tree

# Force JAX to use float32 by default (matches InSAR precision)
jax.config.update("jax_enable_x64", False)


# ============================================================================
# Utility functions (GPU)
# ============================================================================

def _next_fft_size(n: int) -> int:
    """Round up to nearest integer with only factors in {2, 3, 5, 7}."""
    m = n
    while True:
        p = m
        for f in (2, 3, 5, 7):
            while p % f == 0:
                p //= f
        if p == 1:
            return m
        m += 1


@jax.jit
def _wrap(phase):
    """Wrap phase to [-pi, pi]."""
    return (phase + jnp.pi) % (2 * jnp.pi) - jnp.pi


@jax.jit
def _gradient(phi):
    """Forward finite differences (periodic boundary via jnp.roll)."""
    gx = jnp.roll(phi, -1, axis=1) - phi
    gy = jnp.roll(phi, -1, axis=0) - phi
    return gx, gy


@jax.jit
def _divergence(px, py):
    """Negative adjoint of gradient (backward differences)."""
    dx = px - jnp.roll(px, 1, axis=1)
    dy = py - jnp.roll(py, 1, axis=0)
    return dx + dy


def _poisson_eig(M: int, N: int):
    """Eigenvalues of the discrete Laplacian for FFT-based Poisson solve."""
    m = jnp.arange(M)
    n = jnp.arange(N)
    eig = (2 * jnp.cos(2 * jnp.pi * m / M) - 2)[:, None] + \
          (2 * jnp.cos(2 * jnp.pi * n / N) - 2)[None, :]
    return eig


@jax.jit
def _poisson_solve(rhs, eig, reg_sq=2.5e-5):
    """
    Solve Laplacian(phi) = rhs via FFT with Wiener-style damping.

    Pure division rhs_hat / eig blows up on the smallest-magnitude eigenvalues
    (ill-conditioned periodic Laplacian in float32), which can destabilize
    ADMM and produce NaN / 1e9+ phase fields on some interferograms.

    Use phi_hat = rhs_hat * lam / (lam^2 + reg_sq), which matches rhs_hat/lam
    when |lam| >> sqrt(reg_sq) and goes smoothly to 0 as lam -> 0 (DC stays 0).
    """
    rhs_hat = jnp.fft.rfft2(rhs)
    eig_rf = eig[:, :rhs_hat.shape[1]]
    lam = eig_rf
    denom = lam * lam + jnp.float32(reg_sq)
    phi_hat = jnp.where(jnp.abs(lam) < 1e-18, 0.0, rhs_hat * lam / denom)
    return jnp.fft.irfft2(phi_hat, s=rhs.shape)


# ============================================================================
# Proximal operators
# ============================================================================

@jax.jit
def _shrink_aniso(vx, vy, thresh):
    """Anisotropic soft-thresholding (standard L1 proximal)."""
    sx = jnp.sign(vx) * jnp.maximum(jnp.abs(vx) - thresh, 0.0)
    sy = jnp.sign(vy) * jnp.maximum(jnp.abs(vy) - thresh, 0.0)
    return sx, sy


@jax.jit
def _shrink_iso(vx, vy, thresh):
    """Isotropic soft-thresholding (L2,1 proximal)."""
    mag = jnp.sqrt(vx**2 + vy**2)
    factor = jnp.maximum(1.0 - thresh / jnp.maximum(mag, 1e-12), 0.0)
    return vx * factor, vy * factor


@jax.jit
def _shrink_truncated_l1(vx, vy, thresh, truncation):
    """
    Truncated L1 proximal operator (non-convex, Mumford-Shah inspired).

    Below the truncation threshold: standard L1 soft-thresholding.
    Above the truncation threshold: identity (no penalty on large jumps).

    This allows the solver to create clean phase tears at faults/discontinuities
    without the L1 penalty dragging the surrounding phase field toward them.

    Parameters
    ----------
    vx, vy : arrays
        Input gradient components.
    thresh : float
        L1 soft-thresholding threshold (lambda / mu).
    truncation : float
        Gradient magnitude above which the penalty is zeroed.
    """
    abs_vx = jnp.abs(vx)
    abs_vy = jnp.abs(vy)

    # Standard L1 soft-thresholding for small gradients
    sx = jnp.sign(vx) * jnp.maximum(abs_vx - thresh, 0.0)
    sy = jnp.sign(vy) * jnp.maximum(abs_vy - thresh, 0.0)

    # Identity for large gradients (beyond truncation)
    sx = jnp.where(abs_vx > truncation, vx, sx)
    sy = jnp.where(abs_vy > truncation, vy, sy)

    return sx, sy


# ============================================================================
# Edge cost computation
# ============================================================================

def compute_edge_costs_power(coherence, cost_power):
    """
    Legacy power-law edge costs: W = coherence^cost_power.

    With cost_power=0.05, this gives near-uniform weighting.
    """
    return jnp.clip(coherence, 1e-6, 1.0) ** cost_power


def compute_edge_costs_statistical(
    wrapped_phase,
    coherence,
    n_looks=27,
    beta=0.3,
    eps=1e-4,
    w_floor=0.01,
):
    """
    Statistical edge costs based on Fisher information of wrapped phase.

    Derives per-edge weights from the phase difference variance model for
    multilook InSAR data (Touzi et al. 1999, Hanssen 2001).

    Parameters
    ----------
    wrapped_phase : jax array (M, N)
        Wrapped interferometric phase.
    coherence : jax array (M, N)
        Interferometric coherence in [0, 1].
    n_looks : int
        Effective number of looks (azimuth_looks * range_looks).
    beta : float
        Weight for gradient magnitude penalty (aliasing detector).
    eps : float
        Regularization floor to prevent division by zero.
    w_floor : float
        Minimum weight floor (prevents zero thresholds in ADMM z-update).

    Returns
    -------
    wx, wy : jax arrays (M, N)
        Per-edge weights for horizontal and vertical gradients.
        Full image size with zero weight at boundaries.

    Notes
    -----
    The phase variance for an L-look interferogram with coherence γ is:
        σ²_φ ≈ (1 - γ²) / (2 L γ²)     (Cramér-Rao bound)

    For an edge between pixel (i,j) and (i,j+1), the variance of the
    wrapped gradient is approximately:
        σ²_edge ≈ σ²_φ(i,j) + σ²_φ(i,j+1)

    The weight is the inverse variance (Fisher information):
        W_edge = 1 / (σ²_edge + β |∇φ_wrapped|² + ε)

    The gradient magnitude term detects aliasing: where the phase gradient
    approaches π, the fringe rate exceeds Nyquist and the wrapped gradient
    is unreliable. This naturally downweights edges crossing dense fringes
    near faults.
    """
    gamma2 = jnp.clip(coherence, 0.01, 0.999) ** 2

    # Per-pixel phase variance (Cramér-Rao bound)
    var_phi = (1.0 - gamma2) / (2.0 * n_looks * gamma2)

    # Per-edge variance (sum of adjacent pixel variances)
    var_x = var_phi[:, :-1] + var_phi[:, 1:]   # horizontal edges
    var_y = var_phi[:-1, :] + var_phi[1:, :]   # vertical edges

    # Wrapped gradient magnitude (aliasing indicator)
    gx_w = _wrap(jnp.roll(wrapped_phase, -1, axis=1) - wrapped_phase)
    gy_w = _wrap(jnp.roll(wrapped_phase, -1, axis=0) - wrapped_phase)

    # Inverse variance weighting with gradient magnitude penalty
    wx_raw = 1.0 / (var_x + beta * gx_w**2 + eps)
    wy_raw = 1.0 / (var_y + beta * gy_w**2 + eps)

    # Normalize to [0, 1] range for compatibility with ADMM scaling
    wx_max = jnp.maximum(jnp.max(wx_raw), 1e-12)
    wy_max = jnp.maximum(jnp.max(wy_raw), 1e-12)
    wx_norm = wx_raw / wx_max
    wy_norm = wy_raw / wy_max

    # Compress dynamic range with power law to match ADMM scaling.
    # Raw inverse-variance has ~100:1 contrast which destabilizes ADMM
    # (thresh=w/mu=1.0 at high-coh edges crushes all gradients to zero).
    # Power 0.1 gives ~1.6:1 contrast, preserving physical ranking while
    # keeping thresholds in the same range as cost_power=0.05 legacy mode.
    compress_power = 0.1
    wx_norm = jnp.clip(wx_norm, 1e-6, 1.0) ** compress_power
    wy_norm = jnp.clip(wy_norm, 1e-6, 1.0) ** compress_power

    # Apply minimum floor to prevent zero-threshold in ADMM z-update
    wx_norm = jnp.maximum(wx_norm, w_floor)
    wy_norm = jnp.maximum(wy_norm, w_floor)

    # Pad back to full image size (w_floor at boundaries for stability)
    wx = jnp.full_like(wrapped_phase, w_floor)
    wy = jnp.full_like(wrapped_phase, w_floor)
    wx = wx.at[:, :-1].set(wx_norm)
    wy = wy.at[:-1, :].set(wy_norm)

    return wx, wy


# ============================================================================
# PCG solver for variable-coefficient Laplacian
# ============================================================================

@jax.jit
def _weighted_lap(phi, cx, cy):
    """Variable-coefficient Laplacian: -div(c * grad(phi))."""
    gx, gy = _gradient(phi)
    fx = cx * gx
    fy = cy * gy
    return -_divergence(fx, fy)


def _pcg_solve(cx, cy, rhs, x0, eig, max_iter=50):
    """
    Preconditioned Conjugate Gradient for variable-coefficient Laplacian.

    Solves: -div(c * grad(x)) = rhs
    Preconditioner: FFT-based constant-coefficient Poisson solve.
    """
    def body(carry, _):
        x, r, z, p, rz = carry
        Ap = _weighted_lap(p, cx, cy)
        pAp = jnp.sum(p * Ap)
        alpha = rz / jnp.maximum(pAp, 1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        z = _poisson_solve(r, eig)
        rz_new = jnp.sum(r * z)
        beta = rz_new / jnp.maximum(rz, 1e-30)
        p = z + beta * p
        return (x, r, z, p, rz_new), None

    r = rhs - _weighted_lap(x0, cx, cy)
    z = _poisson_solve(r, eig)
    p = z
    rz = jnp.sum(r * z)

    (x, _, _, _, _), _ = jax.lax.scan(body, (x0, r, z, p, rz), None, length=max_iter)
    return x


# ============================================================================
# ADMM solver (GPU)
# ============================================================================

def _admm_solve(
    gx, gy, w, eig,
    phi_init, max_iter, mu, alpha,
    zx_init=None, zy_init=None,
    ux_init=None, uy_init=None,
    truncation=None,
    w_is_edge=False,
):
    """
    Scaled-form ADMM for anisotropic L1 phase unwrapping with overrelaxation.

    Anisotropic TV matches SNAPHU's per-edge cost and guarantees integer-valued
    LP solutions via total unimodularity of the grid incidence matrix.

    Parameters
    ----------
    gx, gy : jax arrays (M, N)
        Wrapped gradient data.
    w : jax array (M, N) or tuple (wx, wy)
        Cost weights. If w_is_edge=True, this is a tuple (wx, wy) with
        per-edge weights from the statistical cost function.
    eig : jax array (M, N)
        Poisson eigenvalues.
    phi_init : jax array (M, N)
        Initial phase estimate.
    max_iter : int
        Number of ADMM iterations.
    mu : float
        ADMM penalty parameter.
    alpha : float
        Overrelaxation parameter (1.0 = standard, 1.5 = Boyd recommendation).
    zx_init, zy_init : jax arrays, optional
        Initial auxiliary variables (for warm-starting).
    ux_init, uy_init : jax arrays, optional
        Initial dual variables (for warm-starting).
    truncation : float, optional
        If set, use truncated L1 proximal with this threshold.
    w_is_edge : bool
        If True, w is a tuple (wx, wy) of separate edge weights.

    Returns
    -------
    phi, zx, zy, ux, uy : jax arrays
        Full ADMM state for warm-starting next level.
    """
    M, N = phi_init.shape

    # Handle edge weights vs scalar weights
    if w_is_edge:
        wx, wy = w
    else:
        wx = w
        wy = w

    # Initialize auxiliary and dual variables
    if zx_init is None:
        dphi_x, dphi_y = _gradient(phi_init)
        zx_init = dphi_x - gx
        zy_init = dphi_y - gy
    if ux_init is None:
        ux_init = jnp.zeros((M, N), dtype=jnp.float32)
        uy_init = jnp.zeros((M, N), dtype=jnp.float32)

    def body(carry, _):
        phi, zx, zy, ux, uy = carry

        # --- phi update: Poisson solve ---
        # min_phi  mu/2 ||D phi - g - z + u||^2
        # => Laplacian(phi) = div(z - u + g)
        rhs = _divergence(zx - ux + gx, zy - uy + gy)
        phi = _poisson_solve(rhs, eig)

        # --- Overrelaxation ---
        dphi_x, dphi_y = _gradient(phi)
        dphi_x_hat = alpha * dphi_x + (1 - alpha) * (zx + gx)
        dphi_y_hat = alpha * dphi_y + (1 - alpha) * (zy + gy)

        # --- z update: proximal operator ---
        thresh_x = wx / mu
        thresh_y = wy / mu
        vx = dphi_x_hat - gx + ux
        vy = dphi_y_hat - gy + uy

        if truncation is not None:
            zx_new = jnp.sign(vx) * jnp.maximum(jnp.abs(vx) - thresh_x, 0.0)
            zy_new = jnp.sign(vy) * jnp.maximum(jnp.abs(vy) - thresh_y, 0.0)
            zx_new = jnp.where(jnp.abs(vx) > truncation, vx, zx_new)
            zy_new = jnp.where(jnp.abs(vy) > truncation, vy, zy_new)
        else:
            zx_new = jnp.sign(vx) * jnp.maximum(jnp.abs(vx) - thresh_x, 0.0)
            zy_new = jnp.sign(vy) * jnp.maximum(jnp.abs(vy) - thresh_y, 0.0)

        # --- u update: dual ascent ---
        ux_new = ux + dphi_x_hat + gx - zx_new
        uy_new = uy + dphi_y_hat + gy - zy_new

        return (phi, zx_new, zy_new, ux_new, uy_new), None

    init_state = (phi_init, zx_init, zy_init, ux_init, uy_init)

    # Can't use jax.lax.scan with Python-level conditionals in body,
    # so we branch here based on truncation
    if truncation is not None:
        # Unrolled version with truncated L1
        def body_trunc(carry, _):
            phi, zx, zy, ux, uy = carry
            rhs = _divergence(zx - ux - gx, zy - uy - gy)
            rhs = rhs - jnp.mean(rhs)
            phi = _poisson_solve(rhs, eig)
            phi = phi - jnp.mean(phi)
            dphi_x, dphi_y = _gradient(phi)
            dphi_x_hat = alpha * dphi_x + (1 - alpha) * zx
            dphi_y_hat = alpha * dphi_y + (1 - alpha) * zy
            thresh_x = wx / mu
            thresh_y = wy / mu
            vx = dphi_x_hat + gx + ux
            vy = dphi_y_hat + gy + uy
            # Truncated L1
            zx_new = jnp.sign(vx) * jnp.maximum(jnp.abs(vx) - thresh_x, 0.0)
            zy_new = jnp.sign(vy) * jnp.maximum(jnp.abs(vy) - thresh_y, 0.0)
            zx_new = jnp.where(jnp.abs(vx) > truncation, vx, zx_new)
            zy_new = jnp.where(jnp.abs(vy) > truncation, vy, zy_new)
            ux_new = ux + dphi_x_hat + gx - zx_new
            uy_new = uy + dphi_y_hat + gy - zy_new
            return (phi, zx_new, zy_new, ux_new, uy_new), None

        (phi, zx, zy, ux, uy), _ = jax.lax.scan(
            body_trunc, init_state, None, length=max_iter
        )
    else:
        # Standard L1
        def body_std(carry, _):
            phi, zx, zy, ux, uy = carry
            rhs = _divergence(zx - ux + gx, zy - uy + gy)
            rhs = rhs - jnp.mean(rhs)
            phi = _poisson_solve(rhs, eig)
            phi = phi - jnp.mean(phi)
            dphi_x, dphi_y = _gradient(phi)
            dphi_x_hat = alpha * dphi_x + (1 - alpha) * (zx + gx)
            dphi_y_hat = alpha * dphi_y + (1 - alpha) * (zy + gy)
            thresh_x = wx / mu
            thresh_y = wy / mu
            vx = dphi_x_hat - gx + ux
            vy = dphi_y_hat - gy + uy
            zx_new = jnp.sign(vx) * jnp.maximum(jnp.abs(vx) - thresh_x, 0.0)
            zy_new = jnp.sign(vy) * jnp.maximum(jnp.abs(vy) - thresh_y, 0.0)
            ux_new = ux + dphi_x_hat - gx - zx_new
            uy_new = uy + dphi_y_hat - gy - zy_new
            return (phi, zx_new, zy_new, ux_new, uy_new), None

        (phi, zx, zy, ux, uy), _ = jax.lax.scan(
            body_std, init_state, None, length=max_iter
        )

    return phi, zx, zy, ux, uy


# ============================================================================
# Multiscale pyramid
# ============================================================================

def _downsample_phase(phase):
    """Downsample wrapped phase via complex phasor averaging (2x)."""
    M, N = phase.shape
    M2, N2 = M // 2, N // 2
    phasor = jnp.exp(1j * phase[:2*M2, :2*N2].astype(jnp.float32))
    avg = (phasor[0::2, 0::2] + phasor[1::2, 0::2] +
           phasor[0::2, 1::2] + phasor[1::2, 1::2]) / 4
    return jnp.angle(avg)


def _downsample_pyr(phase, coherence):
    """
    Downsample wrapped phase and coherence safely via coherence-weighted phasor averaging (2x).
    Prevents zero-padded regions (which evaluate to 1+0j) from polluting the boundary phase.
    """
    M, N = phase.shape
    M2, N2 = M // 2, N // 2
    
    c = coherence[:2*M2, :2*N2]
    phasor = jnp.exp(1j * phase[:2*M2, :2*N2]) * c
    
    avg_phasor = (phasor[0::2, 0::2] + phasor[1::2, 0::2] +
                  phasor[0::2, 1::2] + phasor[1::2, 1::2])
    
    avg_coh_sum = (c[0::2, 0::2] + c[1::2, 0::2] +
                   c[0::2, 1::2] + c[1::2, 1::2])
    
    new_phase = jnp.angle(jnp.where(avg_coh_sum > 0, avg_phasor, 1.0))
    new_coh = avg_coh_sum / 4.0
    
    return new_phase, new_coh


def _prepare_level(phase, coherence, cost_power):
    """Prepare wrapped gradients and weights for one pyramid level."""
    # Use periodic boundaries (jnp.roll) for exact adjoint consistency with _poisson_solve
    gx = _wrap(jnp.roll(phase, -1, axis=1) - phase)
    gy = _wrap(jnp.roll(phase, -1, axis=0) - phase)
    w = jnp.where(coherence == 0.0, 0.0, jnp.clip(coherence, 1e-6, 1.0) ** cost_power)
    M, N = phase.shape
    eig = _poisson_eig(M, N)
    return gx, gy, w, eig


def _prepare_level_statistical(phase, coherence, n_looks, beta, eps):
    """Prepare wrapped gradients and edge-wise statistical weights."""
    gx = _wrap(jnp.roll(phase, -1, axis=1) - phase)
    gy = _wrap(jnp.roll(phase, -1, axis=0) - phase)
    wx, wy = compute_edge_costs_statistical(phase, coherence, n_looks, beta, eps)
    M, N = phase.shape
    eig = _poisson_eig(M, N)
    return gx, gy, (wx, wy), eig


# ============================================================================
# Residue computation
# ============================================================================

def compute_residues(phase):
    """
    Compute phase residues (topological charges).

    Parameters
    ----------
    phase : ndarray (M, N), wrapped phase in [-pi, pi]

    Returns
    -------
    residues : ndarray (M-1, N-1), values in {-1, 0, +1}
    """
    if isinstance(phase, jnp.ndarray):
        phase = np.asarray(phase)
    gx = np.angle(np.exp(1j * (phase[:, 1:] - phase[:, :-1])))
    gy = np.angle(np.exp(1j * (phase[1:, :] - phase[:-1, :])))
    curl = (gx[:-1, :] - gx[1:, :]) + (gy[:, 1:] - gy[:, :-1])
    return np.round(curl / (2 * np.pi)).astype(np.int32)


# ============================================================================
# Congruence enforcement (CPU, Numba-accelerated)
# ============================================================================

def _wrap_np(x):
    """Wrap to [-pi, pi] (numpy)."""
    return (x + np.pi) % (2 * np.pi) - np.pi


@nb.njit(cache=True)
def _accumulate_phase(children, parents, grad_values, n_pixels):
    """BFS phase accumulation along MST edges (Numba-compiled)."""
    phase = np.zeros(n_pixels, dtype=np.float64)
    for k in range(len(children)):
        phase[children[k]] = phase[parents[k]] + grad_values[k]
    return phase


@nb.njit(cache=True)
def _kruskal_bfs(M, N, sorted_edges, ref_flat):
    """
    Kruskal MST + BFS traversal in one pass (Numba-compiled).

    Parameters
    ----------
    M, N : int
        Image dimensions.
    sorted_edges : ndarray (E, 3)
        Columns: [weight, src_flat, dst_flat], sorted by weight ascending.
    ref_flat : int
        Flat index of the reference pixel.

    Returns
    -------
    children, parents : ndarray (n_tree_edges,)
        BFS traversal order for phase accumulation.
    """
    n = M * N
    Nm1 = n - 1
    n_h = M * (N - 1)  # number of horizontal edges
    target = Nm1

    # Union-Find
    par = np.arange(n, dtype=np.int64)
    rnk = np.zeros(n, dtype=np.int64)

    # MST edges stored as adjacency
    # For each pixel, store up to 4 neighbors
    h_mst = np.full((n, 4), -1, dtype=np.int64)
    v_mst = np.zeros(n, dtype=np.int64)  # count of neighbors

    mst_n = 0
    for i in range(len(sorted_edges)):
        if mst_n >= target:
            break
        eidx = int(sorted_edges[i, 1])
        u = int(sorted_edges[i, 1])
        v = int(sorted_edges[i, 2])

        # Find roots
        ru = u
        while par[ru] != ru:
            par[ru] = par[par[ru]]
            ru = par[ru]
        rv = v
        while par[rv] != rv:
            par[rv] = par[par[rv]]
            rv = par[rv]

        if ru != rv:
            # Union by rank
            if rnk[ru] < rnk[rv]:
                par[ru] = rv
            elif rnk[ru] > rnk[rv]:
                par[rv] = ru
            else:
                par[rv] = ru
                rnk[ru] += 1

            # Store edge in adjacency (both directions)
            idx_u = v_mst[u]
            if idx_u < 4:
                h_mst[u, idx_u] = v
                v_mst[u] = idx_u + 1
            idx_v = v_mst[v]
            if idx_v < 4:
                h_mst[v, idx_v] = u
                v_mst[v] = idx_v + 1

            mst_n += 1

    # BFS from reference pixel
    order = np.empty(n, dtype=np.int64)
    preds = np.full(n, -1, dtype=np.int64)
    visited = np.zeros(n, dtype=nb.boolean)
    head = 0
    tail = 0
    order[tail] = ref_flat
    tail += 1
    visited[ref_flat] = True

    while head < tail:
        uu = order[head]
        head += 1
        for j in range(v_mst[uu]):
            vv = h_mst[uu, j]
            if vv >= 0 and not visited[vv]:
                visited[vv] = True
                preds[vv] = uu
                order[tail] = vv
                tail += 1

    # Extract children/parents arrays (skip root)
    children = order[1:tail]
    parents_out = np.empty(tail - 1, dtype=np.int64)
    for k in range(tail - 1):
        parents_out[k] = preds[children[k]]

    return children, parents_out


def _enforce_congruence_v2(
    phi_admm,
    wrapped_phase,
    coherence,
    ux_np=None,
    uy_np=None,
    use_charge_transport=False,
    use_dijkstra=False,
    statistical_mst=False,
    n_looks=27,
    stat_beta=0.3,
    truncation_threshold=None,
):
    """
    Enforce strict 2pi congruence via ADMM gradient rounding + MST integration.

    Edge weights for the MST blend three signals:
      - Gradient rounding error (how ambiguous the ADMM correction is)
      - ADMM dual variable |u| (how far the constraint is from satisfied)
      - Coherence (data quality)

    v5 additions:
      - statistical_mst: add Fisher-information-based variance and gradient
        magnitude to edge weights (penalizes aliased and noisy edges)
      - truncation_threshold: exempt edges with |ADMM gradient| above threshold
        from integer rounding, preserving true phase discontinuities at faults

    Parameters
    ----------
    phi_admm : ndarray (M, N) float
    wrapped_phase : ndarray (M, N) float
    coherence : ndarray (M, N) float
    ux_np, uy_np : ndarray, optional
    statistical_mst : bool
        Use Fisher-information variance in MST edge weights.
    n_looks : int
        Effective number of looks for statistical cost.
    stat_beta : float
        Gradient magnitude penalty weight.
    truncation_threshold : float, optional
        ADMM gradient magnitude above which rounding is skipped.
    """
    M, N = phi_admm.shape

    # NaN/Inf in coherence breaks argmax and edge-weight sorting (Kruskal).
    coherence = np.asarray(coherence, dtype=np.float64)
    coherence = np.nan_to_num(coherence, nan=0.0, posinf=0.0, neginf=0.0)
    coherence = np.clip(coherence, 0.0, 1.0)

    # Wrapped gradients from original phase
    gx_w = _wrap_np(wrapped_phase[:, 1:] - wrapped_phase[:, :-1])
    gy_w = _wrap_np(wrapped_phase[1:, :] - wrapped_phase[:-1, :])

    # ADMM gradients
    gx_a = phi_admm[:, 1:] - phi_admm[:, :-1]
    gy_a = phi_admm[1:, :] - phi_admm[:-1, :]

    # Integer corrections: k = round((gx_admm - gx_wrapped) / 2pi)
    kx_cont = (gx_a - gx_w) / (2 * np.pi)
    ky_cont = (gy_a - gy_w) / (2 * np.pi)
    # Handle NaN from padded / invalid regions
    kx_cont = np.nan_to_num(kx_cont, nan=0.0, posinf=0.0, neginf=0.0)
    ky_cont = np.nan_to_num(ky_cont, nan=0.0, posinf=0.0, neginf=0.0)

    # Truncation: exempt edges with large ADMM gradients from rounding.
    # These correspond to true phase discontinuities (faults, branch cuts)
    # that should not be forced to integer multiples of 2pi.
    if truncation_threshold is not None:
        large_x = np.abs(gx_a) > truncation_threshold
        large_y = np.abs(gy_a) > truncation_threshold
        # For truncated edges, set correction to 0 (keep wrapped gradient)
        kx_cont = np.where(large_x, 0.0, kx_cont)
        ky_cont = np.where(large_y, 0.0, ky_cont)

    kx = np.round(kx_cont).astype(np.int32)
    ky = np.round(ky_cont).astype(np.int32)

    # Rounding error (ambiguity measure)
    err_x = np.abs(kx_cont - kx)  # 0 = confident, 0.5 = maximally ambiguous
    err_y = np.abs(ky_cont - ky)

    # Corrected gradients
    gx_corr = gx_w + 2 * np.pi * kx
    gy_corr = gy_w + 2 * np.pi * ky

    # Residue check on integer corrections
    icurl = (kx[:-1, :] - kx[1:, :]) + (ky[:, 1:] - ky[:, :-1])
    res = icurl.copy()
    n_before = int(np.sum(np.abs(res) > 0))

    # ---- Build ADMM-informed MST edge weights ----
    # Horizontal edges: pixel (i,j) <-> (i,j+1)
    h_coh = 0.5 * (coherence[:, :-1] + coherence[:, 1:])
    h_w = (err_x + 0.01) / (h_coh + 1e-3)

    # Vertical edges: pixel (i,j) <-> (i+1,j)
    v_coh = 0.5 * (coherence[:-1, :] + coherence[1:, :])
    v_w = (err_y + 0.01) / (v_coh + 1e-3)

    # Add dual variable information if available
    if ux_np is not None and uy_np is not None:
        u_h = 0.5 * (np.abs(ux_np[:, :-1]) + np.abs(ux_np[:, 1:]))
        u_v = 0.5 * (np.abs(uy_np[:-1, :]) + np.abs(uy_np[1:, :]))
        u_scale = 0.25
        h_w = h_w + u_scale * u_h / (h_coh + 1e-3)
        v_w = v_w + u_scale * u_v / (v_coh + 1e-3)

    # Statistical MST: add Fisher-information variance and gradient magnitude
    if statistical_mst:
        gamma2 = np.clip(coherence, 0.01, 0.999) ** 2
        var_phi = (1.0 - gamma2) / (2.0 * n_looks * gamma2)
        # Per-edge variance
        var_h = var_phi[:, :-1] + var_phi[:, 1:]
        var_v = var_phi[:-1, :] + var_phi[1:, :]
        # Wrapped gradient magnitude (aliasing indicator)
        gmag_h = np.abs(gx_w)
        gmag_v = np.abs(gy_w)
        # Scale: variance and gradient magnitude as additional penalty
        h_w = h_w + 0.5 * var_h + stat_beta * gmag_h**2
        v_w = v_w + 0.5 * var_v + stat_beta * gmag_v**2

    # ---- Build pixel graph and find MST ----
    # Pick reference pixel: highest coherence
    ref_idx = int(np.argmax(coherence))

    # Flatten edge arrays for Kruskal
    # Horizontal edges: (i, j) -> (i, j+1), flat index = i*N + j
    idx = np.arange(M * N, dtype=np.int64).reshape(M, N)
    h_src = idx[:, :-1].ravel()
    h_dst = idx[:, 1:].ravel()
    v_src = idx[:-1, :].ravel()
    v_dst = idx[1:, :].ravel()

    rows = np.concatenate([h_src, v_src])
    cols = np.concatenate([h_dst, v_dst])
    weights = np.concatenate([h_w.ravel(), v_w.ravel()])
    weights = np.nan_to_num(weights, nan=1e6, posinf=1e6, neginf=1e6)
    n = M * N

    # Build sorted edge list for Kruskal
    edge_w = np.column_stack([
        weights,
        rows.astype(np.float64),
        cols.astype(np.float64),
    ])
    sorted_edges = edge_w[edge_w[:, 0].argsort(kind='quicksort')]

    # Run Kruskal MST + BFS
    children, parents = _kruskal_bfs(M, N, sorted_edges, ref_idx)

    # Compute gradient values along tree edges
    ci = children // N  # child row
    cj = children % N   # child col
    pi_ = parents // N  # parent row
    pj = parents % N    # parent col

    # Pad corrected gradients for easy indexing
    gx_pad = np.zeros((M, N), dtype=np.float64)
    gy_pad = np.zeros((M, N), dtype=np.float64)
    gx_pad[:, :-1] = gx_corr
    gy_pad[:-1, :] = gy_corr

    # Determine direction of each tree edge
    is_right = (ci == pi_) & (cj == pj + 1)
    is_left  = (ci == pi_) & (cj == pj - 1)
    is_down  = (cj == pj) & (ci == pi_ + 1)
    is_up    = (cj == pj) & (ci == pi_ - 1)

    grad = np.zeros(len(children), dtype=np.float64)
    grad[is_right] = gx_pad[pi_[is_right], pj[is_right]]
    grad[is_left]  = -gx_pad[ci[is_left], cj[is_left]]
    grad[is_down]  = gy_pad[pi_[is_down], pj[is_down]]
    grad[is_up]    = -gy_pad[ci[is_up], cj[is_up]]

    # Accumulate phase along BFS tree
    phase_flat = _accumulate_phase(children, parents, grad, n)

    # Set reference pixel phase to the wrapped phase at that pixel
    # (BFS accumulation starts at 0, need correct absolute level)
    ref_phase = float(wrapped_phase.flat[ref_idx])
    phase_flat += ref_phase

    unwrapped = phase_flat.reshape(M, N).astype(np.float64)

    # Post-fix residue count
    res_unw = compute_residues(unwrapped.astype(np.float32))
    n_after = int(np.sum(np.abs(res_unw) > 0))

    return unwrapped, n_before, n_after


# ============================================================================
# Main unwrap function
# ============================================================================

def unwrap(
    wrapped_phase,
    coherence,
    n_levels=4,
    mu=1.0,
    cost_power=0.05,
    iter_per_level=(500, 300, 200, 3000),
    alpha=1.5,
    mu_refine=None,
    refine_iters=0,
    use_dijkstra=False,
    warmstart_zu=True,
    fft_pad=True,
    conv_tol=0.0,
    # ---- v5 parameters ----
    edge_cost_mode="power",
    n_looks=27,
    stat_beta=0.3,
    stat_eps=1e-4,
    truncation_threshold=None,
):
    """
    Unwrap an interferometric phase image on the GPU.

    Parameters
    ----------
    wrapped_phase : ndarray (M, N), float, values in [-pi, pi]
    coherence     : ndarray (M, N), float, values in [0, 1]
    n_levels      : int   – pyramid levels (4 is good for ~3000 px images)
    mu            : float – ADMM penalty (higher = faster but less accurate)
    cost_power    : float – exponent mapping coherence to cost weight
    iter_per_level: list[int] – ADMM iterations per level (coarse -> fine).
    alpha         : float – ADMM overrelaxation (1.0 = standard, 1.5 = fast).
    mu_refine     : float – if set, run extra iterations at finest level with
                    this mu value.
    refine_iters  : int   – iterations for the mu_refine phase.
    fft_pad       : bool  – pad to FFT-friendly dimensions.
    conv_tol      : float – early stopping tolerance for RMS phi change.
    edge_cost_mode : str  – "power" (legacy) or "statistical" (v5).
    n_looks       : int   – effective number of looks for statistical cost.
    stat_beta     : float – gradient magnitude penalty for statistical cost.
    stat_eps      : float – regularization floor for statistical cost.
    truncation_threshold : float, optional – truncated L1 threshold (v5).
                    Recommended: 0.8 * 2*pi ≈ 5.03.

    Returns
    -------
    unwrapped : ndarray (M, N) float32, NaN where coherence < 0.05
    info      : dict with timing and quality metrics
    """
    t_start = time.time()

    # Move to GPU
    phase_gpu = jnp.array(wrapped_phase, dtype=jnp.float32)
    coh_gpu = jnp.array(coherence, dtype=jnp.float32)

    # Mask invalid pixels
    valid = coh_gpu >= 0.05
    M_orig, N_orig = phase_gpu.shape
    phase_masked = jnp.where(valid, phase_gpu, 0.0)
    coh_masked = jnp.where(valid, coh_gpu, 0.0)

    # FFT-friendly padding
    if fft_pad:
        M_pad = _next_fft_size(M_orig)
        N_pad = _next_fft_size(N_orig)
        padded = True
    else:
        M_pad, N_pad = M_orig, N_orig
        padded = False

    if padded and (M_pad != M_orig or N_pad != N_orig):
        phase_masked = jnp.pad(phase_masked, ((0, M_pad - M_orig), (0, N_pad - N_orig)))
        coh_masked = jnp.pad(coh_masked, ((0, M_pad - M_orig), (0, N_pad - N_orig)))

    # Build multiscale pyramid
    phases = [phase_masked]
    cohs = [coh_masked]
    for _ in range(n_levels - 1):
        # Use coherence-weighted downsampling to prevent zero-pad pollution
        new_p, new_c = _downsample_pyr(phases[-1], cohs[-1])
        phases.append(new_p)
        cohs.append(new_c)

    phases.reverse()
    cohs.reverse()

    # ADMM solve at each level (coarse to fine)
    phi = None
    zx, zy, ux, uy = None, None, None, None
    total_iter = 0

    for level in range(n_levels):
        p = phases[level]
        c = cohs[level]
        M, N = p.shape

        # Prepare level data — always use power-law weights for ADMM stability.
        # Statistical costs and truncation are applied in the congruence step.
        gx, gy, w, eig = _prepare_level(p, c, cost_power)

        # Initialize or upsample from coarser level
        if phi is None:
            phi = jnp.zeros((M, N), dtype=jnp.float32)
            z0 = None
        else:
            # Upsample phi from coarser level using bilinear interpolation
            phi = jax.image.resize(phi, (M, N), method='bilinear')
            if warmstart_zu and zx is not None:
                zx = jax.image.resize(zx, (M, N), method='bilinear')
                zy = jax.image.resize(zy, (M, N), method='bilinear')
                ux = jax.image.resize(ux, (M, N), method='bilinear')
                uy = jax.image.resize(uy, (M, N), method='bilinear')

        # Determine iteration count
        if level < len(iter_per_level):
            n_iter = iter_per_level[level]
        else:
            n_iter = iter_per_level[-1]

        # Run ADMM (always standard L1, scalar weight)
        phi, zx, zy, ux, uy = _admm_solve(
            gx, gy, w, eig,
            phi_init=phi,
            max_iter=n_iter,
            mu=mu,
            alpha=alpha,
            zx_init=zx if (warmstart_zu and level > 0) else None,
            zy_init=zy if (warmstart_zu and level > 0) else None,
            ux_init=ux if (warmstart_zu and level > 0) else None,
            uy_init=uy if (warmstart_zu and level > 0) else None,
            truncation=None,
            w_is_edge=False,
        )
        total_iter += n_iter

    # Detect ADMM blow-up (ill-conditioned Poisson / float32); cold-start finest level.
    phi_chk = np.asarray(phi)
    if padded and (M_pad != M_orig or N_pad != N_orig):
        phi_chk = phi_chk[:M_orig, :N_orig]
    vmask = np.asarray(valid)
    sub = phi_chk[vmask]
    phi_max = float(np.nanmax(np.abs(sub))) if sub.size else 0.0
    did_recovery = False
    if (not np.isfinite(phi_max)) or phi_max > 1.0e5:
        p_f = phases[n_levels - 1]
        c_f = cohs[n_levels - 1]
        gx_r, gy_r, w_r, eig_r = _prepare_level(p_f, c_f, cost_power)
        phi0 = jnp.zeros(p_f.shape, dtype=jnp.float32)
        mu_r = float(mu) * 2.0
        alpha_r = float(min(float(alpha), 1.15))
        n_rec = int(min(int(iter_per_level[-1]), 2500))
        phi, zx, zy, ux, uy = _admm_solve(
            gx_r, gy_r, w_r, eig_r,
            phi_init=phi0,
            max_iter=n_rec,
            mu=mu_r,
            alpha=alpha_r,
            zx_init=None,
            zy_init=None,
            ux_init=None,
            uy_init=None,
            truncation=None,
            w_is_edge=False,
        )
        total_iter += n_rec
        did_recovery = True

    # Block until GPU is done
    phi.block_until_ready()
    t_admm = time.time() - t_start

    # Transfer to CPU for congruence enforcement
    phi_np = np.asarray(phi)
    phase_np = np.asarray(phase_masked)
    coh_np = np.asarray(coh_masked)
    ux_np = np.asarray(ux) if ux is not None else None
    uy_np = np.asarray(uy) if uy is not None else None

    # Crop padding BEFORE congruence (MST must not integrate through zeros)
    if padded and (M_pad != M_orig or N_pad != N_orig):
        phi_np = phi_np[:M_orig, :N_orig]
        phase_np = phase_np[:M_orig, :N_orig]
        coh_np = coh_np[:M_orig, :N_orig]
        if ux_np is not None:
            ux_np = ux_np[:M_orig, :N_orig]
            uy_np = uy_np[:M_orig, :N_orig]

    # Use original (un-padded) wrapped phase for congruence to ensure exact match
    phase_np = np.asarray(wrapped_phase).astype(np.float32)
    coh_np_orig = np.asarray(coherence).astype(np.float32)

    # Replace NaN/Inf in ADMM output with 0 (padding/invalid regions)
    phi_np = np.nan_to_num(phi_np, nan=0.0, posinf=0.0, neginf=0.0)
    if ux_np is not None:
        ux_np = np.nan_to_num(ux_np, nan=0.0, posinf=0.0, neginf=0.0)
        uy_np = np.nan_to_num(uy_np, nan=0.0, posinf=0.0, neginf=0.0)

    # Congruence enforcement (with v5 upgrades for statistical MST and truncation)
    use_stat_mst = (edge_cost_mode == "statistical")
    t_fix_start = time.time()
    unwrapped, n_res_before, n_res_after = _enforce_congruence_v2(
        phi_np, phase_np, coh_np_orig,
        ux_np=ux_np, uy_np=uy_np,
        use_charge_transport=False,
        use_dijkstra=use_dijkstra,
        statistical_mst=use_stat_mst,
        n_looks=n_looks,
        stat_beta=stat_beta,
        truncation_threshold=truncation_threshold,
    )
    t_fix = time.time() - t_fix_start

    # Mask invalid pixels
    mask = np.asarray(valid)
    unwrapped = unwrapped.astype(np.float32)
    unwrapped[~mask] = np.nan

    elapsed = time.time() - t_start

    # Quality metrics
    res_before = compute_residues(wrapped_phase)
    valid_mask = mask
    rewrapped = _wrap_np(unwrapped)
    original = wrapped_phase.copy()
    congruence_err = _wrap_np(rewrapped - original)
    congruence_rmse = float(np.sqrt(np.nanmean(congruence_err[valid_mask]**2)))

    info = {
        "elapsed_seconds": elapsed,
        "admm_seconds": t_admm,
        "fix_seconds": t_fix,
        "total_iterations": total_iter,
        "admm_recovery": did_recovery,
        "residues_input": int(np.sum(np.abs(res_before) > 0)),
        "residues_before_fix": n_res_before,
        "residues_after_fix": n_res_after,
        "congruence_rmse": congruence_rmse,
        "shape": (M_orig, N_orig),
        "edge_cost_mode": edge_cost_mode,
        "truncation_threshold": truncation_threshold,
    }

    return unwrapped, info
