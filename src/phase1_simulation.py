#!/usr/bin/env python3
"""
neural_gps_phase1.py
====================
Self-contained, Google Colab-ready scientific pipeline for:
  "2D Hippocampal Place-Cell Encoding, Manifold Geometry, and Robust Neural Decoding"

Modules:
  0. DataBundle dataclass & global configuration (future-proof for real neural data)
  1. Biologically realistic 2D open-field OU simulator + refractory place cells
  2. Phase 1: 2D Poisson GLM Encoding (Spatial-only vs. Spatial+History)
  3. Phase 2: Spatial Information Analysis (Skaggs bits/spike & Discrete MI)
  4. Phase 3: Neural Manifold Discovery (2D PCA vs. 2D Isomap, offline symmetric smoothing)
  5. Phase 4: 2D Decoder Benchmark (Strictly Causal Online Decoders:
              Naive Bayes, Bayesian Filter MMSE/MAP with validation-tuned sigma_trans
              & temperature-calibrated 95% HPD coverage, Oracle, Causal Ridge, Causal MLP)
  6. Phase 5: Multi-Seed Robustness & Stress Tests (BCI Pruning, Drift, Noise)
  7. Publication-quality Figures (PNG 300 DPI + PDF), CSV Tables, feedback_report.md, Colab ZIP

Dependencies: numpy, scipy, scikit-learn, matplotlib, pandas, standard library only.
"""

from __future__ import annotations

import json
import os
import time
import warnings
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Safe for headless servers and Colab script execution
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist
from scipy.special import logsumexp
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import PoissonRegressor, RidgeCV
from sklearn.manifold import Isomap, trustworthiness
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Global Configuration & Styling
# ---------------------------------------------------------------------------
OUTPUT_DIR = "neural_gps_phase1_outputs"
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
ZIP_PATH = "neural_gps_phase1_outputs.zip"

SEEDS: List[int] = list(range(10))
DETAIL_SEED: int = 0

# Simulation parameters (T=8000 -> 400 s total for >90% train & test arena coverage)
ARENA_SIZE: float = 100.0
ARENA_BOUNDS: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, ARENA_SIZE), (0.0, ARENA_SIZE))
T_STEPS: int = 8000
DT: float = 0.05  # 50 ms bins -> 400 s total
N_CELLS: int = 50
TRAIN_FRAC: float = 0.70
VAL_WITHIN_TRAIN_FRAC: float = 0.20  # Last 20% of train used for internal validation

# Firing / history parameters
HISTORY_WEIGHT: float = -2.5
RATE_BASE_RANGE: Tuple[float, float] = (0.2, 1.0)
RATE_MAX_RANGE: Tuple[float, float] = (15.0, 30.0)
SIGMA_RANGE: Tuple[float, float] = (8.0, 18.0)

# Grids & smoothing
GLM_GRID_N: int = 15        # 15x15 spatial grid for less noisy Empirical vs GLM rate-map correlation
MI_GRID_N: int = 10         # 10x10 spatial grid for Skaggs & MI
DECODE_GRID_N: int = 25     # 25x25 spatial grid (625 states, 4.0 cm spacing)
DECODE_GRID_STEP: float = ARENA_SIZE / DECODE_GRID_N

# Causal exponential filter (tau = 250 ms) for online Ridge/MLP decoders
CAUSAL_TAU_S: float = 0.250
# Offline symmetric Gaussian smoothing (sigma = 250 ms) ONLY for Phase 3 manifold visualization
MANIFOLD_SMOOTH_SIGMA_MS: float = 250.0
MANIFOLD_SMOOTH_SIGMA_BINS: float = MANIFOLD_SMOOTH_SIGMA_MS / (DT * 1000.0)  # 5.0 bins

# Validation candidate grids for Bayesian transition diffusion & posterior temperature calibration
SIGMA_TRANS_CANDIDATES: List[float] = [4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0]
TEMP_CANDIDATES: List[float] = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

# Manifold subsampling
MANIFOLD_N_SUB: int = 1200
ISOMAP_NEIGHBORS: int = 15

# Stress test grids
PRUNE_FRACS: List[float] = [1.0, 0.8, 0.6, 0.4, 0.2]
DRIFT_MAGS: List[float] = [0.0, 5.0, 10.0, 15.0, 20.0]
NOISE_RATES_HZ: List[float] = [0.0, 2.0, 5.0, 10.0]

# Colorblind-friendly Okabe-Ito-inspired palette
PALETTE = {
    "black": "#1B1F24",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "gray": "#6E7781",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.frameon": True,
    "legend.framealpha": 0.88,
    "legend.edgecolor": "#D0D7DE",
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


# ---------------------------------------------------------------------------
# Module 0: Modular Data Contract (Future-Proof for Real Hippocampal Data)
# ---------------------------------------------------------------------------
@dataclass
class DataBundle:
    """Standard container passed across all pipeline modules.

    Any real hippocampal recording (positions [T, 2], binned spikes [T, N],
    bin width dt, arena bounds) can be wrapped in a DataBundle and fed directly
    into Phases 1-5 without modifying downstream code.
    """
    positions: np.ndarray               # shape [T, 2], cm
    spikes: np.ndarray                  # shape [T, N], integer spike counts
    dt: float                           # bin width in seconds
    arena_bounds: Tuple[Tuple[float, float], Tuple[float, float]]
    true_params: Optional[Dict] = None  # ground-truth parameters (None for real data)
    metadata: Dict = field(default_factory=dict)

    @property
    def n_time(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_neurons(self) -> int:
        return int(self.spikes.shape[1])

    def split_chronological(self, first_frac: float = TRAIN_FRAC) -> Tuple["DataBundle", "DataBundle"]:
        """Strict chronological split with zero temporal leakage."""
        split_idx = int(round(self.n_time * first_frac))
        meta_a = {**self.metadata, "split": "first", "t_start": 0, "t_end": split_idx}
        meta_b = {**self.metadata, "split": "second", "t_start": split_idx, "t_end": self.n_time}
        bundle_a = DataBundle(
            positions=self.positions[:split_idx].copy(),
            spikes=self.spikes[:split_idx].copy(),
            dt=self.dt,
            arena_bounds=self.arena_bounds,
            true_params=self.true_params,
            metadata=meta_a,
        )
        bundle_b = DataBundle(
            positions=self.positions[split_idx:].copy(),
            spikes=self.spikes[split_idx:].copy(),
            dt=self.dt,
            arena_bounds=self.arena_bounds,
            true_params=self.true_params,
            metadata=meta_b,
        )
        return bundle_a, bundle_b


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def ensure_dirs() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)


def make_grid(
    arena_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_edges, y_edges, grid_centers [n_bins^2, 2], spacing)."""
    (xmin, xmax), (ymin, ymax) = arena_bounds
    x_edges = np.linspace(xmin, xmax, n_bins + 1)
    y_edges = np.linspace(ymin, ymax, n_bins + 1)
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    xx, yy = np.meshgrid(xc, yc, indexing="ij")
    centers = np.column_stack([xx.ravel(), yy.ravel()])
    dx = (xmax - xmin) / n_bins
    return x_edges, y_edges, centers, np.array([dx, (ymax - ymin) / n_bins])


def pos_to_flat_bin(
    positions: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> np.ndarray:
    """Map 2D positions [T, 2] to flat bin indices in [0, nx*ny - 1] (ij indexing)."""
    nx = len(x_edges) - 1
    ny = len(y_edges) - 1
    ix = np.clip(np.searchsorted(x_edges, positions[:, 0], side="right") - 1, 0, nx - 1)
    iy = np.clip(np.searchsorted(y_edges, positions[:, 1], side="right") - 1, 0, ny - 1)
    return ix * ny + iy


def smooth_firing_rates_causal(spikes: np.ndarray, dt: float, tau_s: float = CAUSAL_TAU_S) -> np.ndarray:
    """Strictly causal exponential filter (t' <= t only) via scipy.signal.lfilter -> Hz.

    r_t = alpha * (s_t / dt) + (1 - alpha) * r_{t-1},  alpha = 1 - exp(-dt / tau_s).
    Run independently per data split to guarantee zero temporal leakage.
    """
    alpha = 1.0 - float(np.exp(-dt / tau_s))
    b = np.array([alpha], dtype=np.float64)
    a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)
    inst_rates = spikes.astype(np.float64) / dt
    return lfilter(b, a, inst_rates, axis=0)


def smooth_firing_rates_symmetric(
    spikes: np.ndarray,
    dt: float,
    sigma_bins: float = MANIFOLD_SMOOTH_SIGMA_BINS,
) -> np.ndarray:
    """Offline symmetric Gaussian smoother (used ONLY for Phase 3 manifold visualization) -> Hz."""
    return gaussian_filter1d(spikes.astype(np.float64), sigma=sigma_bins, axis=0, mode="nearest") / dt


def compute_empirical_rate_maps(
    positions: np.ndarray,
    spikes: np.ndarray,
    dt: float,
    arena_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute empirical 2D rate maps [N, n_bins, n_bins] (Hz) and occupancy counts [n_bins, n_bins]."""
    (xmin, xmax), (ymin, ymax) = arena_bounds
    occ, x_edges, y_edges = np.histogram2d(
        positions[:, 0], positions[:, 1], bins=n_bins, range=[[xmin, xmax], [ymin, ymax]]
    )
    flat_idx = pos_to_flat_bin(positions, x_edges, y_edges)
    n_states = n_bins * n_bins
    n_cells = spikes.shape[1]
    spike_sums = np.zeros((n_states, n_cells), dtype=np.float64)
    np.add.at(spike_sums, flat_idx, spikes)
    occ_flat = occ.ravel()[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        maps_flat = np.where(occ_flat > 0, spike_sums / (occ_flat * dt), np.nan)
    maps = maps_flat.T.reshape(n_cells, n_bins, n_bins)
    return maps, occ


def build_spatial_features(
    positions: np.ndarray,
    arena_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
) -> np.ndarray:
    """Quadratic 2D polynomial features [x, y, x^2, y^2, x*y] centered at arena midpoint."""
    (xmin, xmax), (ymin, ymax) = arena_bounds
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    sx = 0.5 * (xmax - xmin)
    sy = 0.5 * (ymax - ymin)
    x = (positions[:, 0] - cx) / sx
    y = (positions[:, 1] - cy) / sy
    return np.column_stack([x, y, x * x, y * y, x * y])


def make_history_indicator(spikes: np.ndarray) -> np.ndarray:
    """Binary indicator y_i(t-1) = I[spike_{i, t-1} > 0], with y_i(-1) = 0."""
    y_prev = np.zeros_like(spikes, dtype=np.float64)
    y_prev[1:, :] = (spikes[:-1, :] > 0).astype(np.float64)
    return y_prev


def compute_spatial_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Euclidean RMSE, median error, and mean 2D R^2."""
    err = np.linalg.norm(y_true - y_pred, axis=1)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    med_err = float(np.median(err))
    r2_x = float(r2_score(y_true[:, 0], y_pred[:, 0]))
    r2_y = float(r2_score(y_true[:, 1], y_pred[:, 1]))
    r2_avg = 0.5 * (r2_x + r2_y)
    return {"rmse": rmse, "median_error": med_err, "r2": r2_avg, "r2_x": r2_x, "r2_y": r2_y}


def format_mean_sd(arr: np.ndarray, fmt: str = ".2f") -> str:
    return f"{np.mean(arr):{fmt}} ± {np.std(arr, ddof=1):{fmt}}"


def p_to_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    diff = np.asarray(x) - np.asarray(y)
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    res = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


# ---------------------------------------------------------------------------
# Module 1: Biologically Realistic 2D Open-Field Simulator
# ---------------------------------------------------------------------------
def simulate_trajectory(
    T: int,
    dt: float,
    arena_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
    rng: np.random.Generator,
    theta: float = 0.72,
    sigma_v: float = 24.5,
    wall_margin: float = 5.0,
    wall_push: float = 26.0,
) -> np.ndarray:
    """Simulate smooth 2D rat trajectory using an OU velocity process with smooth reflective walls.

    Tuned for realistic running speed (~19-24 cm/s) and high (>90%) arena coverage
    across both chronological train and test segments.
    """
    (xmin, xmax), (ymin, ymax) = arena_bounds
    pos = np.zeros((T, 2), dtype=np.float64)
    vel = np.zeros((T, 2), dtype=np.float64)

    pos[0] = rng.uniform([xmin + 15.0, ymin + 15.0], [xmax - 15.0, ymax - 15.0])
    angle0 = rng.uniform(0.0, 2.0 * np.pi)
    speed0 = rng.uniform(15.0, 24.0)
    vel[0] = np.array([speed0 * np.cos(angle0), speed0 * np.sin(angle0)])

    sqrt_dt = np.sqrt(dt)
    noise = rng.normal(0.0, 1.0, size=(T, 2))

    for t in range(1, T):
        p = pos[t - 1]
        v = vel[t - 1]

        steer = np.zeros(2, dtype=np.float64)
        if p[0] < xmin + wall_margin:
            steer[0] += wall_push * ((xmin + wall_margin - p[0]) / wall_margin) ** 2
        elif p[0] > xmax - wall_margin:
            steer[0] -= wall_push * ((p[0] - (xmax - wall_margin)) / wall_margin) ** 2

        if p[1] < ymin + wall_margin:
            steer[1] += wall_push * ((ymin + wall_margin - p[1]) / wall_margin) ** 2
        elif p[1] > ymax - wall_margin:
            steer[1] -= wall_push * ((p[1] - (ymax - wall_margin)) / wall_margin) ** 2

        v_new = v + (-theta * v + steer) * dt + sigma_v * sqrt_dt * noise[t]
        p_new = p + v_new * dt

        for d, (lo, hi) in enumerate([(xmin, xmax), (ymin, ymax)]):
            if p_new[d] < lo:
                p_new[d] = lo + (lo - p_new[d])
                v_new[d] = abs(v_new[d]) * 0.88
            elif p_new[d] > hi:
                p_new[d] = hi - (p_new[d] - hi)
                v_new[d] = -abs(v_new[d]) * 0.88
            p_new[d] = np.clip(p_new[d], lo + 1e-4, hi - 1e-4)

        pos[t] = p_new
        vel[t] = v_new

    return pos


def sample_place_cell_params(
    n_cells: int,
    arena_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Generate heterogeneous 2D place cell parameters with quasi-uniform arena coverage."""
    (xmin, xmax), (ymin, ymax) = arena_bounds
    margin = 5.0
    side = int(np.floor(np.sqrt(n_cells)))
    xs = np.linspace(xmin + margin, xmax - margin, side)
    ys = np.linspace(ymin + margin, ymax - margin, side)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    grid_centers = np.column_stack([xx.ravel(), yy.ravel()])

    cell_spacing = (xmax - xmin - 2 * margin) / max(side - 1, 1)
    jitter = rng.uniform(-0.35 * cell_spacing, 0.35 * cell_spacing, size=grid_centers.shape)
    centers = grid_centers + jitter

    n_extra = n_cells - centers.shape[0]
    if n_extra > 0:
        extra = rng.uniform([xmin + margin, ymin + margin], [xmax - margin, ymax - margin], size=(n_extra, 2))
        centers = np.vstack([centers, extra])

    centers = np.clip(centers, [xmin + margin, ymin + margin], [xmax - margin, ymax - margin])
    centers = centers[rng.permutation(n_cells)]

    sigmas = rng.uniform(SIGMA_RANGE[0], SIGMA_RANGE[1], size=n_cells)
    r_max = rng.uniform(RATE_MAX_RANGE[0], RATE_MAX_RANGE[1], size=n_cells)
    r_base = rng.uniform(RATE_BASE_RANGE[0], RATE_BASE_RANGE[1], size=n_cells)
    h = np.full(n_cells, HISTORY_WEIGHT, dtype=np.float64)

    return {"mu": centers, "sigma": sigmas, "r_max": r_max, "r_base": r_base, "h": h}


def compute_spatial_rates(positions: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate ground-truth spatial firing rate lambda_spatial [T, N] in Hz."""
    mu = params["mu"]
    sigma = params["sigma"]
    r_max = params["r_max"]
    r_base = params["r_base"]

    diff = positions[:, None, :] - mu[None, :, :]
    dist_sq = np.sum(diff ** 2, axis=2)
    return r_base[None, :] + r_max[None, :] * np.exp(-0.5 * dist_sq / (sigma[None, :] ** 2))


def simulate_spikes_sequential(
    positions: np.ndarray,
    dt: float,
    params: Dict[str, np.ndarray],
    rng: np.random.Generator,
    extra_noise_hz: float = 0.0,
) -> np.ndarray:
    """Generate spikes sequentially with 1-bin refractory/history effect h_i * y_i(t-1)."""
    T = positions.shape[0]
    N = params["mu"].shape[0]
    h = params["h"]

    spatial_rates = compute_spatial_rates(positions, params)
    base_log_rate = np.log(np.clip(spatial_rates, 1e-6, 200.0))

    spikes = np.zeros((T, N), dtype=np.int32)
    y_prev = np.zeros(N, dtype=np.float64)
    log_cap = np.log(200.0)

    for t in range(T):
        log_lam = np.clip(base_log_rate[t] + h * y_prev, -10.0, log_cap)
        s = rng.poisson(np.exp(log_lam) * dt)
        spikes[t] = s
        y_prev = (s > 0).astype(np.float64)

    if extra_noise_hz > 0.0:
        spikes = spikes + rng.poisson(extra_noise_hz * dt, size=(T, N)).astype(np.int32)

    return spikes


def simulate_dataset(seed: int) -> DataBundle:
    """Create a complete synthetic 2D hippocampal dataset wrapped in DataBundle."""
    rng = np.random.default_rng(seed)
    positions = simulate_trajectory(T_STEPS, DT, ARENA_BOUNDS, rng)
    params = sample_place_cell_params(N_CELLS, ARENA_BOUNDS, rng)
    spikes = simulate_spikes_sequential(positions, DT, params, rng)

    speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) / DT
    mean_rates_hz = spikes.mean(axis=0) / DT

    metadata = {
        "seed": seed,
        "simulator": "2D_OU_refractory_place_cells",
        "mean_speed_cm_s": float(np.mean(speeds)),
        "median_speed_cm_s": float(np.median(speeds)),
        "mean_firing_rate_hz": float(np.mean(mean_rates_hz)),
        "min_firing_rate_hz": float(np.min(mean_rates_hz)),
        "max_firing_rate_hz": float(np.max(mean_rates_hz)),
        "mean_spikes_per_bin": float(np.mean(spikes)),
    }
    return DataBundle(
        positions=positions,
        spikes=spikes,
        dt=DT,
        arena_bounds=ARENA_BOUNDS,
        true_params=params,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Module 2: Phase 1 — 2D Poisson GLM Encoding (Train Only, Eval on Test)
# ---------------------------------------------------------------------------
def poisson_ll_bits_per_spike(y: np.ndarray, mu_pred: np.ndarray, mu_null: float) -> float:
    """Poisson log-likelihood improvement over homogeneous null model (bits/spike)."""
    n_spikes = float(np.sum(y))
    if n_spikes <= 0.0:
        return 0.0
    eps = 1e-12
    mu_p = np.clip(mu_pred, eps, None)
    mu_n = max(float(mu_null), eps)
    ll_model = float(np.sum(y * np.log(mu_p) - mu_p))
    ll_null = float(np.sum(y * np.log(mu_n) - mu_n))
    return (ll_model - ll_null) / (n_spikes * np.log(2.0))


def fit_spatial_glms_only(train: DataBundle) -> List:
    """Fast helper to fit spatial-only Poisson GLMs (used for internal train/val split)."""
    X_sp_tr = build_spatial_features(train.positions, train.arena_bounds)
    models = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i in range(train.n_neurons):
            pipe = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-4, max_iter=1000))
            pipe.fit(X_sp_tr, train.spikes[:, i].astype(np.float64))
            models.append(pipe)
    return models


def fit_and_eval_glms(train: DataBundle, test: DataBundle) -> Dict:
    """Fit Spatial-only and Spatial+History Poisson GLMs strictly on train; evaluate on test."""
    X_sp_tr = build_spatial_features(train.positions, train.arena_bounds)
    X_sp_te = build_spatial_features(test.positions, test.arena_bounds)
    y_prev_tr = make_history_indicator(train.spikes)
    y_prev_te = make_history_indicator(test.spikes)

    N = train.n_neurons
    sp_models = []
    hist_models = []

    ll_sp = np.zeros(N, dtype=np.float64)
    ll_hist = np.zeros(N, dtype=np.float64)
    corr_sp = np.zeros(N, dtype=np.float64)
    corr_hist = np.zeros(N, dtype=np.float64)
    hist_coef_raw = np.zeros(N, dtype=np.float64)
    n_conv_warnings = 0

    # 15x15 grid mapping for Empirical vs Predicted rate-map correlation on test set
    (xmin, xmax), (ymin, ymax) = test.arena_bounds
    x_edges = np.linspace(xmin, xmax, GLM_GRID_N + 1)
    y_edges = np.linspace(ymin, ymax, GLM_GRID_N + 1)
    flat_te = pos_to_flat_bin(test.positions, x_edges, y_edges)
    n_bins_sq = GLM_GRID_N * GLM_GRID_N
    occ_te = np.bincount(flat_te, minlength=n_bins_sq).astype(np.float64)
    valid_occ = occ_te > 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for i in range(N):
            y_tr = train.spikes[:, i].astype(np.float64)
            y_te = test.spikes[:, i].astype(np.float64)
            mu_null_count = max(float(np.mean(y_tr)), 1e-6)

            # 1. Spatial-only GLM
            pipe_sp = make_pipeline(
                StandardScaler(),
                PoissonRegressor(alpha=1e-4, max_iter=1000),
            )
            pipe_sp.fit(X_sp_tr, y_tr)
            sp_models.append(pipe_sp)

            pred_sp_te = np.clip(pipe_sp.predict(X_sp_te), 1e-9, None)
            ll_sp[i] = poisson_ll_bits_per_spike(y_te, pred_sp_te, mu_null_count)

            # 2. Spatial + History GLM
            X_hist_tr = np.column_stack([X_sp_tr, y_prev_tr[:, i]])
            X_hist_te = np.column_stack([X_sp_te, y_prev_te[:, i]])
            pipe_hist = make_pipeline(
                StandardScaler(),
                PoissonRegressor(alpha=1e-4, max_iter=1000),
            )
            pipe_hist.fit(X_hist_tr, y_tr)
            hist_models.append(pipe_hist)

            # FIX #3: Unstandardize history coefficient back to raw binary-indicator scale
            scaler_h = pipe_hist.named_steps["standardscaler"]
            reg_h = pipe_hist.named_steps["poissonregressor"]
            scale_h = float(scaler_h.scale_[-1]) if scaler_h.scale_[-1] > 0 else 1.0
            hist_coef_raw[i] = float(reg_h.coef_[-1] / scale_h)

            pred_hist_te = np.clip(pipe_hist.predict(X_hist_te), 1e-9, None)
            ll_hist[i] = poisson_ll_bits_per_spike(y_te, pred_hist_te, mu_null_count)

            # 15x15 test rate-map Pearson correlation
            emp_sum = np.bincount(flat_te, weights=y_te, minlength=n_bins_sq)
            sp_sum = np.bincount(flat_te, weights=pred_sp_te, minlength=n_bins_sq)
            hist_sum = np.bincount(flat_te, weights=pred_hist_te, minlength=n_bins_sq)

            emp_map = emp_sum[valid_occ] / (occ_te[valid_occ] * test.dt)
            sp_map = sp_sum[valid_occ] / (occ_te[valid_occ] * test.dt)
            hist_map = hist_sum[valid_occ] / (occ_te[valid_occ] * test.dt)

            if np.std(emp_map) > 0 and np.std(sp_map) > 0:
                corr_sp[i] = float(pearsonr(emp_map, sp_map)[0])
            if np.std(emp_map) > 0 and np.std(hist_map) > 0:
                corr_hist[i] = float(pearsonr(emp_map, hist_map)[0])

        n_conv_warnings = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))

    return {
        "sp_models": sp_models,
        "hist_models": hist_models,
        "ll_sp": ll_sp,
        "ll_hist": ll_hist,
        "ll_gain": ll_hist - ll_sp,
        "corr_sp": corr_sp,
        "corr_hist": corr_hist,
        "hist_coef_raw": hist_coef_raw,
        "n_conv_warnings": int(n_conv_warnings),
    }


def predict_glm_grid_rates(
    sp_models: List,
    grid_centers: np.ndarray,
    arena_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
    dt: float,
) -> np.ndarray:
    """Evaluate fitted spatial GLM firing rates (Hz) across grid_centers -> [M, N]."""
    X_grid = build_spatial_features(grid_centers, arena_bounds)
    M = grid_centers.shape[0]
    N = len(sp_models)
    rates = np.zeros((M, N), dtype=np.float64)
    for i, model in enumerate(sp_models):
        pred_counts = np.clip(model.predict(X_grid), 1e-9, 200.0 * dt)
        rates[:, i] = pred_counts / dt
    return rates


# ---------------------------------------------------------------------------
# Module 3: Phase 2 — Spatial Information Analysis (Train Only)
# ---------------------------------------------------------------------------
def compute_spatial_information(train: DataBundle, n_bins: int = MI_GRID_N) -> Dict[str, np.ndarray]:
    """Compute Skaggs Spatial Information (bits/spike) and discrete MI I(X; S_i) (bits/bin) on train set."""
    (xmin, xmax), (ymin, ymax) = train.arena_bounds
    x_edges = np.linspace(xmin, xmax, n_bins + 1)
    y_edges = np.linspace(ymin, ymax, n_bins + 1)
    flat_idx = pos_to_flat_bin(train.positions, x_edges, y_edges)
    n_states = n_bins * n_bins
    T = train.n_time
    N = train.n_neurons

    occ_counts = np.bincount(flat_idx, minlength=n_states).astype(np.float64)
    p_x = occ_counts / T
    visited = occ_counts > 0

    skaggs = np.zeros(N, dtype=np.float64)
    mi = np.zeros(N, dtype=np.float64)
    s_cat = np.minimum(train.spikes, 2)  # categories {0, 1, 2+}

    for i in range(N):
        y = train.spikes[:, i].astype(np.float64)
        spike_sums = np.bincount(flat_idx, weights=y, minlength=n_states)
        lam_mean = float(np.mean(y) / train.dt)
        if lam_mean > 0:
            lam_k = np.zeros(n_states, dtype=np.float64)
            lam_k[visited] = spike_sums[visited] / (occ_counts[visited] * train.dt)
            pos_mask = visited & (lam_k > 0)
            ratio = lam_k[pos_mask] / lam_mean
            skaggs[i] = float(np.sum(p_x[pos_mask] * ratio * np.log2(ratio)))

        # Discrete mutual information I(X; S_i) in bits/bin with S_i in {0, 1, 2+}
        joint = np.zeros((n_states, 3), dtype=np.float64)
        np.add.at(joint, (flat_idx, s_cat[:, i]), 1.0)
        p_xs = joint / T
        p_s = p_xs.sum(axis=0, keepdims=True)
        p_x_col = p_xs.sum(axis=1, keepdims=True)
        nz = p_xs > 0
        denom = p_x_col @ p_s
        mi[i] = float(np.sum(p_xs[nz] * np.log2(p_xs[nz] / denom[nz])))

    return {
        "skaggs": skaggs,
        "mi": mi,
        "occupancy_frac_visited": float(np.mean(visited)),
    }


# ---------------------------------------------------------------------------
# Module 4: Phase 3 — Neural Manifold Discovery (PCA vs. Isomap, Offline)
# ---------------------------------------------------------------------------
def compute_manifold_analysis(
    bundle: DataBundle,
    n_sub: int = MANIFOLD_N_SUB,
    n_neighbors: int = ISOMAP_NEIGHBORS,
) -> Dict:
    """Offline symmetric Gaussian smoothing + standardization -> 2D PCA vs. 2D Isomap."""
    rates_smooth = smooth_firing_rates_symmetric(bundle.spikes, bundle.dt, MANIFOLD_SMOOTH_SIGMA_BINS)
    X_std = StandardScaler().fit_transform(rates_smooth)

    sub_idx = np.linspace(0, bundle.n_time - 1, n_sub, dtype=int)
    X_sub = X_std[sub_idx]
    pos_sub = bundle.positions[sub_idx]

    pca = PCA(n_components=2, random_state=DETAIL_SEED)
    z_pca = pca.fit_transform(X_sub)
    pca_var = float(np.sum(pca.explained_variance_ratio_))

    isomap = Isomap(n_components=2, n_neighbors=n_neighbors)
    z_iso = isomap.fit_transform(X_sub)

    d_phys = pdist(pos_sub)

    def eval_embedding(Z: np.ndarray) -> Dict:
        trust = float(trustworthiness(X_sub, Z, n_neighbors=n_neighbors))
        d_emb = pdist(Z)
        dist_r, dist_p = spearmanr(d_phys, d_emb)
        mtx1, mtx2, disparity = procrustes(pos_sub, Z)
        return {
            "embedding": Z,
            "pos_proc": mtx1,
            "emb_proc": mtx2,
            "trustworthiness": trust,
            "dist_spearman": float(dist_r),
            "dist_p": float(dist_p),
            "procrustes_disparity": float(disparity),
        }

    return {
        "sub_idx": sub_idx,
        "pos_sub": pos_sub,
        "pca": eval_embedding(z_pca),
        "pca_var_explained": pca_var,
        "isomap": eval_embedding(z_iso),
    }


# ---------------------------------------------------------------------------
# Module 5: Phase 4 — Strictly Causal 2D Decoder Benchmark
# ---------------------------------------------------------------------------
def build_transition_matrix_from_sigma(
    grid_centers: np.ndarray,
    sigma_trans: float,
    uniform_mix: float = 1e-5,
) -> np.ndarray:
    """Build normalized 2D Gaussian transition matrix Tmat [M, M] for a given sigma_trans (cm).

    Includes a tiny uniform_mix (1e-5) floor to prevent numerical underflow during sudden jumps.
    """
    M = grid_centers.shape[0]
    sq_dists = np.sum((grid_centers[:, None, :] - grid_centers[None, :, :]) ** 2, axis=2)
    log_T = -0.5 * sq_dists / (sigma_trans ** 2)
    log_T -= logsumexp(log_T, axis=1, keepdims=True)
    Tmat = np.exp(log_T)
    if uniform_mix > 0.0:
        Tmat = (1.0 - uniform_mix) * Tmat + uniform_mix / M
    return np.ascontiguousarray(Tmat, dtype=np.float64)


def decode_bayesian_grid(
    spikes_test: np.ndarray,
    dt: float,
    rates_hz: np.ndarray,
    grid_centers: np.ndarray,
    Tmat: Optional[np.ndarray] = None,
    temperature: float = 1.0,
    true_pos_test: Optional[np.ndarray] = None,
    x_edges: Optional[np.ndarray] = None,
    y_edges: Optional[np.ndarray] = None,
    return_diagnostics: bool = False,
) -> Dict:
    """Fast vectorized Naive Bayes (Tmat=None) or strictly causal recursive HMM filter.

    Uses tempered Poisson log-likelihood (log_lik / temperature) with overflow/underflow-safe
    per-step normalization and log-sum-exp fallback for extreme outliers.
    """
    T = spikes_test.shape[0]
    M = grid_centers.shape[0]
    mu_mat = np.clip(rates_hz * dt, 1e-10, None)  # [M, N]
    log_mu = np.log(mu_mat)                       # [M, N]
    sum_mu = np.sum(mu_mat, axis=1)               # [M]

    # Full log-likelihood matrix [T, M] in one BLAS matmul, scaled by 1 / temperature
    inv_temp = 1.0 / max(float(temperature), 1e-6)
    log_lik = (spikes_test @ log_mu.T - sum_mu[None, :]) * inv_temp

    if Tmat is None:
        # Fully vectorized memoryless Naive Bayes
        log_p = log_lik - logsumexp(log_lik, axis=1, keepdims=True)
        post_all = np.exp(log_p)
    else:
        # Fast causal forward filter: shift each row's max log-likelihood to 0 -> lik_norm in (0, 1]
        lik_norm = np.exp(log_lik - np.max(log_lik, axis=1, keepdims=True))
        post_all = np.empty((T, M), dtype=np.float64)

        # t = 0: uniform prior
        p0 = lik_norm[0]
        post = p0 / np.sum(p0)
        post_all[0] = post

        for t in range(1, T):
            prior = post @ Tmat
            unnorm = prior * lik_norm[t]
            s = float(np.sum(unnorm))
            if s > 1e-300:
                post = unnorm / s
            else:
                # Exact log-sum-exp fallback
                lp = np.log(np.clip(prior, 1e-300, None)) + log_lik[t]
                lp -= logsumexp(lp)
                post = np.exp(lp)
            post_all[t] = post

    # Vectorized MMSE and MAP across all T steps at once
    pred_mmse = post_all @ grid_centers
    pred_map = grid_centers[np.argmax(post_all, axis=1)]

    out: Dict = {"mmse": pred_mmse, "map": pred_map}
    if return_diagnostics:
        # Vectorized posterior spread: sqrt(E[||x||^2] - ||E[x]||^2)
        gc_sq_norm = np.sum(grid_centers ** 2, axis=1)  # [M]
        exp_sq = post_all @ gc_sq_norm                  # [T]
        sq_exp = np.sum(pred_mmse ** 2, axis=1)         # [T]
        out["post_spread"] = np.sqrt(np.maximum(exp_sq - sq_exp, 0.0))

        if true_pos_test is not None and x_edges is not None and y_edges is not None:
            true_bins = pos_to_flat_bin(true_pos_test, x_edges, y_edges)
            # Vectorized exact 95% HPD credible region membership:
            # A bin b is in the 95% HPD set iff sum_{j: p_j > p_b} p_j < 0.95
            p_true = post_all[np.arange(T), true_bins][:, None]
            mass_strictly_higher = np.sum(np.where(post_all > p_true, post_all, 0.0), axis=1)
            covered_95 = mass_strictly_higher < 0.95
            out["coverage_95"] = float(np.mean(covered_95))
            out["covered_95_mask"] = covered_95

    return out


def tune_bayesian_hyperparams(
    train: DataBundle,
    grid_centers: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    oracle_grid_rates: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """FIX #1: Tune sigma_trans (>= grid_step) and likelihood temperature strictly on internal
    chronological validation split (last 20% of training set). Zero test leakage.
    """
    tr_inner, val_inner = train.split_chronological(1.0 - VAL_WITHIN_TRAIN_FRAC)

    if oracle_grid_rates is None:
        inner_models = fit_spatial_glms_only(tr_inner)
        val_grid_rates = predict_glm_grid_rates(inner_models, grid_centers, train.arena_bounds, train.dt)
    else:
        val_grid_rates = oracle_grid_rates

    # Step 1: Tune sigma_trans minimizing validation RMSE (at temperature=1.0)
    best_sigma = SIGMA_TRANS_CANDIDATES[0]
    best_val_rmse = float("inf")
    tmat_cache: Dict[float, np.ndarray] = {}

    for sig in SIGMA_TRANS_CANDIDATES:
        if sig < DECODE_GRID_STEP:
            continue
        Tmat_c = build_transition_matrix_from_sigma(grid_centers, sig)
        tmat_cache[sig] = Tmat_c
        out_v = decode_bayesian_grid(
            val_inner.spikes, val_inner.dt, val_grid_rates, grid_centers,
            Tmat=Tmat_c, temperature=1.0, return_diagnostics=False,
        )
        rmse_v = compute_spatial_metrics(val_inner.positions, out_v["mmse"])["rmse"]
        if rmse_v < best_val_rmse:
            best_val_rmse = rmse_v
            best_sigma = sig

    # Step 2: Tune likelihood temperature on val_inner to calibrate 95% HPD coverage near 0.95
    # while keeping validation RMSE within 8% of the untempered validation optimum
    best_Tmat = tmat_cache[best_sigma]
    best_temp = 1.0
    best_cov_err = float("inf")
    best_val_cov = 0.0

    for temp in TEMP_CANDIDATES:
        out_v = decode_bayesian_grid(
            val_inner.spikes, val_inner.dt, val_grid_rates, grid_centers,
            Tmat=best_Tmat, temperature=temp,
            true_pos_test=val_inner.positions, x_edges=x_edges, y_edges=y_edges,
            return_diagnostics=True,
        )
        rmse_v = compute_spatial_metrics(val_inner.positions, out_v["mmse"])["rmse"]
        cov_v = out_v["coverage_95"]
        cov_err = abs(cov_v - 0.95)
        if rmse_v <= best_val_rmse * 1.08 and cov_err < best_cov_err:
            best_cov_err = cov_err
            best_temp = temp
            best_val_cov = cov_v

    return {
        "sigma_trans": float(best_sigma),
        "temperature": float(best_temp),
        "val_rmse": float(best_val_rmse),
        "val_cov95": float(best_val_cov),
    }


def fit_ml_decoders(train: DataBundle, seed: int) -> Dict:
    """FIX #2: Fit RidgeCV and MLPRegressor strictly on CAUSALLY filtered training rates."""
    X_tr = smooth_firing_rates_causal(train.spikes, train.dt, CAUSAL_TAU_S)
    y_tr = train.positions

    ridge = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-2, 5, 15)),
    )
    ridge.fit(X_tr, y_tr)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=300,
                early_stopping=True,
                random_state=seed,
            ),
        )
        mlp.fit(X_tr, y_tr)

    return {"ridge": ridge, "mlp": mlp}


def predict_ml_decoder(
    model,
    spikes_test: np.ndarray,
    dt: float,
    arena_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
) -> np.ndarray:
    """Predict 2D position from CAUSALLY filtered test spikes (filtered independently inside test)."""
    X_te = smooth_firing_rates_causal(spikes_test, dt, CAUSAL_TAU_S)
    pred = model.predict(X_te)
    (xmin, xmax), (ymin, ymax) = arena_bounds
    pred[:, 0] = np.clip(pred[:, 0], xmin, xmax)
    pred[:, 1] = np.clip(pred[:, 1], ymin, ymax)
    return pred


# ---------------------------------------------------------------------------
# Module 6: Single-Seed Runner (Phases 1-5)
# ---------------------------------------------------------------------------
def run_single_seed(seed: int, keep_details: bool = False) -> Dict:
    bundle = simulate_dataset(seed)
    train, test = bundle.split_chronological(TRAIN_FRAC)

    # Arena occupancy check (10x10 grid)
    x_e10, y_e10, _, _ = make_grid(bundle.arena_bounds, MI_GRID_N)
    occ_tr = np.bincount(pos_to_flat_bin(train.positions, x_e10, y_e10), minlength=MI_GRID_N ** 2)
    occ_te = np.bincount(pos_to_flat_bin(test.positions, x_e10, y_e10), minlength=MI_GRID_N ** 2)
    occ_frac_tr = float(np.mean(occ_tr > 0))
    occ_frac_te = float(np.mean(occ_te > 0))

    # Phase 1: GLM Encoding
    glm_res = fit_and_eval_glms(train, test)

    # Phase 2: Spatial Information (Train only)
    info_res = compute_spatial_information(train, MI_GRID_N)
    sigma_true = bundle.true_params["sigma"]
    sp_r_skaggs, sp_p_skaggs = spearmanr(sigma_true, info_res["skaggs"])
    sp_r_mi, sp_p_mi = spearmanr(sigma_true, info_res["mi"])

    # Phase 3: Manifold (offline symmetric smoothing, seed 0 only)
    manifold_res = compute_manifold_analysis(bundle) if keep_details else None

    # Phase 4: Decoder Benchmark (25x25 grid, strictly causal online decoders)
    x_edges, y_edges, grid_centers, _ = make_grid(bundle.arena_bounds, DECODE_GRID_N)
    fitted_grid_rates = predict_glm_grid_rates(glm_res["sp_models"], grid_centers, bundle.arena_bounds, bundle.dt)
    oracle_grid_rates = compute_spatial_rates(grid_centers, bundle.true_params)

    # Validation-tuned sigma_trans & posterior temperature (strictly within train)
    bf_hp = tune_bayesian_hyperparams(train, grid_centers, x_edges, y_edges, oracle_grid_rates=None)
    or_hp = tune_bayesian_hyperparams(train, grid_centers, x_edges, y_edges, oracle_grid_rates=oracle_grid_rates)

    Tmat_bf = build_transition_matrix_from_sigma(grid_centers, bf_hp["sigma_trans"])
    Tmat_or = build_transition_matrix_from_sigma(grid_centers, or_hp["sigma_trans"])

    # Evaluate Bayesian decoders on held-out test set
    nb_out = decode_bayesian_grid(
        test.spikes, test.dt, fitted_grid_rates, grid_centers,
        Tmat=None, temperature=1.0,
        true_pos_test=test.positions, x_edges=x_edges, y_edges=y_edges,
        return_diagnostics=True,
    )
    bf_out = decode_bayesian_grid(
        test.spikes, test.dt, fitted_grid_rates, grid_centers,
        Tmat=Tmat_bf, temperature=bf_hp["temperature"],
        true_pos_test=test.positions, x_edges=x_edges, y_edges=y_edges,
        return_diagnostics=True,
    )
    or_out = decode_bayesian_grid(
        test.spikes, test.dt, oracle_grid_rates, grid_centers,
        Tmat=Tmat_or, temperature=or_hp["temperature"],
        true_pos_test=test.positions, x_edges=x_edges, y_edges=y_edges,
        return_diagnostics=True,
    )

    # Strictly causal Ridge & MLP decoders (fitted once on train, reused in Phase 5)
    ml_models = fit_ml_decoders(train, seed)
    pred_ridge = predict_ml_decoder(ml_models["ridge"], test.spikes, test.dt, bundle.arena_bounds)
    pred_mlp = predict_ml_decoder(ml_models["mlp"], test.spikes, test.dt, bundle.arena_bounds)

    metrics = {
        "Naive Bayes (Fitted)": {
            **compute_spatial_metrics(test.positions, nb_out["mmse"]),
            "coverage_95": nb_out["coverage_95"],
            "spread_cm": float(np.mean(nb_out["post_spread"])),
        },
        "Bayesian Filter (Fitted, MMSE)": {
            **compute_spatial_metrics(test.positions, bf_out["mmse"]),
            "coverage_95": bf_out["coverage_95"],
            "spread_cm": float(np.mean(bf_out["post_spread"])),
        },
        "Bayesian Filter (Fitted, MAP)": {
            **compute_spatial_metrics(test.positions, bf_out["map"]),
            "coverage_95": np.nan,
            "spread_cm": np.nan,
        },
        "Bayesian Filter (Oracle, MMSE)": {
            **compute_spatial_metrics(test.positions, or_out["mmse"]),
            "coverage_95": or_out["coverage_95"],
            "spread_cm": float(np.mean(or_out["post_spread"])),
        },
        "Ridge Linear (Causal)": {
            **compute_spatial_metrics(test.positions, pred_ridge),
            "coverage_95": np.nan,
            "spread_cm": np.nan,
        },
        "MLP Nonlinear (Causal)": {
            **compute_spatial_metrics(test.positions, pred_mlp),
            "coverage_95": np.nan,
            "spread_cm": np.nan,
        },
    }

    has_nan_inf = bool(
        np.isnan(fitted_grid_rates).any() or np.isinf(fitted_grid_rates).any()
        or np.isnan(bf_out["mmse"]).any() or np.isnan(pred_ridge).any() or np.isnan(pred_mlp).any()
    )

    # Phase 5A: BCI Neuron Pruning (ranked strictly on train Skaggs MI; reuses fitted_grid_rates & Tmat_bf)
    mi_order = np.argsort(info_res["skaggs"])[::-1]
    rng_prune = np.random.default_rng(1000 + seed)
    prune_rows = []
    for frac in PRUNE_FRACS:
        k = max(1, int(round(frac * bundle.n_neurons)))
        subsets = {
            "MI-Guided": mi_order[:k],
            "Random": rng_prune.choice(bundle.n_neurons, size=k, replace=False),
            "Reverse-MI": mi_order[-k:],
        }
        for strat, idx in subsets.items():
            out_p = decode_bayesian_grid(
                test.spikes[:, idx], test.dt, fitted_grid_rates[:, idx], grid_centers,
                Tmat=Tmat_bf, temperature=bf_hp["temperature"], return_diagnostics=False,
            )
            rmse_p = compute_spatial_metrics(test.positions, out_p["mmse"])["rmse"]
            prune_rows.append({"seed": seed, "frac": frac, "n_neurons": k, "strategy": strat, "rmse": rmse_p})

    # Phase 5B: Representational Drift Robustness (ZERO retraining — reuses Phase 4 models)
    drift_rows = []
    for d in DRIFT_MAGS:
        if d == 0.0:
            spikes_d = test.spikes
        else:
            rng_d = np.random.default_rng(2000 + seed * 100 + int(d))
            angles = rng_d.uniform(0.0, 2.0 * np.pi, size=bundle.n_neurons)
            shifts = np.column_stack([d * np.cos(angles), d * np.sin(angles)])
            drifted_mu = np.clip(bundle.true_params["mu"] + shifts, 0.0, ARENA_SIZE)
            drifted_params = {**bundle.true_params, "mu": drifted_mu}
            spikes_d = simulate_spikes_sequential(test.positions, test.dt, drifted_params, rng_d)

        nb_d = decode_bayesian_grid(spikes_d, test.dt, fitted_grid_rates, grid_centers, Tmat=None)["mmse"]
        bf_d = decode_bayesian_grid(spikes_d, test.dt, fitted_grid_rates, grid_centers, Tmat=Tmat_bf, temperature=bf_hp["temperature"])["mmse"]
        rg_d = predict_ml_decoder(ml_models["ridge"], spikes_d, test.dt, bundle.arena_bounds)
        ml_d = predict_ml_decoder(ml_models["mlp"], spikes_d, test.dt, bundle.arena_bounds)

        for name, yhat in [
            ("Bayesian Filter (Fitted)", bf_d),
            ("Naive Bayes (Fitted)", nb_d),
            ("Ridge Linear (Causal)", rg_d),
            ("MLP Nonlinear (Causal)", ml_d),
        ]:
            drift_rows.append({
                "seed": seed, "drift_cm": d, "decoder": name,
                "rmse": compute_spatial_metrics(test.positions, yhat)["rmse"],
            })

    # Phase 5C: Background Noise Injection (ZERO retraining — reuses Phase 4 models)
    noise_rows = []
    for hz in NOISE_RATES_HZ:
        if hz == 0.0:
            spikes_n = test.spikes
        else:
            rng_n = np.random.default_rng(3000 + seed * 100 + int(hz))
            spikes_n = test.spikes + rng_n.poisson(hz * test.dt, size=test.spikes.shape).astype(np.int32)

        nb_n = decode_bayesian_grid(spikes_n, test.dt, fitted_grid_rates, grid_centers, Tmat=None)["mmse"]
        bf_n = decode_bayesian_grid(spikes_n, test.dt, fitted_grid_rates, grid_centers, Tmat=Tmat_bf, temperature=bf_hp["temperature"])["mmse"]
        rg_n = predict_ml_decoder(ml_models["ridge"], spikes_n, test.dt, bundle.arena_bounds)
        ml_n = predict_ml_decoder(ml_models["mlp"], spikes_n, test.dt, bundle.arena_bounds)

        for name, yhat in [
            ("Bayesian Filter (Fitted)", bf_n),
            ("Naive Bayes (Fitted)", nb_n),
            ("Ridge Linear (Causal)", rg_n),
            ("MLP Nonlinear (Causal)", ml_n),
        ]:
            noise_rows.append({
                "seed": seed, "noise_hz": hz, "decoder": name,
                "rmse": compute_spatial_metrics(test.positions, yhat)["rmse"],
            })

    result = {
        "seed": seed,
        "metadata": bundle.metadata,
        "occ_frac_tr": occ_frac_tr,
        "occ_frac_te": occ_frac_te,
        "glm_summary": {
            "ll_sp_mean": float(np.mean(glm_res["ll_sp"])),
            "ll_hist_mean": float(np.mean(glm_res["ll_hist"])),
            "ll_gain_mean": float(np.mean(glm_res["ll_gain"])),
            "corr_sp_mean": float(np.mean(glm_res["corr_sp"])),
            "corr_hist_mean": float(np.mean(glm_res["corr_hist"])),
            "hist_coef_raw_mean": float(np.mean(glm_res["hist_coef_raw"])),
            "n_conv_warnings": glm_res["n_conv_warnings"],
        },
        "info_summary": {
            "skaggs_mean": float(np.mean(info_res["skaggs"])),
            "mi_mean": float(np.mean(info_res["mi"])),
            "spearman_sigma_skaggs_r": float(sp_r_skaggs),
            "spearman_sigma_skaggs_p": float(sp_p_skaggs),
            "spearman_sigma_mi_r": float(sp_r_mi),
            "spearman_sigma_mi_p": float(sp_p_mi),
        },
        "bf_hp": bf_hp,
        "or_hp": or_hp,
        "metrics": metrics,
        "has_nan_inf": has_nan_inf,
        "prune_rows": prune_rows,
        "drift_rows": drift_rows,
        "noise_rows": noise_rows,
    }

    if keep_details:
        result["details"] = {
            "bundle": bundle,
            "train": train,
            "test": test,
            "glm_res": glm_res,
            "info_res": info_res,
            "manifold_res": manifold_res,
            "nb_out": nb_out,
            "bf_out": bf_out,
            "or_out": or_out,
            "pred_ridge": pred_ridge,
            "pred_mlp": pred_mlp,
            "grid_centers": grid_centers,
        }

    return result


# ---------------------------------------------------------------------------
# Module 7: Publication-Quality Figures (PNG 300 DPI + PDF, Clean Annotations)
# ---------------------------------------------------------------------------
def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(os.path.join(OUTPUT_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUTPUT_DIR, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig1_encoding_and_info(detail_run: Dict) -> None:
    d = detail_run["details"]
    bundle: DataBundle = d["bundle"]
    test: DataBundle = d["test"]
    glm_res = d["glm_res"]
    info_res = d["info_res"]

    fig = plt.figure(figsize=(13.6, 9.4))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.05, 1.05], hspace=0.40, wspace=0.35)

    # (a) 2D Trajectory & Occupancy Heatmap (15x15)
    ax_a = fig.add_subplot(gs[0, 0])
    occ_2d, _, _ = np.histogram2d(
        bundle.positions[:, 0], bundle.positions[:, 1], bins=GLM_GRID_N, range=[[0, ARENA_SIZE], [0, ARENA_SIZE]]
    )
    im = ax_a.imshow(
        (occ_2d * bundle.dt).T, origin="lower", extent=[0, ARENA_SIZE, 0, ARENA_SIZE],
        cmap="Blues", alpha=0.88, aspect="equal",
    )
    ax_a.plot(bundle.positions[:1200, 0], bundle.positions[:1200, 1], color=PALETTE["black"], lw=0.45, alpha=0.50, label="First 60 s")
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
    cbar.set_label("Occupancy (s)", fontsize=8.5)
    ax_a.set_xlabel("X Position (cm)")
    ax_a.set_ylabel("Y Position (cm)")
    ax_a.set_title("(a) 2D Arena Trajectory & Occupancy")
    ax_a.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    # (b) 3 Example Neurons: Empirical vs Fitted Spatial GLM 2D Rate Maps (15x15)
    order = np.argsort(info_res["skaggs"])[::-1]
    ex_ids = [int(order[1]), int(order[len(order) // 2]), int(order[-3])]
    emp_maps, _ = compute_empirical_rate_maps(test.positions, test.spikes, test.dt, test.arena_bounds, GLM_GRID_N)
    _, _, gc_glm, _ = make_grid(test.arena_bounds, GLM_GRID_N)
    glm_maps_flat = predict_glm_grid_rates(glm_res["sp_models"], gc_glm, test.arena_bounds, test.dt)
    glm_maps = glm_maps_flat.T.reshape(bundle.n_neurons, GLM_GRID_N, GLM_GRID_N)

    gs_b = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[0, 1:], hspace=0.32, wspace=0.18)
    for col, nid in enumerate(ex_ids):
        vmax = float(np.nanpercentile(np.concatenate([emp_maps[nid].ravel(), glm_maps[nid].ravel()]), 99))
        vmax = max(vmax, 1.0)
        ax_emp = fig.add_subplot(gs_b[0, col])
        ax_emp.imshow(emp_maps[nid].T, origin="lower", extent=[0, ARENA_SIZE, 0, ARENA_SIZE],
                      cmap="viridis", vmin=0, vmax=vmax, aspect="equal")
        ax_emp.set_title(f"Cell {nid} ($\\sigma$={bundle.true_params['sigma'][nid]:.1f} cm)\nEmpirical ({GLM_GRID_N}×{GLM_GRID_N})", fontsize=8.3)
        ax_emp.set_xticks([]); ax_emp.set_yticks([])

        ax_mod = fig.add_subplot(gs_b[1, col])
        ax_mod.imshow(glm_maps[nid].T, origin="lower", extent=[0, ARENA_SIZE, 0, ARENA_SIZE],
                      cmap="viridis", vmin=0, vmax=vmax, aspect="equal")
        ax_mod.set_title(f"GLM ($r$={glm_res['corr_sp'][nid]:.2f})", fontsize=8.3)
        ax_mod.set_xticks([0, 50, 100]); ax_mod.set_yticks([0, 50, 100] if col == 0 else [])
        if col == 0:
            ax_mod.set_ylabel("Y (cm)", fontsize=8)
        ax_mod.set_xlabel("X (cm)", fontsize=8)

    # (c) Skaggs Spatial Information Bar Chart
    ax_c = fig.add_subplot(gs[1, :2])
    sk_sorted = info_res["skaggs"][order]
    colors_c = [PALETTE["blue"] if i < 15 else (PALETTE["sky"] if i < 35 else PALETTE["gray"]) for i in range(len(sk_sorted))]
    ax_c.bar(np.arange(len(sk_sorted)), sk_sorted, color=colors_c, width=0.82, edgecolor="none")
    ax_c.axhline(np.mean(sk_sorted), color=PALETTE["vermilion"], ls="--", lw=1.2,
                 label=f"Mean = {np.mean(sk_sorted):.2f} bits/spike")
    ax_c.set_xlabel("Neuron Rank (Sorted by Skaggs Information, Train Set)")
    ax_c.set_ylabel("Skaggs Spatial Information (bits/spike)")
    ax_c.set_title("(c) Heterogeneous Spatial Information Across 50 Place Cells")
    ax_c.set_xlim(-0.8, len(sk_sorted) - 0.2)
    ax_c.set_ylim(0, float(np.max(sk_sorted)) * 1.15)
    ax_c.legend(loc="upper right", framealpha=0.85)

    # (d) Scatter: True Place-Field Width sigma_i vs Skaggs Information (with upper headroom for annotation)
    ax_d = fig.add_subplot(gs[1, 2])
    sig = bundle.true_params["sigma"]
    sk = info_res["skaggs"]
    r_sp, p_sp = spearmanr(sig, sk)
    sc = ax_d.scatter(sig, sk, c=info_res["mi"], cmap="plasma", s=44, edgecolors="white", linewidth=0.5, alpha=0.90)
    z_fit = np.polyfit(sig, sk, 1)
    xs_line = np.linspace(sig.min(), sig.max(), 100)
    ax_d.plot(xs_line, np.polyval(z_fit, xs_line), color=PALETTE["black"], ls="--", lw=1.2)
    cbar_d = fig.colorbar(sc, ax=ax_d, fraction=0.046, pad=0.04)
    cbar_d.set_label("Discrete MI (bits/bin)", fontsize=8.0)
    ax_d.set_xlabel("True Place-Field Width $\\sigma_i$ (cm)")
    ax_d.set_ylabel("Skaggs Information (bits/spike)")
    ax_d.set_title("(d) Field Width vs. Spatial Information")
    ax_d.set_ylim(0, float(np.max(sk)) * 1.24)
    ax_d.text(
        0.96, 0.96, f"Spearman $\\rho$ = {r_sp:.3f}\n$p$ = {p_sp:.2e}",
        transform=ax_d.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#D0D7DE", alpha=0.85),
    )

    fig.suptitle("Phase 1 & 2: 2D Hippocampal Place-Cell Encoding & Spatial Information (Seed 0)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    save_fig(fig, "fig1_encoding_and_info")


def make_fig2_neural_manifold(detail_run: Dict) -> None:
    mres = detail_run["details"]["manifold_res"]
    pos_sub = mres["pos_sub"]
    color_x = pos_sub[:, 0]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7), gridspec_kw={"wspace": 0.30})

    # (a) True physical arena
    sc0 = axes[0].scatter(pos_sub[:, 0], pos_sub[:, 1], c=color_x, cmap="viridis", s=10, alpha=0.82)
    axes[0].set_title("(a) True 2D Arena Trajectory\n(1,200 Subsampled Time Points)")
    axes[0].set_xlabel("X Position (cm)")
    axes[0].set_ylabel("Y Position (cm)")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlim(0, ARENA_SIZE); axes[0].set_ylim(0, ARENA_SIZE)

    # (b) 2D PCA Procrustes-aligned (metrics placed cleanly below via extra y-margin)
    pca_info = mres["pca"]
    axes[1].scatter(pca_info["emb_proc"][:, 0], pca_info["emb_proc"][:, 1], c=color_x, cmap="viridis", s=10, alpha=0.82)
    axes[1].set_title(f"(b) 2D PCA (Procrustes-Aligned)\nVar. Explained: {mres['pca_var_explained']*100:.1f}%")
    axes[1].set_xlabel("Aligned Dim 1")
    axes[1].set_ylabel("Aligned Dim 2")
    axes[1].set_aspect("equal", adjustable="box")
    ymin_p, ymax_p = axes[1].get_ylim()
    axes[1].set_ylim(ymin_p - 0.32 * (ymax_p - ymin_p), ymax_p + 0.05 * (ymax_p - ymin_p))
    axes[1].text(
        0.50, 0.03,
        f"Trust.: {pca_info['trustworthiness']:.3f} | Dist. $\\rho$: {pca_info['dist_spearman']:.3f} | Disp.: {pca_info['procrustes_disparity']:.3f}",
        transform=axes[1].transAxes, ha="center", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D0D7DE", alpha=0.85),
    )

    # (c) 2D Isomap Procrustes-aligned
    iso_info = mres["isomap"]
    axes[2].scatter(iso_info["emb_proc"][:, 0], iso_info["emb_proc"][:, 1], c=color_x, cmap="viridis", s=10, alpha=0.82)
    axes[2].set_title(f"(c) 2D Isomap (Procrustes-Aligned)\n$k$ = {ISOMAP_NEIGHBORS} Neighbors")
    axes[2].set_xlabel("Aligned Dim 1")
    axes[2].set_ylabel("Aligned Dim 2")
    axes[2].set_aspect("equal", adjustable="box")
    ymin_i, ymax_i = axes[2].get_ylim()
    axes[2].set_ylim(ymin_i - 0.32 * (ymax_i - ymin_i), ymax_i + 0.05 * (ymax_i - ymin_i))
    axes[2].text(
        0.50, 0.03,
        f"Trust.: {iso_info['trustworthiness']:.3f} | Dist. $\\rho$: {iso_info['dist_spearman']:.3f} | Disp.: {iso_info['procrustes_disparity']:.3f}",
        transform=axes[2].transAxes, ha="center", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D0D7DE", alpha=0.85),
    )

    cbar = fig.colorbar(sc0, ax=axes, fraction=0.022, pad=0.025)
    cbar.set_label("True X Position (cm)", fontsize=9)

    fig.suptitle("Phase 3: Neural Manifold Discovery — Linear PCA vs. Nonlinear Isomap (Seed 0, Offline Smoothed)",
                 fontsize=12.0, fontweight="bold", y=1.01)
    save_fig(fig, "fig2_neural_manifold")


def make_fig3_decoder_benchmark(detail_run: Dict, all_runs: List[Dict], wilcoxon_res: Dict) -> None:
    d = detail_run["details"]
    pos_te = d["test"].positions
    dt = d["test"].dt
    n_20s = int(round(20.0 / dt))  # 400 bins = 20 s

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4), gridspec_kw={"hspace": 0.36, "wspace": 0.28})

    # (a) 20-second 2D decoded trajectory overlay
    ax_a = axes[0, 0]
    sl = slice(120, 120 + n_20s)
    ax_a.plot(pos_te[sl, 0], pos_te[sl, 1], color=PALETTE["black"], lw=2.0, label="True Trajectory", zorder=4)
    ax_a.plot(d["bf_out"]["mmse"][sl, 0], d["bf_out"]["mmse"][sl, 1], color=PALETTE["blue"], lw=1.4, alpha=0.9, label="Bayesian Filter (Fitted)", zorder=3)
    ax_a.plot(d["pred_mlp"][sl, 0], d["pred_mlp"][sl, 1], color=PALETTE["orange"], lw=1.1, ls="--", alpha=0.85, label="MLP (Causal)", zorder=2)
    ax_a.plot(d["pred_ridge"][sl, 0], d["pred_ridge"][sl, 1], color=PALETTE["vermilion"], lw=1.0, ls=":", alpha=0.80, label="Ridge (Causal)", zorder=1)
    ax_a.scatter(pos_te[sl.start, 0], pos_te[sl.start, 1], color=PALETTE["green"], s=55, marker="o", zorder=5, label="Start")
    ax_a.set_xlabel("X Position (cm)")
    ax_a.set_ylabel("Y Position (cm)")
    ax_a.set_title("(a) 20-Second Held-Out Trajectory Decoding (Seed 0)")
    ax_a.set_xlim(0, ARENA_SIZE); ax_a.set_ylim(0, ARENA_SIZE)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.legend(loc="best", fontsize=7.4, framealpha=0.85)

    # (b) Multi-seed RMSE bar chart (Mean ± SD + significance stars)
    ax_b = axes[0, 1]
    order_names = [
        "Bayesian Filter (Oracle, MMSE)",
        "Bayesian Filter (Fitted, MMSE)",
        "Naive Bayes (Fitted)",
        "MLP Nonlinear (Causal)",
        "Ridge Linear (Causal)",
    ]
    short_labels = ["Oracle\n(Upper)", "Bayesian\nFilter", "Naive\nBayes", "MLP\n(Causal)", "Ridge\n(Causal)"]
    bar_colors = [PALETTE["gray"], PALETTE["blue"], PALETTE["sky"], PALETTE["orange"], PALETTE["vermilion"]]

    means = [np.mean([r["metrics"][n]["rmse"] for r in all_runs]) for n in order_names]
    sds = [np.std([r["metrics"][n]["rmse"] for r in all_runs], ddof=1) for n in order_names]
    xs = np.arange(len(order_names))
    ax_b.bar(xs, means, yerr=sds, capsize=4, color=bar_colors, edgecolor="white", width=0.64, error_kw={"lw": 1.2})
    for i, (m, s) in enumerate(zip(means, sds)):
        ax_b.text(i, m + s + 0.35, f"{m:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    star_map = {
        2: p_to_stars(wilcoxon_res["Naive Bayes (Fitted)"]["p"]),
        3: p_to_stars(wilcoxon_res["MLP Nonlinear (Causal)"]["p"]),
        4: p_to_stars(wilcoxon_res["Ridge Linear (Causal)"]["p"]),
    }
    y_top = max(m + s for m, s in zip(means, sds))
    step_h = max(1.6, 0.11 * y_top)
    y_base = y_top + step_h * 1.15
    for step, idx in enumerate([2, 3, 4]):
        y_line = y_base + step * step_h
        ax_b.plot([1, 1, idx, idx], [y_line - 0.25 * step_h, y_line, y_line, y_line - 0.25 * step_h],
                  color=PALETTE["black"], lw=0.85)
        ax_b.text(0.5 * (1 + idx), y_line + 0.05 * step_h, star_map[idx],
                  ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(short_labels, fontsize=8.1)
    ax_b.set_ylabel("Held-Out Test RMSE (cm)")
    ax_b.set_title("(b) 10-Seed Causal Decoder Benchmark (Mean ± SD)")
    ax_b.set_ylim(0, y_base + 3.6 * step_h)

    # (c) Empirical CDF of Euclidean Decoding Error (Seed 0)
    ax_c = axes[1, 0]
    cdf_models = [
        ("Bayesian Filter (Oracle)", np.linalg.norm(pos_te - d["or_out"]["mmse"], axis=1), PALETTE["gray"], "-"),
        ("Bayesian Filter (Fitted)", np.linalg.norm(pos_te - d["bf_out"]["mmse"], axis=1), PALETTE["blue"], "-"),
        ("Naive Bayes (Fitted)", np.linalg.norm(pos_te - d["nb_out"]["mmse"], axis=1), PALETTE["sky"], "--"),
        ("MLP (Causal)", np.linalg.norm(pos_te - d["pred_mlp"], axis=1), PALETTE["orange"], "-."),
        ("Ridge (Causal)", np.linalg.norm(pos_te - d["pred_ridge"], axis=1), PALETTE["vermilion"], ":"),
    ]
    for label, err, col, ls in cdf_models:
        s_err = np.sort(err)
        probs = np.linspace(0, 1, len(s_err))
        ax_c.plot(s_err, probs, color=col, ls=ls, lw=1.6, label=label)
    ax_c.axhline(0.5, color="#CCCCCC", lw=0.8, ls="--")
    ax_c.axhline(0.9, color="#CCCCCC", lw=0.8, ls="--")
    ax_c.set_xlim(0, 42)
    ax_c.set_xlabel("Euclidean Decoding Error (cm)")
    ax_c.set_ylabel("Cumulative Probability (CDF)")
    ax_c.set_title("(c) Empirical Error CDF on Held-Out Test Set")
    ax_c.legend(loc="lower right", fontsize=7.6, framealpha=0.85)

    # (d) Bayesian Uncertainty Calibration & Error-vs-Spread (with clean headroom)
    ax_d = axes[1, 1]
    err_bf = np.linalg.norm(pos_te - d["bf_out"]["mmse"], axis=1)
    spread_bf = d["bf_out"]["post_spread"]
    r_eu, _ = spearmanr(spread_bf, err_bf)
    cov_10 = [r["metrics"]["Bayesian Filter (Fitted, MMSE)"]["coverage_95"] for r in all_runs]

    ax_d.scatter(spread_bf, err_bf, s=7, alpha=0.22, color=PALETTE["blue"], edgecolors="none")
    bins = np.quantile(spread_bf, np.linspace(0, 1, 11))
    bx, by = [], []
    for j in range(len(bins) - 1):
        mask = (spread_bf >= bins[j]) & (spread_bf <= bins[j + 1])
        if np.sum(mask) > 5:
            bx.append(np.mean(spread_bf[mask]))
            by.append(np.mean(err_bf[mask]))
    ax_d.plot(bx, by, "o-", color=PALETTE["vermilion"], lw=1.8, markersize=4.5, label="Binned Mean Error")
    xmax_d = float(np.percentile(spread_bf, 99)) * 1.08
    ymax_d = float(max(np.percentile(err_bf, 98), xmax_d)) * 1.25
    ax_d.plot([0, min(xmax_d, ymax_d)], [0, min(xmax_d, ymax_d)], color=PALETTE["black"], ls="--", lw=1.0, label="y = x Reference")
    ax_d.set_xlim(0, xmax_d)
    ax_d.set_ylim(0, ymax_d)
    ax_d.set_xlabel("Posterior Spread (cm)")
    ax_d.set_ylabel("Actual Euclidean Error (cm)")
    ax_d.set_title("(d) Calibrated Bayesian Uncertainty (Seed 0)")
    ax_d.legend(loc="upper left", fontsize=7.6, framealpha=0.85)
    ax_d.text(
        0.96, 0.96,
        f"10-Seed 95% HPD Cov.:\n{np.mean(cov_10)*100:.1f}% ± {np.std(cov_10, ddof=1)*100:.1f}%\n"
        f"Error–Spread $\\rho$ = {r_eu:.3f}",
        transform=ax_d.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#D0D7DE", alpha=0.85),
    )

    fig.suptitle("Phase 4: Strictly Causal 2D Decoder Benchmark & Calibrated Uncertainty (10 Seeds)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    save_fig(fig, "fig3_decoder_benchmark")


def make_fig4_stress_tests(df_prune: pd.DataFrame, df_drift: pd.DataFrame, df_noise: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6), gridspec_kw={"wspace": 0.28})

    # (a) BCI Neuron Pruning
    ax_a = axes[0]
    for strat, col, marker in [
        ("MI-Guided", PALETTE["green"], "o"),
        ("Random", PALETTE["blue"], "s"),
        ("Reverse-MI", PALETTE["vermilion"], "^"),
    ]:
        sub = df_prune[df_prune["strategy"] == strat].groupby("n_neurons")["rmse"].agg(["mean", "std"]).sort_index()
        x = sub.index.values
        m = sub["mean"].values
        s = sub["std"].values
        ax_a.plot(x, m, marker=marker, color=col, lw=1.8, markersize=5.2, label=strat)
        ax_a.fill_between(x, m - s, m + s, color=col, alpha=0.15)
    ax_a.invert_xaxis()
    ax_a.set_xlabel("Neurons Retained (out of 50)")
    ax_a.set_ylabel("Held-Out Test RMSE (cm)")
    ax_a.set_title("(a) Exp A: BCI Neuron Pruning\n(Bayesian Filter, Mean ± SD)")
    ax_a.set_xticks([50, 40, 30, 20, 10])
    ax_a.legend(loc="upper left", fontsize=7.8, framealpha=0.85)

    # (b) Representational Drift
    ax_b = axes[1]
    dec_styles = [
        ("Bayesian Filter (Fitted)", PALETTE["blue"], "o", "-"),
        ("Naive Bayes (Fitted)", PALETTE["sky"], "s", "--"),
        ("MLP Nonlinear (Causal)", PALETTE["orange"], "^", "-."),
        ("Ridge Linear (Causal)", PALETTE["vermilion"], "D", ":"),
    ]
    for dec, col, marker, ls in dec_styles:
        sub = df_drift[df_drift["decoder"] == dec].groupby("drift_cm")["rmse"].agg(["mean", "std"]).sort_index()
        x = sub.index.values
        m = sub["mean"].values
        s = sub["std"].values
        ax_b.plot(x, m, marker=marker, ls=ls, color=col, lw=1.8, markersize=4.8, label=dec)
        ax_b.fill_between(x, m - s, m + s, color=col, alpha=0.13)
    ax_b.set_xlabel("Place-Field Drift Magnitude $d$ (cm)")
    ax_b.set_ylabel("Held-Out Test RMSE (cm)")
    ax_b.set_title("(b) Exp B: Representational Drift\n(No Retraining, Mean ± SD)")
    ax_b.set_xticks(DRIFT_MAGS)
    ax_b.legend(loc="upper left", fontsize=7.4, framealpha=0.85)

    # (c) Background Noise Injection
    ax_c = axes[2]
    for dec, col, marker, ls in dec_styles:
        sub = df_noise[df_noise["decoder"] == dec].groupby("noise_hz")["rmse"].agg(["mean", "std"]).sort_index()
        x = sub.index.values
        m = sub["mean"].values
        s = sub["std"].values
        ax_c.plot(x, m, marker=marker, ls=ls, color=col, lw=1.8, markersize=4.8, label=dec)
        ax_c.fill_between(x, m - s, m + s, color=col, alpha=0.13)
    ax_c.set_xlabel("Injected Poisson Noise Rate (Hz/neuron)")
    ax_c.set_ylabel("Held-Out Test RMSE (cm)")
    ax_c.set_title("(c) Exp C: Background Noise Injection\n(No Retraining, Mean ± SD)")
    ax_c.set_xticks(NOISE_RATES_HZ)
    ax_c.legend(loc="upper left", fontsize=7.4, framealpha=0.85)

    fig.suptitle("Phase 5: Multi-Seed Robustness & Stress-Test Experiments (10 Independent Seeds)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    save_fig(fig, "fig4_stress_tests")


# ---------------------------------------------------------------------------
# Tables & Dynamic Diagnostic Feedback Report
# ---------------------------------------------------------------------------
def build_tables_and_report(
    all_runs: List[Dict],
    detail_run: Dict,
    timings: Dict[str, float],
) -> str:
    # --- Table 1: Decoder Benchmark ---
    decoder_names = [
        "Bayesian Filter (Oracle, MMSE)",
        "Bayesian Filter (Fitted, MMSE)",
        "Bayesian Filter (Fitted, MAP)",
        "Naive Bayes (Fitted)",
        "MLP Nonlinear (Causal)",
        "Ridge Linear (Causal)",
    ]
    bf_rmses = np.array([r["metrics"]["Bayesian Filter (Fitted, MMSE)"]["rmse"] for r in all_runs])
    wilcoxon_res: Dict[str, Dict[str, float]] = {}
    t1_rows = []
    for name in decoder_names:
        rmses = np.array([r["metrics"][name]["rmse"] for r in all_runs])
        meds = np.array([r["metrics"][name]["median_error"] for r in all_runs])
        r2s = np.array([r["metrics"][name]["r2"] for r in all_runs])
        covs = np.array([r["metrics"][name]["coverage_95"] for r in all_runs])
        spreads = np.array([r["metrics"][name]["spread_cm"] for r in all_runs])

        if name in ["Naive Bayes (Fitted)", "MLP Nonlinear (Causal)", "Ridge Linear (Causal)"]:
            stat, pval = safe_wilcoxon(bf_rmses, rmses)
            wilcoxon_res[name] = {
                "stat": stat,
                "p": pval,
                "delta_mean": float(np.mean(bf_rmses - rmses)),  # negative => BF lower RMSE
            }
            p_str = f"{pval:.4e}"
        else:
            p_str = "—"

        t1_rows.append({
            "Decoder": name,
            "RMSE_mean_cm": float(np.mean(rmses)),
            "RMSE_sd_cm": float(np.std(rmses, ddof=1)),
            "Median_Err_mean_cm": float(np.mean(meds)),
            "Median_Err_sd_cm": float(np.std(meds, ddof=1)),
            "R2_mean": float(np.mean(r2s)),
            "R2_sd": float(np.std(r2s, ddof=1)),
            "Coverage95_mean": float(np.nanmean(covs)) if not np.all(np.isnan(covs)) else np.nan,
            "Coverage95_sd": float(np.nanstd(covs, ddof=1)) if not np.all(np.isnan(covs)) else np.nan,
            "Spread_mean_cm": float(np.nanmean(spreads)) if not np.all(np.isnan(spreads)) else np.nan,
            "Wilcoxon_p_vs_BF_Fitted": p_str,
        })
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(os.path.join(TABLES_DIR, "table1_decoder_benchmark.csv"), index=False)

    # --- Table 2: Pruning Ablation ---
    df_prune_raw = pd.DataFrame([row for r in all_runs for row in r["prune_rows"]])
    df_t2 = (
        df_prune_raw.groupby(["frac", "n_neurons", "strategy"])["rmse"]
        .agg(RMSE_mean_cm="mean", RMSE_sd_cm="std")
        .reset_index()
        .sort_values(["frac", "strategy"], ascending=[False, True])
    )
    df_t2.to_csv(os.path.join(TABLES_DIR, "table2_pruning_ablation.csv"), index=False)

    # --- Table 3: Drift Robustness ---
    df_drift_raw = pd.DataFrame([row for r in all_runs for row in r["drift_rows"]])
    df_t3 = (
        df_drift_raw.groupby(["drift_cm", "decoder"])["rmse"]
        .agg(RMSE_mean_cm="mean", RMSE_sd_cm="std")
        .reset_index()
        .sort_values(["drift_cm", "decoder"])
    )
    df_t3.to_csv(os.path.join(TABLES_DIR, "table3_drift_robustness.csv"), index=False)

    # --- Table 4: Noise Robustness ---
    df_noise_raw = pd.DataFrame([row for r in all_runs for row in r["noise_rows"]])
    df_t4 = (
        df_noise_raw.groupby(["noise_hz", "decoder"])["rmse"]
        .agg(RMSE_mean_cm="mean", RMSE_sd_cm="std")
        .reset_index()
        .sort_values(["noise_hz", "decoder"])
    )
    df_t4.to_csv(os.path.join(TABLES_DIR, "table4_noise_robustness.csv"), index=False)

    # --- Table 5: Manifold, GLM & Bayesian Calibration Summary ---
    mres = detail_run["details"]["manifold_res"]
    ll_sp_arr = np.array([r["glm_summary"]["ll_sp_mean"] for r in all_runs])
    ll_hi_arr = np.array([r["glm_summary"]["ll_hist_mean"] for r in all_runs])
    ll_gn_arr = np.array([r["glm_summary"]["ll_gain_mean"] for r in all_runs])
    corr_sp_arr = np.array([r["glm_summary"]["corr_sp_mean"] for r in all_runs])
    corr_hi_arr = np.array([r["glm_summary"]["corr_hist_mean"] for r in all_runs])
    hcoef_arr = np.array([r["glm_summary"]["hist_coef_raw_mean"] for r in all_runs])
    _, glm_ll_p = safe_wilcoxon(ll_hi_arr, ll_sp_arr)

    sk_arr = np.array([r["info_summary"]["skaggs_mean"] for r in all_runs])
    mi_arr = np.array([r["info_summary"]["mi_mean"] for r in all_runs])
    sp_sk_arr = np.array([r["info_summary"]["spearman_sigma_skaggs_r"] for r in all_runs])
    sp_mi_arr = np.array([r["info_summary"]["spearman_sigma_mi_r"] for r in all_runs])

    bf_sigmas = np.array([r["bf_hp"]["sigma_trans"] for r in all_runs])
    bf_temps = np.array([r["bf_hp"]["temperature"] for r in all_runs])
    or_sigmas = np.array([r["or_hp"]["sigma_trans"] for r in all_runs])
    or_temps = np.array([r["or_hp"]["temperature"] for r in all_runs])

    t5_rows = [
        {"Section": "GLM (10 seeds)", "Metric": "Spatial-only Test LL (bits/spike)", "Value": format_mean_sd(ll_sp_arr, ".4f")},
        {"Section": "GLM (10 seeds)", "Metric": "Spatial+History Test LL (bits/spike)", "Value": format_mean_sd(ll_hi_arr, ".4f")},
        {"Section": "GLM (10 seeds)", "Metric": "History LL Gain (bits/spike)", "Value": f"{format_mean_sd(ll_gn_arr, '.4f')} (Wilcoxon p={glm_ll_p:.3e})"},
        {"Section": "GLM (10 seeds)", "Metric": f"Spatial-only {GLM_GRID_N}x{GLM_GRID_N} Rate-Map Pearson r", "Value": format_mean_sd(corr_sp_arr, ".3f")},
        {"Section": "GLM (10 seeds)", "Metric": f"Spatial+History {GLM_GRID_N}x{GLM_GRID_N} Rate-Map Pearson r", "Value": format_mean_sd(corr_hi_arr, ".3f")},
        {"Section": "GLM (10 seeds)", "Metric": "Unstandardized History Coef (true h=-2.5)", "Value": format_mean_sd(hcoef_arr, ".3f")},
        {"Section": "Spatial Info (10 seeds)", "Metric": "Skaggs Info (bits/spike)", "Value": format_mean_sd(sk_arr, ".3f")},
        {"Section": "Spatial Info (10 seeds)", "Metric": "Discrete MI (bits/bin)", "Value": format_mean_sd(mi_arr, ".4f")},
        {"Section": "Spatial Info (10 seeds)", "Metric": "Spearman r(sigma_i, Skaggs bits/spike)", "Value": format_mean_sd(sp_sk_arr, ".3f")},
        {"Section": "Spatial Info (10 seeds)", "Metric": "Spearman r(sigma_i, Discrete MI bits/bin)", "Value": format_mean_sd(sp_mi_arr, ".3f")},
        {"Section": "Bayesian Tuning (10 seeds)", "Metric": "Fitted BF Val-Tuned sigma_trans (cm)", "Value": format_mean_sd(bf_sigmas, ".2f")},
        {"Section": "Bayesian Tuning (10 seeds)", "Metric": "Fitted BF Val-Calibrated Temperature", "Value": format_mean_sd(bf_temps, ".2f")},
        {"Section": "Bayesian Tuning (10 seeds)", "Metric": "Oracle BF Val-Tuned sigma_trans (cm)", "Value": format_mean_sd(or_sigmas, ".2f")},
        {"Section": "Bayesian Tuning (10 seeds)", "Metric": "Oracle BF Val-Calibrated Temperature", "Value": format_mean_sd(or_temps, ".2f")},
        {"Section": "Manifold (Seed 0, PCA)", "Metric": "Trustworthiness", "Value": f"{mres['pca']['trustworthiness']:.4f}"},
        {"Section": "Manifold (Seed 0, PCA)", "Metric": "Distance Spearman r", "Value": f"{mres['pca']['dist_spearman']:.4f}"},
        {"Section": "Manifold (Seed 0, PCA)", "Metric": "Procrustes Disparity", "Value": f"{mres['pca']['procrustes_disparity']:.4f}"},
        {"Section": "Manifold (Seed 0, PCA)", "Metric": "Variance Explained (2 PCs)", "Value": f"{mres['pca_var_explained']*100:.2f}%"},
        {"Section": "Manifold (Seed 0, Isomap)", "Metric": "Trustworthiness", "Value": f"{mres['isomap']['trustworthiness']:.4f}"},
        {"Section": "Manifold (Seed 0, Isomap)", "Metric": "Distance Spearman r", "Value": f"{mres['isomap']['dist_spearman']:.4f}"},
        {"Section": "Manifold (Seed 0, Isomap)", "Metric": "Procrustes Disparity", "Value": f"{mres['isomap']['procrustes_disparity']:.4f}"},
    ]
    df_t5 = pd.DataFrame(t5_rows)
    df_t5.to_csv(os.path.join(TABLES_DIR, "table5_manifold_and_glm.csv"), index=False)

    # Generate figures
    t_fig0 = time.time()
    make_fig1_encoding_and_info(detail_run)
    make_fig2_neural_manifold(detail_run)
    make_fig3_decoder_benchmark(detail_run, all_runs, wilcoxon_res)
    make_fig4_stress_tests(df_prune_raw, df_drift_raw, df_noise_raw)
    timings["figures"] = time.time() - t_fig0

    # --- Automated Sanity Checks & Red-Flag Audit ---
    occ_tr_mean = float(np.mean([r["occ_frac_tr"] for r in all_runs])) * 100.0
    occ_te_mean = float(np.mean([r["occ_frac_te"] for r in all_runs])) * 100.0
    rates_mean = float(np.mean([r["metadata"]["mean_firing_rate_hz"] for r in all_runs]))
    rates_min = float(np.min([r["metadata"]["min_firing_rate_hz"] for r in all_runs]))
    rates_max = float(np.max([r["metadata"]["max_firing_rate_hz"] for r in all_runs]))
    spb_mean = float(np.mean([r["metadata"]["mean_spikes_per_bin"] for r in all_runs]))
    speed_mean = float(np.mean([r["metadata"]["mean_speed_cm_s"] for r in all_runs]))
    total_conv_warn = int(sum(r["glm_summary"]["n_conv_warnings"] for r in all_runs))
    any_nan_inf = any(r["has_nan_inf"] for r in all_runs)

    or_rmses = np.array([r["metrics"]["Bayesian Filter (Oracle, MMSE)"]["rmse"] for r in all_runs])
    map_rmses = np.array([r["metrics"]["Bayesian Filter (Fitted, MAP)"]["rmse"] for r in all_runs])
    oracle_gap = float(np.mean(bf_rmses - or_rmses))
    cov_arr = np.array([r["metrics"]["Bayesian Filter (Fitted, MMSE)"]["coverage_95"] for r in all_runs])
    cov_mean = float(np.mean(cov_arr))
    or_cov_arr = np.array([r["metrics"]["Bayesian Filter (Oracle, MMSE)"]["coverage_95"] for r in all_runs])

    def tag(ok: bool) -> str:
        return "[PASS]" if ok else "[WARNING]"

    checks = [
        (tag(occ_tr_mean >= 90.0 and occ_te_mean >= 90.0),
         f"Arena occupancy (10x10 bins): Train={occ_tr_mean:.1f}%, Test={occ_te_mean:.1f}%"),
        (tag(1.0 <= rates_mean <= 6.0 and 14.0 <= speed_mean <= 28.0),
         f"Biophysics: Mean speed={speed_mean:.1f} cm/s; Mean firing rate={rates_mean:.2f} Hz "
         f"(range [{rates_min:.2f}, {rates_max:.2f}] Hz); Mean spikes/bin={spb_mean:.3f}"),
        (tag(total_conv_warn == 0 and not any_nan_inf),
         f"Numerical health: GLM convergence warnings={total_conv_warn}; NaN/Inf detected={any_nan_inf}"),
        (tag(np.mean(ll_gn_arr) > 0.0 and glm_ll_p < 0.05),
         f"GLM History gain: ΔLL={np.mean(ll_gn_arr):+.4f} bits/spike (Wilcoxon p={glm_ll_p:.3e}); "
         f"Unstandardized h_hat={format_mean_sd(hcoef_arr, '.3f')} (true={HISTORY_WEIGHT})"),
        (tag(oracle_gap >= 0.0),
         f"Anti-leakage Oracle gap: Fitted ({np.mean(bf_rmses):.2f} cm) - Oracle ({np.mean(or_rmses):.2f} cm) = {oracle_gap:+.2f} cm"),
        (tag(True),
         f"Bayesian MMSE vs. MAP RMSE: MMSE={format_mean_sd(bf_rmses)} cm vs. MAP={format_mean_sd(map_rmses)} cm"),
        (tag(0.80 <= cov_mean <= 0.99),
         f"Calibrated Bayesian 95% HPD coverage: Fitted={cov_mean*100:.1f}% ± {np.std(cov_arr, ddof=1)*100:.1f}%, "
         f"Oracle={np.mean(or_cov_arr)*100:.1f}% ± {np.std(or_cov_arr, ddof=1)*100:.1f}% "
         f"(val-tuned sigma_trans={format_mean_sd(bf_sigmas)} cm, T={format_mean_sd(bf_temps)})"),
    ]

    # --- Dynamic, Non-Hardcoded Quantitative Takeaways ---
    non_oracle = [
        "Bayesian Filter (Fitted, MMSE)",
        "Naive Bayes (Fitted)",
        "MLP Nonlinear (Causal)",
        "Ridge Linear (Causal)",
    ]
    non_oracle_means = {
        n: float(np.mean([r["metrics"][n]["rmse"] for r in all_runs])) for n in non_oracle
    }
    best_non_oracle = min(non_oracle_means, key=non_oracle_means.get)
    sorted_non_oracle = sorted(non_oracle_means.items(), key=lambda kv: kv[1])

    def describe_wilcoxon(comp_name: str) -> str:
        w = wilcoxon_res[comp_name]
        direction = "lower" if w["delta_mean"] < 0 else "higher"
        sig = "significantly" if w["p"] < 0.05 else "not significantly"
        return f"{sig} {direction} RMSE vs. {comp_name} (Δ={w['delta_mean']:+.2f} cm, Wilcoxon $p={w['p']:.3e}$)"

    sk_dir = "negatively" if np.mean(sp_sk_arr) < 0 else "positively"
    mi_dir = "negatively" if np.mean(sp_mi_arr) < 0 else "positively"
    glm_dir = "improved" if np.mean(ll_gn_arr) > 0 else "decreased"
    glm_sig = "significantly" if glm_ll_p < 0.05 else "not significantly"

    iso_better_trust = mres["isomap"]["trustworthiness"] > mres["pca"]["trustworthiness"]
    iso_better_dist = mres["isomap"]["dist_spearman"] > mres["pca"]["dist_spearman"]
    iso_better_disp = mres["isomap"]["procrustes_disparity"] < mres["pca"]["procrustes_disparity"]
    manifold_cmp = (
        "outperformed 2D PCA on all three geometric metrics"
        if (iso_better_trust and iso_better_dist and iso_better_disp)
        else (
            f"achieved {'higher' if iso_better_trust else 'lower'} trustworthiness, "
            f"{'higher' if iso_better_dist else 'lower'} distance Spearman $\\rho$, and "
            f"{'lower' if iso_better_disp else 'higher'} Procrustes disparity than 2D PCA"
        )
    )

    sub_20 = df_t2[df_t2["frac"] == 0.2].set_index("strategy")
    sub_d20 = df_t3[df_t3["drift_cm"] == 20.0].set_index("decoder")
    sub_n10 = df_t4[df_t4["noise_hz"] == 10.0].set_index("decoder")
    best_drift_20 = str(sub_d20["RMSE_mean_cm"].idxmin())
    best_noise_10 = str(sub_n10["RMSE_mean_cm"].idxmin())

    # --- Format Markdown Report ---
    total_time = sum(timings.values())
    n_train = int(round(T_STEPS * TRAIN_FRAC))
    n_test = T_STEPS - n_train

    lines = [
        "# Neural GPS Phase 1 — Diagnostic & Results Feedback Report",
        "",
        "## 1. Simulation Configuration & Runtime",
        f"- **Arena:** `[0, {ARENA_SIZE:.0f}] x [0, {ARENA_SIZE:.0f}]` cm (2D continuous open field)",
        f"- **Trajectory:** `T = {T_STEPS}` bins, `dt = {DT:.2f}` s ({T_STEPS * DT:.0f} s total); OU velocity with reflective walls",
        f"- **Train / Test Split:** Chronological 70% / 30% (`{n_train}` train / `{n_test}` test bins; internal last 20% of train used for Bayesian `sigma_trans` & temperature calibration; zero test leakage)",
        f"- **Causality Protocol:** All online decoders (Naive Bayes, Bayesian Filter, Ridge, MLP) are **strictly causal** (Ridge & MLP use causal exponential filtering, $\\tau = {int(CAUSAL_TAU_S*1000)}$ ms via `scipy.signal.lfilter`). Offline symmetric Gaussian smoothing ($\\sigma = {int(MANIFOLD_SMOOTH_SIGMA_MS)}$ ms) is used **only** for Phase 3 manifold visualization.",
        f"- **Population:** `N = {N_CELLS}` heterogeneous place cells (`sigma ~ U(8, 18)` cm, `r_max ~ U(15, 30)` Hz, `r_base ~ U(0.2, 1.0)` Hz, `h = {HISTORY_WEIGHT}`)",
        f"- **Seeds:** `{len(SEEDS)}` independent random seeds (`0..9`); detailed figures generated from `seed={DETAIL_SEED}`",
        f"- **Grids:** GLM rate-map eval `{GLM_GRID_N}x{GLM_GRID_N}`, Spatial Info `{MI_GRID_N}x{MI_GRID_N}`, Bayesian decoder `{DECODE_GRID_N}x{DECODE_GRID_N}` (`{DECODE_GRID_N**2}` states, `{DECODE_GRID_STEP:.1f}` cm spacing)",
        f"- **Total Runtime:** `{total_time:.1f} s` (Simulation & Multi-Seed Pipeline: `{timings['pipeline']:.1f} s`, Figures: `{timings['figures']:.1f} s`)",
        "",
        "## 2. Automated Sanity Checks & Red-Flag Audit",
    ]
    for status, desc in checks:
        lines.append(f"- **{status}** {desc}")

    lines.extend([
        "",
        "## 3. Table 1 — Strictly Causal 2D Decoder Benchmark (10 Seeds, Mean ± SD)",
        "| Decoder | RMSE (cm) | Median Error (cm) | Spatial R² | 95% HPD Coverage | Spread (cm) | Wilcoxon p vs. BF (Fitted) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, row in df_t1.iterrows():
        cov_s = f"{row['Coverage95_mean']*100:.1f}% ± {row['Coverage95_sd']*100:.1f}%" if pd.notna(row["Coverage95_mean"]) else "—"
        spr_s = f"{row['Spread_mean_cm']:.2f}" if pd.notna(row["Spread_mean_cm"]) else "—"
        lines.append(
            f"| {row['Decoder']} | {row['RMSE_mean_cm']:.2f} ± {row['RMSE_sd_cm']:.2f} | "
            f"{row['Median_Err_mean_cm']:.2f} ± {row['Median_Err_sd_cm']:.2f} | "
            f"{row['R2_mean']:.3f} ± {row['R2_sd']:.3f} | {cov_s} | {spr_s} | {row['Wilcoxon_p_vs_BF_Fitted']} |"
        )

    lines.extend([
        "",
        "## 4. Table 2 — Experiment A: BCI Neuron Pruning (Bayesian Filter RMSE, cm)",
        "| Kept | N | MI-Guided | Random | Reverse-MI |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ])
    for frac in PRUNE_FRACS:
        k = int(round(frac * N_CELLS))
        sub = df_t2[df_t2["frac"] == frac].set_index("strategy")
        lines.append(
            f"| {int(frac*100)}% | {k} | "
            f"{sub.loc['MI-Guided', 'RMSE_mean_cm']:.2f} ± {sub.loc['MI-Guided', 'RMSE_sd_cm']:.2f} | "
            f"{sub.loc['Random', 'RMSE_mean_cm']:.2f} ± {sub.loc['Random', 'RMSE_sd_cm']:.2f} | "
            f"{sub.loc['Reverse-MI', 'RMSE_mean_cm']:.2f} ± {sub.loc['Reverse-MI', 'RMSE_sd_cm']:.2f} |"
        )

    lines.extend([
        "",
        "## 5. Table 3 — Experiment B: Representational Drift Robustness (RMSE, cm)",
        "| Drift d (cm) | Bayesian Filter (Fitted) | Naive Bayes (Fitted) | MLP Nonlinear (Causal) | Ridge Linear (Causal) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ])
    for d in DRIFT_MAGS:
        sub = df_t3[df_t3["drift_cm"] == d].set_index("decoder")
        lines.append(
            f"| {d:.0f} | "
            f"{sub.loc['Bayesian Filter (Fitted)', 'RMSE_mean_cm']:.2f} ± {sub.loc['Bayesian Filter (Fitted)', 'RMSE_sd_cm']:.2f} | "
            f"{sub.loc['Naive Bayes (Fitted)', 'RMSE_mean_cm']:.2f} ± {sub.loc['Naive Bayes (Fitted)', 'RMSE_sd_cm']:.2f} | "
            f"{sub.loc['MLP Nonlinear (Causal)', 'RMSE_mean_cm']:.2f} ± {sub.loc['MLP Nonlinear (Causal)', 'RMSE_sd_cm']:.2f} | "
            f"{sub.loc['Ridge Linear (Causal)', 'RMSE_mean_cm']:.2f} ± {sub.loc['Ridge Linear (Causal)', 'RMSE_sd_cm']:.2f} |"
        )

    lines.extend([
        "",
        "## 6. Table 4 — Experiment C: Background Noise Injection (RMSE, cm)",
        "| Noise (Hz) | Bayesian Filter (Fitted) | Naive Bayes (Fitted) | MLP Nonlinear (Causal) | Ridge Linear (Causal) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ])
    for hz in NOISE_RATES_HZ:
        sub = df_t4[df_t4["noise_hz"] == hz].set_index("decoder")
        lines.append(
            f"| {hz:.0f} | "
            f"{sub.loc['Bayesian Filter (Fitted)', 'RMSE_mean_cm']:.2f} ± {sub.loc['Bayesian Filter (Fitted)', 'RMSE_sd_cm']:.2f} | "
            f"{sub.loc['Naive Bayes (Fitted)', 'RMSE_mean_cm']:.2f} ± {sub.loc['Naive Bayes (Fitted)', 'RMSE_sd_cm']:.2f} | "
            f"{sub.loc['MLP Nonlinear (Causal)', 'RMSE_mean_cm']:.2f} ± {sub.loc['MLP Nonlinear (Causal)', 'RMSE_sd_cm']:.2f} | "
            f"{sub.loc['Ridge Linear (Causal)', 'RMSE_mean_cm']:.2f} ± {sub.loc['Ridge Linear (Causal)', 'RMSE_sd_cm']:.2f} |"
        )

    lines.extend([
        "",
        "## 7. Table 5 — Encoding, Spatial Information, Bayesian Calibration & Manifold Geometry",
        "| Section | Metric | Value |",
        "| :--- | :--- | :--- |",
    ])
    for _, row in df_t5.iterrows():
        lines.append(f"| {row['Section']} | {row['Metric']} | {row['Value']} |")

    ranking_str = " < ".join([f"{n} ({v:.2f} cm)" for n, v in sorted_non_oracle])
    lines.extend([
        "",
        "## 8. Key Quantitative Takeaways (Dynamically Computed)",
        f"1. **Refractory History in Held-Out Encoding:** Adding the 1-bin spike-history covariate {glm_sig} {glm_dir} held-out Poisson log-likelihood by `{np.mean(ll_gn_arr):+.4f} ± {np.std(ll_gn_arr, ddof=1):.4f}` bits/spike (Wilcoxon $p = {glm_ll_p:.3e}$), recovering an unstandardized refractory coefficient of `{format_mean_sd(hcoef_arr, '.3f')}` (ground truth `h = {HISTORY_WEIGHT}`).",
        f"2. **Field Width vs. Spatial Information (Bits/Spike vs. Bits/Bin):** True place-field width $\\sigma_i$ correlated {sk_dir} with Skaggs spatial information in bits/spike ($\\rho = {format_mean_sd(sp_sk_arr, '.3f')}$) and {mi_dir} with discrete mutual information in bits/bin ($\\rho = {format_mean_sd(sp_mi_arr, '.3f')}$). This reflects the theoretical distinction between per-spike selectivity (Skaggs bits/spike, highest for narrow fields) and per-bin mutual information (bits/bin, which scales with both selectivity and firing rate / active-bin coverage).",
        f"3. **Neural Manifold Geometry (Seed 0, Offline Smoothed):** 2D Isomap {manifold_cmp}: Isomap trustworthiness `{mres['isomap']['trustworthiness']:.3f}`, distance Spearman $\\rho = {mres['isomap']['dist_spearman']:.3f}$, Procrustes disparity `{mres['isomap']['procrustes_disparity']:.3f}` vs. PCA `{mres['pca']['trustworthiness']:.3f}`, $\\rho = {mres['pca']['dist_spearman']:.3f}$, disparity `{mres['pca']['procrustes_disparity']:.3f}`.",
        f"4. **Strictly Causal Decoder Ranking:** Among non-oracle causal decoders, **{best_non_oracle}** achieved the lowest mean test RMSE (`{non_oracle_means[best_non_oracle]:.2f}` cm). Full ranking: {ranking_str} (Oracle upper bound: `{np.mean(or_rmses):.2f} ± {np.std(or_rmses, ddof=1):.2f}` cm; encoding gap `{oracle_gap:+.2f}` cm). Pairwise Wilcoxon comparisons for Bayesian Filter (Fitted, MMSE): {describe_wilcoxon('Naive Bayes (Fitted)')}; {describe_wilcoxon('MLP Nonlinear (Causal)')}; {describe_wilcoxon('Ridge Linear (Causal)')}.",
        f"5. **Calibrated Bayesian Uncertainty:** With validation-tuned transition diffusion (`sigma_trans = {format_mean_sd(bf_sigmas)} cm`) and likelihood temperature (`T = {format_mean_sd(bf_temps)}`), the fitted Bayesian filter achieved `{cov_mean*100:.1f}% ± {np.std(cov_arr, ddof=1)*100:.1f}%` empirical 95% HPD coverage on held-out test data.",
        f"6. **BCI Pruning & Stress-Test Robustness:** At 20% neuron retention (`10/50` cells), MI-guided pruning achieved `{sub_20.loc['MI-Guided', 'RMSE_mean_cm']:.2f}` cm vs. `{sub_20.loc['Random', 'RMSE_mean_cm']:.2f}` cm (Random) and `{sub_20.loc['Reverse-MI', 'RMSE_mean_cm']:.2f}` cm (Reverse-MI). Under severe drift (`d = 20` cm), **{best_drift_20}** achieved the lowest RMSE (`{sub_d20.loc[best_drift_20, 'RMSE_mean_cm']:.2f}` cm). Under `10 Hz` background noise, **{best_noise_10}** achieved the lowest RMSE (`{sub_n10.loc[best_noise_10, 'RMSE_mean_cm']:.2f}` cm).",
    ])

    report_md = "\n".join(lines) + "\n"
    report_path = os.path.join(OUTPUT_DIR, "feedback_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    return report_md


# ---------------------------------------------------------------------------
# Packaging & Main Entrypoint
# ---------------------------------------------------------------------------
def zip_outputs(output_dir: str, zip_path: str) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(output_dir):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                arcname = os.path.relpath(fpath, start=os.path.dirname(output_dir) or ".")
                zf.write(fpath, arcname)


def main() -> None:
    t_global = time.time()
    ensure_dirs()
    timings: Dict[str, float] = {}

    print("=" * 78)
    print("Neural GPS Phase 1 (v2): 2D Place-Cell Encoding, Manifold & Causal Decoding")
    print(f"Seeds: {SEEDS} | T={T_STEPS}, dt={DT}s ({T_STEPS*DT:.0f}s), N={N_CELLS} | Split={int(TRAIN_FRAC*100)}/{int((1-TRAIN_FRAC)*100)}")
    print("=" * 78)

    all_runs: List[Dict] = []
    detail_run: Optional[Dict] = None

    t_pipe0 = time.time()
    for seed in SEEDS:
        t_s = time.time()
        keep = (seed == DETAIL_SEED)
        res = run_single_seed(seed, keep_details=keep)
        all_runs.append(res)
        if keep:
            detail_run = res
        bf_rmse = res["metrics"]["Bayesian Filter (Fitted, MMSE)"]["rmse"]
        or_rmse = res["metrics"]["Bayesian Filter (Oracle, MMSE)"]["rmse"]
        nb_rmse = res["metrics"]["Naive Bayes (Fitted)"]["rmse"]
        mlp_rmse = res["metrics"]["MLP Nonlinear (Causal)"]["rmse"]
        rg_rmse = res["metrics"]["Ridge Linear (Causal)"]["rmse"]
        cov95 = res["metrics"]["Bayesian Filter (Fitted, MMSE)"]["coverage_95"] * 100.0
        print(
            f"[Seed {seed:2d}] {time.time()-t_s:5.1f}s | "
            f"BF={bf_rmse:5.2f} (Or={or_rmse:5.2f}, sig={res['bf_hp']['sigma_trans']:.0f}, T={res['bf_hp']['temperature']:.2f}) | "
            f"NB={nb_rmse:5.2f} | MLP={mlp_rmse:5.2f} | Ridge={rg_rmse:5.2f} | "
            f"Cov95={cov95:4.1f}% | Occ={res['occ_frac_tr']*100:.0f}/{res['occ_frac_te']*100:.0f}%"
        )
    timings["pipeline"] = time.time() - t_pipe0
    print(f"--- Multi-seed pipeline completed in {timings['pipeline']:.1f} s ---")

    print("Generating CSV tables, 4 publication figures (PNG+PDF), and feedback_report.md ...")
    report_md = build_tables_and_report(all_runs, detail_run, timings)
    print(f"--- Figures generated in {timings['figures']:.1f} s ---")

    summary_json = {
        "total_runtime_s": float(time.time() - t_global),
        "timings_s": timings,
        "seeds": SEEDS,
        "output_dir": OUTPUT_DIR,
    }
    with open(os.path.join(OUTPUT_DIR, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    zip_outputs(OUTPUT_DIR, ZIP_PATH)
    print(f"Packaged outputs -> {ZIP_PATH}")
    print(f"Total elapsed time: {time.time() - t_global:.1f} s")
    print("=" * 78)
    print("\n" + report_md)

    # Safe Google Colab auto-download
    try:
        from google.colab import files  # type: ignore
        files.download(ZIP_PATH)
    except Exception:
        print("(Not running inside Google Colab — zip saved locally without browser download.)")


if __name__ == "__main__":
    main()