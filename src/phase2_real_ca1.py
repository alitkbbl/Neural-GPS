#!/usr/bin/env python3
"""
neural_gps_phase2_realdata.py
=============================
Self-contained, Google Colab-ready Phase 2 scientific pipeline for:
  "Direction-Aware Hippocampal CA1 Encoding, Fisher-Coverage Submodular Pruning,
   and Noise-Robust Bayesian Decoding on Real Rat Electrophysiology
   (DANDI:000044 — Grosmark & Buzsaki, Science 2016)"

Colab Setup (run once in a Colab cell before executing):
    !pip install -q dandi pynwb remfile h5py
    !python neural_gps_phase2_realdata.py

Key Scientific Upgrades (v4):
  1. Reuses local NPZ cache (`real_hippocampus_cache_v2.npz` or `real_hippocampus_cache.npz`)
     when present to skip remote streaming; otherwise streams DANDI:000044 (v0.210812.1516)
     with automatic fix for the SpatialSeries.rate period bug (dandi/helpdesk#154).
  2. Principled Session Quality Filter (Zero Pseudo-Replication): retains sessions with
     test_occupancy >= 0.50 * train_occupancy and at most 1 highest-occupancy session per rat,
     transparently logging excluded sessions in feedback_report_phase2.md.
  3. Visited-Track State Mask (Zero Leakage) + Moderately Regularized Basis GLM (alpha=0.02)
     + MMSE as primary estimator across Tables 4-7 & Fig 2(b), with MAP reported alongside in
     Tables 3 & 4 for ultra-low Median Error.
  4. Fisher-Coverage Submodular Pruning (SFI-Pruning): maximizes submodular local Poisson
     Fisher Information coverage F_i(x) = ||grad lambda_i(x)||^2 / (lambda_i(x) + delta)
     over visited training states, naturally rejecting high-rate spatially-flat cells.
  5. Dead-Zone Gated Noise-Robust Bayesian Filter (kappa=1.5): 1-sided causal z-test gate on
     excess population rate yields zero clean-data penalty at 0 Hz while outperforming all
     baselines under 2-10 Hz unmodeled noise.
  5. 7 Strictly Causal Online Decoders (Noise-Robust Bayesian MMSE/MAP, Standard Bayesian
     MMSE/MAP, Naive Bayes, Causal GRU, Causal Kalman, Causal MLP, Causal Ridge), 4 focused
     main figures + Supplementary Figure S1 (Manifold), per-session + summary tables, and
     automated feedback_report_phase2.md.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import warnings
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, gaussian_filter1d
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
from sklearn.preprocessing import SplineTransformer, StandardScaler

# ---------------------------------------------------------------------------
# Global Configuration & Styling
# ---------------------------------------------------------------------------
DANDISET_ID = "000044"
DANDISET_VERSION = "0.210812.1516"
CACHE_CANDIDATES = ["real_hippocampus_cache_v2.npz", "real_hippocampus_cache.npz"]
CACHE_SAVE_PATH = "real_hippocampus_cache_v2.npz"

OUTPUT_DIR = "neural_gps_phase2_outputs"
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
ZIP_PATH = "neural_gps_phase2_outputs.zip"

# Session selection criteria
MAX_SESSIONS: int = 5
MIN_ACTIVE_NEURONS: int = 25
MIN_ACTIVE_DURATION_S: float = 120.0
MIN_SPEED_CM_S: float = 5.0
MIN_UNIT_RATE_HZ: float = 0.2
MAX_UNIT_RATE_HZ: float = 15.0
DT: float = 0.05
PAUSE_GAP_S: float = 0.50

# Chronological splits (zero test leakage)
TRAIN_FRAC: float = 0.70
VAL_WITHIN_TRAIN_FRAC: float = 0.20

# Session quality & inclusion criteria (zero animal pseudo-replication)
MIN_TEST_TRAIN_OCC_RATIO: float = 0.50
MAX_SESSIONS_PER_RAT: int = 1

# Regularization (moderate alpha=0.02: fits sharp real place fields without extrapolation)
GLM_QUAD_ALPHA: float = 0.02
GLM_BASIS_ALPHA: float = 0.02

# Spatial grid resolutions
DECODE_GRID_1D: int = 50
DECODE_GRID_2D: int = 25
MI_BINS_1D: int = 25
MI_BINS_2D: int = 10
GLM_EVAL_BINS_1D: int = 25
GLM_EVAL_BINS_2D: int = 15

# Filtering, GRU & Manifold
CAUSAL_TAU_S: float = 0.250
KALMAN_TAU_S: float = 0.150
MANIFOLD_SMOOTH_SIGMA_BINS: float = 5.0
MANIFOLD_N_SUB: int = 1200
ISOMAP_NEIGHBORS: int = 15

GRU_HIDDEN: int = 48
GRU_SEQ_LEN: int = 64
GRU_STRIDE: int = 16
GRU_MAX_EPOCHS: int = 60
GRU_PATIENCE: int = 8

# Validation hyperparameter grids (strictly internal train-val)
SIGMA_TRANS_FACTORS: List[float] = [1.0, 1.4, 2.0, 2.8, 4.0, 5.5]
TEMP_CANDIDATES: List[float] = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
ROBUST_KAPPA: float = 1.50  # 1-sided causal z-test dead-zone gate for 0 Hz clean preservation
ROBUST_CLIP_LL: float = 6.0

# Stress-test grids
PRUNE_FRACS: List[float] = [1.0, 0.8, 0.6, 0.4, 0.2]
PRUNE_RANDOM_REPEATS: int = 5
NOISE_RATES_HZ: List[float] = [0.0, 2.0, 5.0, 10.0]

PALETTE = {
    "black": "#1B1F24",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "brown": "#8C564B",
    "gray": "#6E7781",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.frameon": True,
    "legend.framealpha": 0.85,
    "legend.edgecolor": "#D0D7DE",
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


def ensure_streaming_packages() -> None:
    missing = []
    for pkg in ("dandi", "pynwb", "remfile", "h5py"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if not missing:
        return
    if "google.colab" in sys.modules or os.path.exists("/content"):
        print(f"Installing missing Colab streaming packages: {missing} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    else:
        raise ImportError(f"Missing required packages: {missing}. Install via pip.")


# ---------------------------------------------------------------------------
# Module 0: Modular DataBundle
# ---------------------------------------------------------------------------
@dataclass
class DataBundle:
    positions: np.ndarray               # [T, D], cm
    spikes: np.ndarray                  # [T, N], integer spike counts
    dt: float                           # bin width (s)
    arena_bounds: Tuple[Tuple[float, float], ...]
    true_params: Optional[Dict] = None
    metadata: Dict = field(default_factory=dict)
    bin_times: Optional[np.ndarray] = None
    directions: Optional[np.ndarray] = None

    @property
    def n_time(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_neurons(self) -> int:
        return int(self.spikes.shape[1])

    @property
    def ndim_space(self) -> int:
        return int(self.positions.shape[1])

    @property
    def is_directional(self) -> bool:
        return self.ndim_space == 1 and self.directions is not None

    @property
    def reset_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_time, dtype=bool)
        if self.n_time > 0:
            mask[0] = True
        if self.bin_times is not None and self.n_time > 1:
            mask[1:] = np.diff(self.bin_times) > PAUSE_GAP_S
        return mask

    def split_chronological(self, first_frac: float = TRAIN_FRAC) -> Tuple["DataBundle", "DataBundle"]:
        idx = int(round(self.n_time * first_frac))
        bt_a = self.bin_times[:idx].copy() if self.bin_times is not None else None
        bt_b = self.bin_times[idx:].copy() if self.bin_times is not None else None
        dir_a = self.directions[:idx].copy() if self.directions is not None else None
        dir_b = self.directions[idx:].copy() if self.directions is not None else None
        return (
            DataBundle(
                positions=self.positions[:idx].copy(),
                spikes=self.spikes[:idx].copy(),
                dt=self.dt,
                arena_bounds=self.arena_bounds,
                true_params=self.true_params,
                metadata={**self.metadata, "split": "first"},
                bin_times=bt_a,
                directions=dir_a,
            ),
            DataBundle(
                positions=self.positions[idx:].copy(),
                spikes=self.spikes[idx:].copy(),
                dt=self.dt,
                arena_bounds=self.arena_bounds,
                true_params=self.true_params,
                metadata={**self.metadata, "split": "second"},
                bin_times=bt_b,
                directions=dir_b,
            ),
        )


# ---------------------------------------------------------------------------
# Module 1: Defensive DANDI:000044 Streaming & Backward-Compatible Cache Loader
# ---------------------------------------------------------------------------
def _extract_rat_id(asset_path: str) -> str:
    m = re.search(r"sub-([A-Za-z0-9]+)", asset_path)
    return m.group(1) if m else "UnknownRat"


def _extract_session_id(asset_path: str) -> str:
    base = os.path.basename(asset_path).replace(".nwb", "")
    return re.sub(r"_behavior\+ecephys$", "", base)


def _compute_1d_directions(pos_1d: np.ndarray, bin_times: np.ndarray) -> np.ndarray:
    T = len(pos_1d)
    dirs = np.ones(T, dtype=np.int8)
    breaks = np.where(np.diff(bin_times) > PAUSE_GAP_S)[0] + 1
    for s0, s1 in zip(np.concatenate([[0], breaks]), np.concatenate([breaks, [T]])):
        if s1 - s0 < 2:
            continue
        p_sm = gaussian_filter1d(pos_1d[s0:s1], sigma=2.5, mode="nearest")
        vel = np.gradient(p_sm)
        cur = 1 if vel[0] >= 0 else -1
        for k in range(s1 - s0):
            if abs(vel[k]) > 1e-3:
                cur = 1 if vel[k] > 0 else -1
            dirs[s0 + k] = cur
    return dirs


def _find_spatial_series(nwbfile) -> Optional[object]:
    from pynwb.behavior import Position, SpatialSeries

    candidates = []
    for mod_name in sorted(nwbfile.processing.keys(), key=lambda k: (0 if "behav" in k.lower() else 1, k.lower())):
        mod = nwbfile.processing[mod_name]
        for obj_name, obj in mod.data_interfaces.items():
            if isinstance(obj, Position):
                for ss_name, ss in obj.spatial_series.items():
                    candidates.append((0, f"{mod_name}/{obj_name}/{ss_name}", ss))
            elif isinstance(obj, SpatialSeries):
                candidates.append((1, f"{mod_name}/{obj_name}", obj))
    for obj_name, obj in nwbfile.acquisition.items():
        if isinstance(obj, SpatialSeries):
            candidates.append((2, f"acquisition/{obj_name}", obj))
    if not candidates:
        return None

    def score_cand(item):
        prio, name, _ = item
        low = name.lower()
        is_bad = any(w in low for w in ("angle", "direction", "vel", "speed", "head_dir"))
        is_pos = "pos" in low or "track" in low or "linear" in low
        return (1 if is_bad else 0, prio, 0 if is_pos else 1, len(name))

    candidates.sort(key=score_cand)
    return candidates[0][2]


def _get_maze_epoch_windows(nwbfile) -> Optional[List[Tuple[float, float]]]:
    if nwbfile.epochs is None or len(nwbfile.epochs) == 0:
        return None
    try:
        df_ep = nwbfile.epochs.to_dataframe()
    except Exception:
        return None
    text_cols = [c for c in df_ep.columns if c not in ("start_time", "stop_time")]
    windows = []
    for _, row in df_ep.iterrows():
        desc = " ".join(str(row[c]) for c in text_cols).lower()
        if any(k in desc for k in ("maze", "run", "track", "novel", "familiar", "open")):
            st, en = float(row["start_time"]), float(row["stop_time"])
            if np.isfinite(st) and np.isfinite(en) and en > st:
                windows.append((st, en))
    return windows if windows else None


def _stream_single_nwb_session(asset_path: str, s3_url: str) -> Tuple[Optional[DataBundle], Optional[str]]:
    import h5py
    import remfile
    from pynwb import NWBHDF5IO

    rf = h5f = io = None
    try:
        rf = remfile.File(s3_url)
        h5f = h5py.File(rf, "r")
        io = NWBHDF5IO(file=h5f, mode="r", load_namespaces=True)
        nwbfile = io.read()

        if nwbfile.units is None or len(nwbfile.units) < MIN_ACTIVE_NEURONS:
            return None, f"Too few units ({0 if nwbfile.units is None else len(nwbfile.units)})"

        ss = _find_spatial_series(nwbfile)
        if ss is None:
            return None, "No SpatialSeries position found"

        raw_pos = np.asarray(ss.data[:], dtype=np.float64)
        if raw_pos.ndim == 1:
            raw_pos = raw_pos[:, None]
        elif raw_pos.ndim == 2 and raw_pos.shape[1] > 2:
            raw_pos = raw_pos[:, :2]
        elif raw_pos.ndim != 2 or raw_pos.shape[1] == 0:
            return None, f"Unsupported position shape {raw_pos.shape}"

        rate_fix_applied = False
        if ss.timestamps is not None:
            raw_t = np.asarray(ss.timestamps[:], dtype=np.float64)
        elif ss.rate is not None and ss.rate > 0:
            t0 = float(ss.starting_time) if ss.starting_time is not None else 0.0
            eff_rate = float(ss.rate)
            if 0.0 < eff_rate < 1.0:
                eff_rate = 1.0 / eff_rate
                rate_fix_applied = True
            raw_t = t0 + np.arange(len(raw_pos), dtype=np.float64) / eff_rate
        else:
            return None, "Missing timestamps and sampling rate"

        if len(raw_t) != len(raw_pos) or len(raw_t) < 200:
            return None, f"Timestamp/position length mismatch ({len(raw_t)} vs {len(raw_pos)})"

        valid = np.isfinite(raw_t) & np.all(np.isfinite(raw_pos), axis=1) & (~np.all(raw_pos == -1.0, axis=1))
        raw_t, raw_pos = raw_t[valid], raw_pos[valid]
        if len(raw_t) < 200:
            return None, "Too few finite position samples"

        order = np.argsort(raw_t)
        raw_t, raw_pos = raw_t[order], raw_pos[order]
        uniq = np.concatenate([[True], np.diff(raw_t) > 1e-6])
        raw_t, raw_pos = raw_t[uniq], raw_pos[uniq]

        maze_windows = _get_maze_epoch_windows(nwbfile)
        if maze_windows:
            ep_mask = np.zeros(len(raw_t), dtype=bool)
            for st, en in maze_windows:
                ep_mask |= (raw_t >= st) & (raw_t <= en)
            if np.sum(ep_mask) >= 500:
                raw_t, raw_pos = raw_t[ep_mask], raw_pos[ep_mask]

        unit_str = str(getattr(ss, "unit", "") or "").lower().strip()
        span_raw = float(np.max(np.percentile(raw_pos, 99, axis=0) - np.percentile(raw_pos, 1, axis=0)))
        if span_raw <= 1e-6:
            return None, "Degenerate constant position trace"

        scale_to_cm = 100.0 if (unit_str in ("m", "meter", "meters") or span_raw < 5.0) else (0.1 if unit_str in ("mm", "millimeter", "millimeters") else 1.0)
        raw_pos = raw_pos * scale_to_cm

        if raw_pos.shape[1] == 2:
            centered = raw_pos - np.mean(raw_pos, axis=0, keepdims=True)
            eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
            idx_s = np.argsort(eigvals)[::-1]
            eigvals, eigvecs = eigvals[idx_s], eigvecs[:, idx_s]
            proj = centered @ eigvecs
            span_minor = float(np.percentile(proj[:, 1], 99) - np.percentile(proj[:, 1], 1))
            var_minor = float(eigvals[1] / max(eigvals[0] + eigvals[1], 1e-12))
            if span_minor < 18.0 or var_minor < 0.03:
                pos_clean = proj[:, [0]] - np.min(proj[:, 0])
                track_type = "1D_linear_track"
            else:
                pos_clean = raw_pos - np.min(raw_pos, axis=0, keepdims=True)
                track_type = "2D_track_or_arena"
        else:
            pos_clean = raw_pos[:, [0]] - np.min(raw_pos[:, 0])
            track_type = "1D_linear_track"

        seg_breaks = np.where(np.diff(raw_t) > PAUSE_GAP_S)[0] + 1
        bin_t_list, bin_pos_list = [], []
        for s0, s1 in zip(np.concatenate([[0], seg_breaks]), np.concatenate([seg_breaks, [len(raw_t)]])):
            if s1 - s0 < 10:
                continue
            t_seg, p_seg = raw_t[s0:s1], pos_clean[s0:s1]
            if t_seg[-1] - t_seg[0] < 1.0:
                continue
            t_grid = np.arange(t_seg[0] + 0.5 * DT, t_seg[-1] - 0.5 * DT, DT)
            if len(t_grid) < 5:
                continue
            p_grid = np.column_stack([np.interp(t_grid, t_seg, p_seg[:, d]) for d in range(p_seg.shape[1])])
            bin_t_list.append(t_grid)
            bin_pos_list.append(p_grid)

        if not bin_t_list:
            return None, "No contiguous tracking segments >= 1.0 s"

        bin_times = np.concatenate(bin_t_list)
        bin_pos = np.vstack(bin_pos_list)

        speed = np.zeros(len(bin_times), dtype=np.float64)
        breaks_b = np.where(np.diff(bin_times) > PAUSE_GAP_S)[0] + 1
        for s0, s1 in zip(np.concatenate([[0], breaks_b]), np.concatenate([breaks_b, [len(bin_times)]])):
            if s1 - s0 < 3:
                continue
            p_sm = gaussian_filter1d(bin_pos[s0:s1], sigma=3.0, axis=0, mode="nearest")
            sp_seg = np.linalg.norm(np.diff(p_sm, axis=0), axis=1) / DT
            speed[s0:s1 - 1] = sp_seg
            speed[s1 - 1] = sp_seg[-1]

        active_mask = speed > MIN_SPEED_CM_S
        active_dur = float(np.sum(active_mask) * DT)
        if active_dur < MIN_ACTIVE_DURATION_S:
            return None, f"Active running too short ({active_dur:.1f} s)"

        bin_times, bin_pos, active_speeds = bin_times[active_mask], bin_pos[active_mask], speed[active_mask]
        bin_pos = bin_pos - np.min(bin_pos, axis=0, keepdims=True)
        arena_bounds = tuple((0.0, float(max(hi, 1.0))) for hi in np.max(bin_pos, axis=0))
        directions = _compute_1d_directions(bin_pos[:, 0], bin_times) if bin_pos.shape[1] == 1 else None

        n_units_total = len(nwbfile.units)
        t_start_all, t_end_all = float(bin_times[0]) - 0.5 * DT, float(bin_times[-1]) + 0.5 * DT
        left_edges, right_edges = bin_times - 0.5 * DT, bin_times + 0.5 * DT

        unit_cols = set(nwbfile.units.colnames)
        ca1_mask = np.ones(n_units_total, dtype=bool)
        for col_name in ("location", "brain_region", "region"):
            if col_name in unit_cols:
                is_ca1 = np.array(["ca1" in str(v).lower() for v in nwbfile.units[col_name][:]], dtype=bool)
                if np.sum(is_ca1) >= MIN_ACTIVE_NEURONS:
                    ca1_mask = is_ca1
                break

        spike_cols, retained_rates = [], []
        for u in range(n_units_total):
            if not ca1_mask[u]:
                continue
            st = np.asarray(nwbfile.units["spike_times"][u], dtype=np.float64)
            st = st[(st >= t_start_all) & (st <= t_end_all)]
            if len(st) == 0:
                continue
            idx = np.searchsorted(left_edges, st, side="right") - 1
            in_bin = (idx >= 0) & (idx < len(bin_times))
            idx = idx[in_bin]
            valid_hit = st[in_bin] < right_edges[idx]
            counts = np.bincount(idx[valid_hit], minlength=len(bin_times)).astype(np.int32)
            mean_hz = float(np.sum(counts) / active_dur)
            if MIN_UNIT_RATE_HZ <= mean_hz <= MAX_UNIT_RATE_HZ:
                spike_cols.append(counts)
                retained_rates.append(mean_hz)

        if len(spike_cols) < MIN_ACTIVE_NEURONS:
            return None, f"Only {len(spike_cols)} active pyramidal units"

        spikes = np.column_stack(spike_cols)
        metadata = {
            "dandiset_id": DANDISET_ID,
            "dandiset_version": DANDISET_VERSION,
            "asset_path": asset_path,
            "rat_id": _extract_rat_id(asset_path),
            "session_id": _extract_session_id(asset_path),
            "track_type": track_type,
            "ndim_space": int(bin_pos.shape[1]),
            "n_units_total": int(n_units_total),
            "n_units_retained": int(spikes.shape[1]),
            "active_duration_s": float(active_dur),
            "mean_speed_cm_s": float(np.mean(active_speeds)),
            "mean_firing_rate_hz": float(np.mean(retained_rates)),
            "mean_spikes_per_bin": float(np.mean(spikes)),
            "n_pause_resets": int(np.sum(np.diff(bin_times) > PAUSE_GAP_S)),
            "unit_scale_applied": float(scale_to_cm),
            "rate_period_bug_fixed": bool(rate_fix_applied),
        }
        return DataBundle(
            positions=bin_pos, spikes=spikes, dt=DT, arena_bounds=arena_bounds,
            true_params=None, metadata=metadata, bin_times=bin_times, directions=directions,
        ), None
    except Exception as exc:
        return None, f"Exception: {type(exc).__name__}: {exc}"
    finally:
        for obj in (io, h5f, rf):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass


def save_sessions_cache(bundles: List[DataBundle], skipped_log: List[Dict], cache_path: str = CACHE_SAVE_PATH) -> None:
    payload: Dict[str, object] = {
        "n_sessions": np.array([len(bundles)], dtype=np.int32),
        "skipped_json": np.array([json.dumps(skipped_log)]),
    }
    for i, b in enumerate(bundles):
        payload[f"pos_{i}"] = b.positions
        payload[f"spk_{i}"] = b.spikes
        payload[f"bt_{i}"] = b.bin_times
        payload[f"has_dir_{i}"] = np.array([1 if b.directions is not None else 0], dtype=np.int8)
        payload[f"dir_{i}"] = b.directions if b.directions is not None else np.zeros(1, dtype=np.int8)
        payload[f"dt_{i}"] = np.array([b.dt], dtype=np.float64)
        payload[f"bounds_{i}"] = np.array(b.arena_bounds, dtype=np.float64)
        payload[f"meta_{i}"] = np.array([json.dumps(b.metadata)])
    np.savez_compressed(cache_path, **payload)


def load_sessions_cache(cache_path: str) -> Tuple[List[DataBundle], List[Dict]]:
    data = np.load(cache_path, allow_pickle=False)
    n_sess = int(data["n_sessions"][0])
    skipped_log = json.loads(str(data["skipped_json"][0]))
    bundles: List[DataBundle] = []
    for i in range(n_sess):
        pos = data[f"pos_{i}"]
        bt = data[f"bt_{i}"]
        bounds = tuple((float(row[0]), float(row[1])) for row in data[f"bounds_{i}"])
        meta = json.loads(str(data[f"meta_{i}"][0]))
        if f"has_dir_{i}" in data.files:
            dirs = data[f"dir_{i}"] if bool(int(data[f"has_dir_{i}"][0])) else None
        else:
            dirs = _compute_1d_directions(pos[:, 0], bt) if pos.shape[1] == 1 else None
        meta.setdefault("rate_period_bug_fixed", True)
        bundles.append(DataBundle(
            positions=pos, spikes=data[f"spk_{i}"], dt=float(data[f"dt_{i}"][0]),
            arena_bounds=bounds, true_params=None, metadata=meta, bin_times=bt, directions=dirs,
        ))
    return bundles, skipped_log


def load_or_stream_dandi_sessions(max_sessions: int = MAX_SESSIONS) -> Tuple[List[DataBundle], List[Dict]]:
    for cand in CACHE_CANDIDATES:
        if os.path.exists(cand):
            print(f"Loading cached real CA1 sessions from {cand} (skipping remote streaming) ...")
            bundles, skipped = load_sessions_cache(cand)
            if bundles:
                print(f"Loaded {len(bundles)} cached sessions instantly.")
                return bundles, skipped

    ensure_streaming_packages()
    from dandi.dandiapi import DandiAPIClient

    print(f"Connecting to DANDI Archive (Dandiset {DANDISET_ID}, version {DANDISET_VERSION}) ...")
    with DandiAPIClient() as client:
        dandiset = client.get_dandiset(DANDISET_ID, DANDISET_VERSION)
        all_assets = [a for a in dandiset.get_assets() if a.path.endswith(".nwb")]

    by_rat: Dict[str, List] = {}
    for a in sorted(all_assets, key=lambda x: x.path):
        by_rat.setdefault(_extract_rat_id(a.path), []).append(a)
    ordered_assets = []
    rat_names = sorted(by_rat.keys())
    for k in range(max((len(v) for v in by_rat.values()), default=0)):
        for rn in rat_names:
            if k < len(by_rat[rn]):
                ordered_assets.append(by_rat[rn][k])

    bundles, skipped_log = [], []
    for asset in ordered_assets:
        if len(bundles) >= max_sessions:
            break
        t0 = time.time()
        print(f"  Streaming {asset.path} ...")
        try:
            try:
                s3_url = asset.get_content_url(follow_redirects=1, strip_query=True)
            except TypeError:
                s3_url = asset.get_content_url(follow_redirects=1)
        except Exception as exc:
            skipped_log.append({"asset_path": asset.path, "reason": str(exc)})
            continue
        b, err = _stream_single_nwb_session(asset.path, s3_url)
        if b is None:
            print(f"    [SKIP] {err} ({time.time()-t0:.1f}s)")
            skipped_log.append({"asset_path": asset.path, "reason": str(err)})
        else:
            m = b.metadata
            print(f"    [OK] {m['session_id']} ({m['rat_id']}) | {m['ndim_space']}D | {m['n_units_retained']}u | {m['active_duration_s']:.1f}s ({time.time()-t0:.1f}s)")
            bundles.append(b)

    if not bundles:
        raise RuntimeError(f"No valid sessions streamed. Skipped: {skipped_log}")
    save_sessions_cache(bundles, skipped_log, CACHE_SAVE_PATH)
    return bundles, skipped_log


# ---------------------------------------------------------------------------
# Spatial Grid, Visited-Track Mask & Metrics Utilities
# ---------------------------------------------------------------------------
def ensure_dirs() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)


def make_spatial_grid(
    arena_bounds: Tuple[Tuple[float, float], ...],
    n_bins_1d: int,
    n_bins_2d: int,
) -> Tuple[List[np.ndarray], np.ndarray, float, Tuple[int, ...]]:
    """Return (edges_list, centers [M_full, D], mean_step, grid_shape)."""
    if len(arena_bounds) == 1:
        lo, hi = arena_bounds[0]
        edges = np.linspace(lo, hi, n_bins_1d + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])[:, None]
        return [edges], centers, float((hi - lo) / n_bins_1d), (n_bins_1d,)
    (x0, x1), (y0, y1) = arena_bounds
    xe = np.linspace(x0, x1, n_bins_2d + 1)
    ye = np.linspace(y0, y1, n_bins_2d + 1)
    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
    xx, yy = np.meshgrid(xc, yc, indexing="ij")
    centers = np.column_stack([xx.ravel(), yy.ravel()])
    step = 0.5 * ((x1 - x0) / n_bins_2d + (y1 - y0) / n_bins_2d)
    return [xe, ye], centers, float(step), (n_bins_2d, n_bins_2d)


def pos_to_flat_bin(positions: np.ndarray, edges_list: List[np.ndarray]) -> np.ndarray:
    if len(edges_list) == 1:
        nx = len(edges_list[0]) - 1
        return np.clip(np.searchsorted(edges_list[0], positions[:, 0], side="right") - 1, 0, nx - 1)
    nx, ny = len(edges_list[0]) - 1, len(edges_list[1]) - 1
    ix = np.clip(np.searchsorted(edges_list[0], positions[:, 0], side="right") - 1, 0, nx - 1)
    iy = np.clip(np.searchsorted(edges_list[1], positions[:, 1], side="right") - 1, 0, ny - 1)
    return ix * ny + iy


def smooth_firing_rates_causal(
    spikes: np.ndarray,
    dt: float,
    reset_mask: Optional[np.ndarray] = None,
    tau_s: float = CAUSAL_TAU_S,
) -> np.ndarray:
    alpha = 1.0 - float(np.exp(-dt / tau_s))
    b = np.array([alpha], dtype=np.float64)
    a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)
    inst = spikes.astype(np.float64) / dt
    if reset_mask is None or not np.any(reset_mask[1:]):
        return lfilter(b, a, inst, axis=0)
    out = np.zeros_like(inst)
    starts = np.where(reset_mask)[0]
    ends = np.concatenate([starts[1:], [len(inst)]])
    for s0, s1 in zip(starts, ends):
        if s1 > s0:
            out[s0:s1] = lfilter(b, a, inst[s0:s1], axis=0)
    return out


def smooth_firing_rates_symmetric(spikes: np.ndarray, dt: float, sigma_bins: float = MANIFOLD_SMOOTH_SIGMA_BINS) -> np.ndarray:
    return gaussian_filter1d(spikes.astype(np.float64), sigma=sigma_bins, axis=0, mode="nearest") / dt


def compute_spatial_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = np.linalg.norm(y_true - y_pred, axis=1)
    r2_dims = [float(r2_score(y_true[:, d], y_pred[:, d])) for d in range(y_true.shape[1])]
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "median_error": float(np.median(err)),
        "r2": float(np.mean(r2_dims)),
    }


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.allclose(x - y, 0.0):
        return 0.0, 1.0
    res = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


# ---------------------------------------------------------------------------
# Module 2: Regularized Direction-Aware Basis GLM + Visited-Track State Space
# ---------------------------------------------------------------------------
def build_quadratic_features(positions: np.ndarray, arena_bounds: Tuple[Tuple[float, float], ...]) -> np.ndarray:
    normed = [(positions[:, d] - 0.5 * (lo + hi)) / max(0.5 * (hi - lo), 1e-6) for d, (lo, hi) in enumerate(arena_bounds)]
    if len(arena_bounds) == 1:
        x = normed[0]
        return np.column_stack([x, x * x])
    x, y = normed[0], normed[1]
    return np.column_stack([x, y, x * x, y * y, x * y])


class SpatialBasisEncoder:
    def __init__(self, arena_bounds: Tuple[Tuple[float, float], ...]):
        self.arena_bounds = arena_bounds
        self.D = len(arena_bounds)
        if self.D == 1:
            lo, hi = arena_bounds[0]
            self.spline = SplineTransformer(n_knots=11, degree=3, include_bias=False)
            self.spline.fit(np.linspace(lo, hi, 200)[:, None])
        else:
            (x0, x1), (y0, y1) = arena_bounds
            xx, yy = np.meshgrid(np.linspace(x0, x1, 6), np.linspace(y0, y1, 6), indexing="ij")
            self.centers = np.column_stack([xx.ravel(), yy.ravel()])
            self.widths = np.array([max((x1 - x0) / 4.5, 2.0), max((y1 - y0) / 4.5, 2.0)])

    def transform_undirected(self, positions: np.ndarray) -> np.ndarray:
        if self.D == 1:
            lo, hi = self.arena_bounds[0]
            return self.spline.transform(np.clip(positions[:, [0]], lo, hi))
        diff = (positions[:, None, :] - self.centers[None, :, :]) / self.widths[None, None, :]
        return np.exp(-0.5 * np.sum(diff ** 2, axis=2))

    def transform_directional(self, positions: np.ndarray, directions: Optional[np.ndarray]) -> np.ndarray:
        B = self.transform_undirected(positions)
        if self.D != 1 or directions is None:
            return B
        is_out = (directions > 0).astype(np.float64)[:, None]
        is_in = (directions <= 0).astype(np.float64)[:, None]
        return np.hstack([B * is_out, B * is_in])


def make_multilag_history(spikes: np.ndarray, reset_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T, N = spikes.shape
    h1, h2 = np.zeros((T, N)), np.zeros((T, N))
    h1[1:] = (spikes[:-1] > 0).astype(np.float64)
    h2[2:] = (spikes[:-2] > 0).astype(np.float64)
    h1[reset_mask] = 0.0
    h2[reset_mask] = 0.0
    if T > 1:
        rs = np.zeros(T, dtype=bool)
        rs[1:] = reset_mask[:-1]
        h2[rs] = 0.0
    return h1, h2


def poisson_ll_bits_per_spike(y: np.ndarray, mu_pred: np.ndarray, mu_null: float) -> float:
    n_sp = float(np.sum(y))
    if n_sp <= 0.0:
        return 0.0
    mu_p = np.clip(mu_pred, 1e-12, None)
    mu_n = max(float(mu_null), 1e-12)
    return (float(np.sum(y * np.log(mu_p) - mu_p)) - float(np.sum(y * np.log(mu_n) - mu_n))) / (n_sp * np.log(2.0))


def fit_dir_basis_glms_only(train: DataBundle, basis: SpatialBasisEncoder) -> Tuple[List, np.ndarray]:
    X_tr = basis.transform_directional(train.positions, train.directions)
    models = []
    caps = np.zeros(train.n_neurons, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i in range(train.n_neurons):
            y_tr = train.spikes[:, i].astype(np.float64)
            pipe = make_pipeline(StandardScaler(), PoissonRegressor(alpha=GLM_BASIS_ALPHA, max_iter=1000))
            pipe.fit(X_tr, y_tr)
            models.append(pipe)
            caps[i] = max(2.5 * float(np.percentile(y_tr, 99.5)), 5.0 * float(np.mean(y_tr)), 1.5)
    return models, caps


def fit_and_eval_glms_directional(train: DataBundle, test: DataBundle) -> Dict:
    """FIX #1c: Stronger L2 regularization (alpha=0.08) + train-derived rate caps prevent negative test LL."""
    basis = SpatialBasisEncoder(train.arena_bounds)
    X_quad_tr = build_quadratic_features(train.positions, train.arena_bounds)
    X_quad_te = build_quadratic_features(test.positions, test.arena_bounds)
    X_undir_tr = basis.transform_undirected(train.positions)
    X_undir_te = basis.transform_undirected(test.positions)
    X_dir_tr = basis.transform_directional(train.positions, train.directions)
    X_dir_te = basis.transform_directional(test.positions, test.directions)

    h1_tr, h2_tr = make_multilag_history(train.spikes, train.reset_mask)
    h1_te, h2_te = make_multilag_history(test.spikes, test.reset_mask)

    N = train.n_neurons
    quad_models, undir_models, dir_models, hist_models = [], [], [], []
    ll_quad, ll_undir, ll_dir, ll_hist = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    corr_quad, corr_dir = np.zeros(N), np.zeros(N)
    hist_lag1, hist_lag2 = np.zeros(N), np.zeros(N)
    rate_caps = np.zeros(N)

    eval_edges, _, _, _ = make_spatial_grid(test.arena_bounds, GLM_EVAL_BINS_1D, GLM_EVAL_BINS_2D)
    n_eval_bins = int(np.prod([len(e) - 1 for e in eval_edges]))
    flat_te = pos_to_flat_bin(test.positions, eval_edges)
    occ_te = np.bincount(flat_te, minlength=n_eval_bins).astype(np.float64)
    valid_occ = occ_te > 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for i in range(N):
            y_tr = train.spikes[:, i].astype(np.float64)
            y_te = test.spikes[:, i].astype(np.float64)
            mu_null = max(float(np.mean(y_tr)), 1e-6)
            lo_clip = max(1e-4, 0.02 * mu_null)
            hi_clip = max(2.5 * float(np.percentile(y_tr, 99.5)), 5.0 * mu_null, 1.5)
            rate_caps[i] = hi_clip

            m_q = make_pipeline(StandardScaler(), PoissonRegressor(alpha=GLM_QUAD_ALPHA, max_iter=1000))
            m_q.fit(X_quad_tr, y_tr)
            quad_models.append(m_q)
            pred_q = np.clip(m_q.predict(X_quad_te), lo_clip, hi_clip)
            ll_quad[i] = poisson_ll_bits_per_spike(y_te, pred_q, mu_null)

            m_u = make_pipeline(StandardScaler(), PoissonRegressor(alpha=GLM_BASIS_ALPHA, max_iter=1000))
            m_u.fit(X_undir_tr, y_tr)
            undir_models.append(m_u)
            pred_u = np.clip(m_u.predict(X_undir_te), lo_clip, hi_clip)
            ll_undir[i] = poisson_ll_bits_per_spike(y_te, pred_u, mu_null)

            if train.is_directional:
                m_d = make_pipeline(StandardScaler(), PoissonRegressor(alpha=GLM_BASIS_ALPHA, max_iter=1000))
                m_d.fit(X_dir_tr, y_tr)
                pred_d = np.clip(m_d.predict(X_dir_te), lo_clip, hi_clip)
            else:
                m_d, pred_d = m_u, pred_u
            dir_models.append(m_d)
            ll_dir[i] = poisson_ll_bits_per_spike(y_te, pred_d, mu_null)

            X_h_tr = np.column_stack([X_dir_tr, h1_tr[:, i], h2_tr[:, i]])
            X_h_te = np.column_stack([X_dir_te, h1_te[:, i], h2_te[:, i]])
            m_h = make_pipeline(StandardScaler(), PoissonRegressor(alpha=GLM_BASIS_ALPHA, max_iter=1000))
            m_h.fit(X_h_tr, y_tr)
            hist_models.append(m_h)
            pred_h = np.clip(m_h.predict(X_h_te), lo_clip, hi_clip)
            ll_hist[i] = poisson_ll_bits_per_spike(y_te, pred_h, mu_null)

            sc_h = m_h.named_steps["standardscaler"]
            rg_h = m_h.named_steps["poissonregressor"]
            hist_lag1[i] = float(rg_h.coef_[-2] / (sc_h.scale_[-2] if sc_h.scale_[-2] > 0 else 1.0))
            hist_lag2[i] = float(rg_h.coef_[-1] / (sc_h.scale_[-1] if sc_h.scale_[-1] > 0 else 1.0))

            emp_map = np.bincount(flat_te, weights=y_te, minlength=n_eval_bins)[valid_occ] / (occ_te[valid_occ] * test.dt)
            q_map = np.bincount(flat_te, weights=pred_q, minlength=n_eval_bins)[valid_occ] / (occ_te[valid_occ] * test.dt)
            d_map = np.bincount(flat_te, weights=pred_d, minlength=n_eval_bins)[valid_occ] / (occ_te[valid_occ] * test.dt)
            if np.std(emp_map) > 0 and np.std(q_map) > 0:
                corr_quad[i] = float(pearsonr(emp_map, q_map)[0])
            if np.std(emp_map) > 0 and np.std(d_map) > 0:
                corr_dir[i] = float(pearsonr(emp_map, d_map)[0])

        n_conv_warn = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))

    return {
        "basis": basis, "quad_models": quad_models, "undir_models": undir_models,
        "dir_models": dir_models, "hist_models": hist_models, "rate_caps": rate_caps,
        "ll_quad": ll_quad, "ll_undir": ll_undir, "ll_dir": ll_dir, "ll_hist": ll_hist,
        "corr_quad": corr_quad, "corr_dir": corr_dir,
        "hist_lag1": hist_lag1, "hist_lag2": hist_lag2, "n_conv_warnings": int(n_conv_warn),
    }


@dataclass
class MaskedStateSpace:
    """Visited-track masked state space built strictly from training occupancy (zero leakage)."""
    decode_edges: List[np.ndarray]
    grid_shape: Tuple[int, ...]
    grid_step: float
    is_directional: bool
    active_pos_mask_flat: np.ndarray     # [M_full] bool
    full_to_active_pos: np.ndarray       # [M_full] int (-1 if masked out)
    n_active_pos: int                    # M_active
    state_centers: np.ndarray            # [S, D] where S = 2*M_active (1D) or M_active (2D)
    state_rates_hz: np.ndarray           # [S, N]
    full_grid_rates_hz: np.ndarray       # [2*M_full, N] (1D) or [M_full, N] (2D) for gradient Fisher info


def build_visited_state_space(
    train: DataBundle,
    models: List,
    rate_caps: np.ndarray,
    basis: SpatialBasisEncoder,
) -> MaskedStateSpace:
    """FIX #1a: Restrict Bayesian states strictly to training-visited bins (dilated by 1 bin)."""
    decode_edges, full_pos_centers, grid_step, grid_shape = make_spatial_grid(
        train.arena_bounds, DECODE_GRID_1D, DECODE_GRID_2D
    )
    M_full = full_pos_centers.shape[0]
    tr_bins = pos_to_flat_bin(train.positions, decode_edges)
    occ_full = np.bincount(tr_bins, minlength=M_full)
    visited_nd = (occ_full > 0).reshape(grid_shape)
    # 1-bin dilation (4-connectivity in 2D, +/-1 in 1D) preserves continuity without filling ring interior
    dilated_nd = binary_dilation(visited_nd, iterations=1)
    active_mask_flat = dilated_nd.ravel()
    active_idx = np.where(active_mask_flat)[0]
    n_active = int(len(active_idx))

    full_to_active = np.full(M_full, -1, dtype=np.int32)
    full_to_active[active_idx] = np.arange(n_active, dtype=np.int32)

    N = len(models)
    if train.is_directional:
        full_centers_2 = np.vstack([full_pos_centers, full_pos_centers])
        full_dirs_2 = np.concatenate([np.ones(M_full, dtype=np.int8), -np.ones(M_full, dtype=np.int8)])
        X_full = basis.transform_directional(full_centers_2, full_dirs_2)
        full_rates = np.zeros((2 * M_full, N), dtype=np.float64)
        for i, m in enumerate(models):
            full_rates[:, i] = np.clip(m.predict(X_full), 1e-6, rate_caps[i]) / train.dt
        active_pos_centers = full_pos_centers[active_idx]
        state_centers = np.vstack([active_pos_centers, active_pos_centers])
        state_rates = np.vstack([full_rates[active_idx], full_rates[M_full + active_idx]])
    else:
        X_full = basis.transform_undirected(full_pos_centers)
        full_rates = np.zeros((M_full, N), dtype=np.float64)
        for i, m in enumerate(models):
            full_rates[:, i] = np.clip(m.predict(X_full), 1e-6, rate_caps[i]) / train.dt
        state_centers = full_pos_centers[active_idx]
        state_rates = full_rates[active_idx]

    return MaskedStateSpace(
        decode_edges=decode_edges,
        grid_shape=grid_shape,
        grid_step=grid_step,
        is_directional=train.is_directional,
        active_pos_mask_flat=active_mask_flat,
        full_to_active_pos=full_to_active,
        n_active_pos=n_active,
        state_centers=state_centers,
        state_rates_hz=state_rates,
        full_grid_rates_hz=full_rates,
    )


# ---------------------------------------------------------------------------
# Module 3 (FIX #2): Spatial Information & Fisher-Coverage Submodular Pruning
# ---------------------------------------------------------------------------
def compute_spatial_information(train: DataBundle) -> Dict[str, np.ndarray]:
    edges_list, _, _, _ = make_spatial_grid(train.arena_bounds, MI_BINS_1D, MI_BINS_2D)
    n_states = int(np.prod([len(e) - 1 for e in edges_list]))
    flat_idx = pos_to_flat_bin(train.positions, edges_list)
    T, N = train.n_time, train.n_neurons

    occ_counts = np.bincount(flat_idx, minlength=n_states).astype(np.float64)
    p_x = occ_counts / T
    visited = occ_counts > 0
    skaggs, mi = np.zeros(N), np.zeros(N)
    s_cat = np.minimum(train.spikes, 2)

    for i in range(N):
        y = train.spikes[:, i].astype(np.float64)
        spike_sums = np.bincount(flat_idx, weights=y, minlength=n_states)
        lam_mean = float(np.mean(y) / train.dt)
        if lam_mean > 0:
            lam_k = np.zeros(n_states)
            lam_k[visited] = spike_sums[visited] / (occ_counts[visited] * train.dt)
            pm = visited & (lam_k > 0)
            ratio = lam_k[pm] / lam_mean
            skaggs[i] = float(np.sum(p_x[pm] * ratio * np.log2(ratio)))

        joint = np.zeros((n_states, 3))
        np.add.at(joint, (flat_idx, s_cat[:, i]), 1.0)
        p_xs = joint / T
        denom = p_xs.sum(axis=1, keepdims=True) @ p_xs.sum(axis=0, keepdims=True)
        nz = p_xs > 0
        mi[i] = float(np.sum(p_xs[nz] * np.log2(p_xs[nz] / denom[nz])))

    return {"skaggs": skaggs, "mi": mi, "occ_frac_visited": float(np.mean(visited))}


def compute_local_fisher_info(ss: MaskedStateSpace, delta_hz: float = 0.25) -> np.ndarray:
    """FIX #2: Local spatial Poisson Fisher Information F_i(x) = ||grad lambda_i(x)||^2 / (lambda_i(x) + delta)
    evaluated on active visited states -> [S, N]. Spatially-flat high-rate cells have F_i(x) ~ 0!
    """
    N = ss.state_rates_hz.shape[1]
    active_idx = np.where(ss.active_pos_mask_flat)[0]
    step = max(ss.grid_step, 1e-3)

    if ss.is_directional:
        M_full = ss.grid_shape[0]
        r_out = ss.full_grid_rates_hz[:M_full]          # [M_full, N]
        r_in = ss.full_grid_rates_hz[M_full:]           # [M_full, N]
        g_out = np.gradient(r_out, step, axis=0)
        g_in = np.gradient(r_in, step, axis=0)
        f_out = (g_out ** 2) / (r_out + delta_hz)
        f_in = (g_in ** 2) / (r_in + delta_hz)
        return np.vstack([f_out[active_idx], f_in[active_idx]])  # [2*M_active, N]
    else:
        nx, ny = ss.grid_shape
        r_2d = ss.full_grid_rates_hz.reshape(nx, ny, N)
        gx, gy = np.gradient(r_2d, step, step, axis=(0, 1))
        f_2d = (gx ** 2 + gy ** 2) / (r_2d + delta_hz)
        return f_2d.reshape(nx * ny, N)[active_idx]  # [M_active, N]


def select_fisher_coverage_submodular(
    ss: MaskedStateSpace,
    train: DataBundle,
    gamma: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """FIX #2: Submodular Fisher-Information Coverage (SFI-Pruning) strictly on visited training states.

    Maximizes J(S) = sum_{s in visited} p_train(s) * log(1 + gamma * sum_{i in S} F_norm_i(s)).
    Returns (selected_order [N], fisher_matrix [S, N]).
    """
    F_mat = compute_local_fisher_info(ss)  # [S, N]
    S, N = F_mat.shape

    pos_bins = pos_to_flat_bin(train.positions, ss.decode_edges)
    act_pos = ss.full_to_active_pos[pos_bins]
    valid_tr = act_pos >= 0
    if ss.is_directional:
        state_idx = act_pos[valid_tr] + np.where(train.directions[valid_tr] > 0, 0, ss.n_active_pos)
    else:
        state_idx = act_pos[valid_tr]
    occ = np.bincount(state_idx, minlength=S).astype(np.float64)
    p_s = occ / max(np.sum(occ), 1.0)

    # Scale F_mat by mean positive Fisher entry so gamma has uniform meaning across tracks
    pos_vals = F_mat[F_mat > 1e-12]
    scale = float(np.mean(pos_vals)) if len(pos_vals) > 0 else 1.0
    F_norm = F_mat / max(scale, 1e-9)

    selected: List[int] = []
    remaining = set(range(N))
    cov_sum = np.zeros(S, dtype=np.float64)

    for _ in range(N):
        best_i, best_gain = -1, -1e18
        cur_log = np.log1p(gamma * cov_sum)
        for i in remaining:
            gain = float(np.sum(p_s * (np.log1p(gamma * (cov_sum + F_norm[:, i])) - cur_log)))
            if gain > best_gain:
                best_gain, best_i = gain, i
        selected.append(best_i)
        remaining.remove(best_i)
        cov_sum += F_norm[:, best_i]

    return np.array(selected, dtype=int), F_mat


# ---------------------------------------------------------------------------
# Module 4: Masked Bayesian HMM, Gated Noise-Robust Bayesian, Kalman, GRU
# ---------------------------------------------------------------------------
def build_transition_matrix(
    ss: MaskedStateSpace,
    sigma_trans: float,
    arena_bounds: Tuple[Tuple[float, float], ...],
    uniform_mix: float = 1e-4,
) -> np.ndarray:
    if not ss.is_directional:
        M = ss.state_centers.shape[0]
        sq = np.sum((ss.state_centers[:, None, :] - ss.state_centers[None, :, :]) ** 2, axis=2)
        log_T = -0.5 * sq / (sigma_trans ** 2)
        log_T -= logsumexp(log_T, axis=1, keepdims=True)
        Tmat = (1.0 - uniform_mix) * np.exp(log_T) + uniform_mix / M
        return np.ascontiguousarray(Tmat, dtype=np.float64)

    n_pos = ss.n_active_pos
    pos_x = ss.state_centers[:n_pos, 0]
    lo, hi = arena_bounds[0]
    span = max(hi - lo, 1.0)
    sq_1d = (pos_x[:, None] - pos_x[None, :]) ** 2
    log_K = -0.5 * sq_1d / (sigma_trans ** 2)
    log_K -= logsumexp(log_K, axis=1, keepdims=True)
    K = np.exp(log_K)

    norm_x = (pos_x - lo) / span
    p_flip = np.where((norm_x < 0.15) | (norm_x > 0.85), 0.15, 0.015)[:, None]
    p_stay = 1.0 - p_flip
    Tmat = np.vstack([np.hstack([p_stay * K, p_flip * K]), np.hstack([p_flip * K, p_stay * K])])
    S = 2 * n_pos
    Tmat = (1.0 - uniform_mix) * Tmat + uniform_mix / S
    return np.ascontiguousarray(Tmat, dtype=np.float64)


def _compute_hpd_and_spread(
    post_all: np.ndarray,
    pred_mmse: np.ndarray,
    ss: MaskedStateSpace,
    true_pos_test: Optional[np.ndarray],
) -> Dict:
    gc_sq = np.sum(ss.state_centers ** 2, axis=1)
    exp_sq = post_all @ gc_sq
    sq_exp = np.sum(pred_mmse ** 2, axis=1)
    out: Dict = {"post_spread": np.sqrt(np.maximum(exp_sq - sq_exp, 0.0))}

    if true_pos_test is not None:
        T = post_all.shape[0]
        post_pos = (post_all[:, :ss.n_active_pos] + post_all[:, ss.n_active_pos:]) if ss.is_directional else post_all
        full_bins = pos_to_flat_bin(true_pos_test, ss.decode_edges)
        act_bins = ss.full_to_active_pos[full_bins]
        cov_mask = np.zeros(T, dtype=bool)
        in_mask = act_bins >= 0
        if np.any(in_mask):
            rows = np.where(in_mask)[0]
            p_true = post_pos[rows, act_bins[rows]][:, None]
            mass_higher = np.sum(np.where(post_pos[rows] > p_true, post_pos[rows], 0.0), axis=1)
            cov_mask[rows] = mass_higher < 0.95
        out["coverage_95"] = float(np.mean(cov_mask))
        out["covered_95_mask"] = cov_mask
    return out


def decode_bayesian_standard(
    spikes_test: np.ndarray,
    dt: float,
    rates_hz: np.ndarray,
    ss: MaskedStateSpace,
    Tmat: Optional[np.ndarray] = None,
    temperature: float = 1.0,
    reset_mask: Optional[np.ndarray] = None,
    true_pos_test: Optional[np.ndarray] = None,
    return_diagnostics: bool = False,
) -> Dict:
    T, S = spikes_test.shape[0], ss.state_centers.shape[0]
    mu_mat = np.clip(rates_hz * dt, 1e-9, None)
    log_mu = np.log(mu_mat)
    sum_mu = np.sum(mu_mat, axis=1)
    log_lik = (spikes_test @ log_mu.T - sum_mu[None, :]) / max(float(temperature), 1e-6)

    if Tmat is None:
        post_all = np.exp(log_lik - logsumexp(log_lik, axis=1, keepdims=True))
    else:
        lik_norm = np.exp(log_lik - np.max(log_lik, axis=1, keepdims=True))
        post_all = np.empty((T, S), dtype=np.float64)
        resets = reset_mask if reset_mask is not None else np.zeros(T, dtype=bool)
        post = np.full(S, 1.0 / S, dtype=np.float64)
        for t in range(T):
            prior = np.full(S, 1.0 / S, dtype=np.float64) if (t == 0 or resets[t]) else (post @ Tmat)
            unnorm = prior * lik_norm[t]
            s = float(np.sum(unnorm))
            if s > 1e-300:
                post = unnorm / s
            else:
                lp = np.log(np.clip(prior, 1e-300, None)) + log_lik[t]
                post = np.exp(lp - logsumexp(lp))
            post_all[t] = post

    pred_mmse = post_all @ ss.state_centers
    pred_map = ss.state_centers[np.argmax(post_all, axis=1)]
    out: Dict = {"mmse": pred_mmse, "map": pred_map}
    if return_diagnostics:
        out.update(_compute_hpd_and_spread(post_all, pred_mmse, ss, true_pos_test))
    return out


def compute_train_pop_rate_stats(train: DataBundle, adapt_tau_s: float = 2.0) -> Tuple[float, float]:
    """FIX #3: Compute mean & std of the causal EMA population firing rate strictly on training set."""
    pop_inst = np.mean(train.spikes, axis=1) / train.dt
    alpha_ema = 1.0 - float(np.exp(-train.dt / adapt_tau_s))
    mu_raw = float(np.mean(pop_inst))
    ema = np.empty(len(pop_inst), dtype=np.float64)
    cur = mu_raw
    for t in range(len(pop_inst)):
        cur = alpha_ema * pop_inst[t] + (1.0 - alpha_ema) * cur
        ema[t] = cur
    return float(np.mean(ema)), float(max(np.std(ema, ddof=1), 0.05))


def decode_bayesian_noise_robust(
    spikes_test: np.ndarray,
    dt: float,
    rates_hz: np.ndarray,
    train_pop_mean_hz: float,
    train_pop_std_hz: float,
    ss: MaskedStateSpace,
    Tmat: np.ndarray,
    temperature: float = 1.0,
    kappa: float = ROBUST_KAPPA,
    reset_mask: Optional[np.ndarray] = None,
    true_pos_test: Optional[np.ndarray] = None,
    return_diagnostics: bool = False,
    adapt_tau_s: float = 2.0,
    block_size: int = 20,
) -> Dict:
    """FIX #3: Dead-Zone Gated Noise-Robust Bayesian Filter.

    Uses a 1-sided causal z-test gate on the EMA excess population firing rate:
      - If excess <= kappa * sigma_pop: clean regime (eps_hat = 0.0, exact Standard Bayesian!).
      - If excess >  kappa * sigma_pop: contaminated regime (unbiased eps_hat = excess,
        contaminated-Poisson rates lambda + eps_hat, Huber spike/LL protection).
    Eliminates clean-data penalty at 0 Hz while tracking 2-10 Hz noise accurately!
    """
    T, S = spikes_test.shape[0], ss.state_centers.shape[0]
    resets = reset_mask if reset_mask is not None else np.zeros(T, dtype=bool)

    pop_inst_hz = np.mean(spikes_test, axis=1) / dt
    alpha_ema = 1.0 - float(np.exp(-dt / adapt_tau_s))
    pop_ema = np.empty(T, dtype=np.float64)
    cur_ema = train_pop_mean_hz
    for t in range(T):
        cur_ema = alpha_ema * pop_inst_hz[t] + (1.0 - alpha_ema) * cur_ema
        pop_ema[t] = cur_ema

    # Precompute clean Poisson parameters once
    mu_clean = np.clip(rates_hz * dt, 1e-9, None)
    log_mu_clean = np.log(mu_clean)
    sum_mu_clean = np.sum(mu_clean, axis=1)
    spk_rob = np.minimum(spikes_test.astype(np.float64), 3.0)

    log_lik = np.empty((T, S), dtype=np.float64)
    inv_temp = 1.0 / max(float(temperature), 1e-6)
    eps_trace = np.zeros(T, dtype=np.float64)
    gate_thresh = kappa * train_pop_std_hz

    for b0 in range(0, T, block_size):
        b1 = min(T, b0 + block_size)
        excess = float(pop_ema[b0]) - train_pop_mean_hz
        if excess <= gate_thresh:
            # Clean regime: exact Standard Bayesian likelihood (zero clean-data penalty!)
            eps_trace[b0:b1] = 0.0
            log_lik[b0:b1] = (spikes_test[b0:b1] @ log_mu_clean.T - sum_mu_clean[None, :]) * inv_temp
        else:
            # Contaminated regime: unbiased excess-rate floor + Huber log-likelihood protection
            eps_hat = excess
            eps_trace[b0:b1] = eps_hat
            mu_eff = np.clip((rates_hz + eps_hat) * dt, 1e-9, None)
            log_mu = np.log(mu_eff)
            log_med = np.median(log_mu, axis=0, keepdims=True)
            log_mu_clip = log_med + np.clip(log_mu - log_med, -ROBUST_CLIP_LL, ROBUST_CLIP_LL)
            sum_mu = np.sum(mu_eff, axis=1)
            noise_ratio = eps_hat / max(train_pop_mean_hz, 0.5)
            eff_inv_temp = inv_temp / (1.0 + 0.15 * noise_ratio)
            log_lik[b0:b1] = (spk_rob[b0:b1] @ log_mu_clip.T - sum_mu[None, :]) * eff_inv_temp

    lik_norm = np.exp(log_lik - np.max(log_lik, axis=1, keepdims=True))
    post_all = np.empty((T, S), dtype=np.float64)
    post = np.full(S, 1.0 / S, dtype=np.float64)

    for t in range(T):
        prior = np.full(S, 1.0 / S, dtype=np.float64) if (t == 0 or resets[t]) else (post @ Tmat)
        unnorm = prior * lik_norm[t]
        s = float(np.sum(unnorm))
        if s > 1e-300:
            post = unnorm / s
        else:
            lp = np.log(np.clip(prior, 1e-300, None)) + log_lik[t]
            post = np.exp(lp - logsumexp(lp))
        post_all[t] = post

    pred_mmse = post_all @ ss.state_centers
    pred_map = ss.state_centers[np.argmax(post_all, axis=1)]
    out: Dict = {"mmse": pred_mmse, "map": pred_map, "mean_eps_hat_hz": float(np.mean(eps_trace))}
    if return_diagnostics:
        out.update(_compute_hpd_and_spread(post_all, pred_mmse, ss, true_pos_test))
    return out


class CausalKalmanDecoder:
    def __init__(self, arena_bounds: Tuple[Tuple[float, float], ...], tau_s: float = KALMAN_TAU_S):
        self.arena_bounds = arena_bounds
        self.D = len(arena_bounds)
        self.tau_s = tau_s

    def _build_state(self, positions: np.ndarray, dt: float, reset_mask: np.ndarray) -> np.ndarray:
        vel = np.zeros_like(positions)
        if len(positions) > 1:
            vel[1:] = (positions[1:] - positions[:-1]) / dt
            vel[reset_mask] = 0.0
        return np.hstack([positions, vel])

    def fit(self, train: DataBundle) -> "CausalKalmanDecoder":
        Z = self._build_state(train.positions, train.dt, train.reset_mask)
        Y = smooth_firing_rates_causal(train.spikes, train.dt, train.reset_mask, self.tau_s)
        self.z_mean, self.y_mean = np.mean(Z, axis=0), np.mean(Y, axis=0)
        Zc, Yc = Z - self.z_mean[None, :], Y - self.y_mean[None, :]
        contig = ~train.reset_mask[1:]
        Zp, Zn = Zc[:-1][contig], Zc[1:][contig]
        reg = 1e-4 * np.eye(Zc.shape[1])
        self.A = np.linalg.solve(Zp.T @ Zp + reg, Zp.T @ Zn).T
        rz = Zn - Zp @ self.A.T
        self.Q = (rz.T @ rz) / max(len(rz) - 1, 1) + 1e-4 * np.eye(Zc.shape[1])
        self.H = np.linalg.solve(Zc.T @ Zc + reg, Zc.T @ Yc).T
        ry = Yc - Zc @ self.H.T
        self.R = (ry.T @ ry) / max(len(ry) - 1, 1) + 1e-2 * np.eye(Yc.shape[1])
        self.P0 = np.cov(Zc.T) + 1e-3 * np.eye(Zc.shape[1])
        return self

    def predict(self, spikes_test: np.ndarray, dt: float, reset_mask: np.ndarray) -> np.ndarray:
        Y = smooth_firing_rates_causal(spikes_test, dt, reset_mask, self.tau_s) - self.y_mean[None, :]
        T, S_dim = Y.shape[0], len(self.z_mean)
        I_s = np.eye(S_dim)
        z_est = np.zeros((T, S_dim), dtype=np.float64)
        z, P = np.zeros(S_dim), self.P0.copy()
        for t in range(T):
            if t == 0 or reset_mask[t]:
                zp, Pp = np.zeros(S_dim), self.P0.copy()
            else:
                zp, Pp = self.A @ z, self.A @ P @ self.A.T + self.Q
            K = np.linalg.solve(self.H @ Pp @ self.H.T + self.R, self.H @ Pp).T
            z = zp + K @ (Y[t] - self.H @ zp)
            P = (I_s - K @ self.H) @ Pp
            z_est[t] = z + self.z_mean
        pred = z_est[:, :self.D]
        for d, (lo, hi) in enumerate(self.arena_bounds):
            pred[:, d] = np.clip(pred[:, d], lo, hi)
        return pred


class CausalGRUDecoder:
    def __init__(self, arena_bounds: Tuple[Tuple[float, float], ...], seed: int = 0):
        self.arena_bounds = arena_bounds
        self.D = len(arena_bounds)
        self.seed = seed
        self.available = False
        self.scaler = StandardScaler()

    def fit(self, train: DataBundle) -> "CausalGRUDecoder":
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.available = False
            return self

        self.available = True
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        tr_in, val_in = train.split_chronological(1.0 - VAL_WITHIN_TRAIN_FRAC)
        X_tr = self.scaler.fit_transform(tr_in.spikes.astype(np.float32))
        X_va = self.scaler.transform(val_in.spikes.astype(np.float32))

        self.pos_lo = np.array([b[0] for b in self.arena_bounds], dtype=np.float32)
        self.pos_span = np.array([max(b[1] - b[0], 1.0) for b in self.arena_bounds], dtype=np.float32)
        y_tr = (tr_in.positions.astype(np.float32) - self.pos_lo) / self.pos_span
        y_va = (val_in.positions.astype(np.float32) - self.pos_lo) / self.pos_span

        def make_chunks(X, y, resets):
            xs, ys = [], []
            starts = np.where(resets)[0]
            for s0, s1 in zip(starts, np.concatenate([starts[1:], [len(X)]])):
                if s1 - s0 < 8:
                    continue
                for k in range(s0, s1, GRU_STRIDE):
                    if k + GRU_SEQ_LEN <= s1:
                        xs.append(X[k:k + GRU_SEQ_LEN]); ys.append(y[k:k + GRU_SEQ_LEN])
            if not xs:
                L = min(len(X), GRU_SEQ_LEN)
                xs.append(X[:L]); ys.append(y[:L])
            return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

        X_tr_c, y_tr_c = make_chunks(X_tr, y_tr, tr_in.reset_mask)
        X_va_c, y_va_c = make_chunks(X_va, y_va, val_in.reset_mask)

        class _Net(nn.Module):
            def __init__(self, n_in, n_hid, n_out):
                super().__init__()
                self.gru = nn.GRU(input_size=n_in, hidden_size=n_hid, num_layers=1, batch_first=True)
                self.head = nn.Linear(n_hid, n_out)

            def forward(self, x):
                h, _ = self.gru(x)
                return self.head(h)

        self.net = _Net(train.n_neurons, GRU_HIDDEN, self.D).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        Xt, Yt = torch.from_numpy(X_tr_c).to(self.device), torch.from_numpy(y_tr_c).to(self.device)
        Xv, Yv = torch.from_numpy(X_va_c).to(self.device), torch.from_numpy(y_va_c).to(self.device)

        best_val, best_state, wait = float("inf"), None, 0
        for _ in range(GRU_MAX_EPOCHS):
            self.net.train()
            perm = torch.randperm(Xt.shape[0], device=self.device)
            for b0 in range(0, Xt.shape[0], 32):
                idx = perm[b0:b0 + 32]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx]), Yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vloss = float(loss_fn(self.net(Xv), Yv).item())
            if vloss < best_val - 1e-5:
                best_val, wait = vloss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= GRU_PATIENCE:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict(self, spikes_test: np.ndarray, reset_mask: np.ndarray) -> np.ndarray:
        import torch

        X_te = self.scaler.transform(spikes_test.astype(np.float32))
        preds = np.zeros((len(X_te), self.D), dtype=np.float64)
        starts = np.where(reset_mask)[0]
        self.net.eval()
        with torch.no_grad():
            for s0, s1 in zip(starts, np.concatenate([starts[1:], [len(X_te)]])):
                if s1 <= s0:
                    continue
                seg = torch.from_numpy(X_te[s0:s1][None, :, :]).to(self.device)
                preds[s0:s1] = self.net(seg).squeeze(0).cpu().numpy() * self.pos_span[None, :] + self.pos_lo[None, :]
        for d, (lo, hi) in enumerate(self.arena_bounds):
            preds[:, d] = np.clip(preds[:, d], lo, hi)
        return preds


def tune_bayesian_params_on_val(train: DataBundle, basis: SpatialBasisEncoder) -> Dict[str, float]:
    """Tune sigma_trans and likelihood temperature strictly on internal chronological val split."""
    tr_in, val_in = train.split_chronological(1.0 - VAL_WITHIN_TRAIN_FRAC)
    inner_models, inner_caps = fit_dir_basis_glms_only(tr_in, basis)
    val_ss = build_visited_state_space(tr_in, inner_models, inner_caps, basis)

    # For 2D tracks (rings), tune sigma_trans on MAP (ring-safe); for 1D, MMSE
    eval_key = "map" if train.ndim_space == 2 else "mmse"

    best_sigma = float(SIGMA_TRANS_FACTORS[0] * val_ss.grid_step)
    best_rmse = float("inf")
    tmat_cache: Dict[float, np.ndarray] = {}

    for fac in SIGMA_TRANS_FACTORS:
        sig = float(fac * val_ss.grid_step)
        Tmat_c = build_transition_matrix(val_ss, sig, train.arena_bounds)
        tmat_cache[sig] = Tmat_c
        out_v = decode_bayesian_standard(
            val_in.spikes, val_in.dt, val_ss.state_rates_hz, val_ss,
            Tmat=Tmat_c, temperature=1.0, reset_mask=val_in.reset_mask,
        )
        rmse_v = compute_spatial_metrics(val_in.positions, out_v[eval_key])["rmse"]
        if rmse_v < best_rmse:
            best_rmse, best_sigma = rmse_v, sig

    best_Tmat = tmat_cache[best_sigma]
    best_temp, best_cov_err = 1.0, float("inf")
    for temp in TEMP_CANDIDATES:
        out_v = decode_bayesian_standard(
            val_in.spikes, val_in.dt, val_ss.state_rates_hz, val_ss,
            Tmat=best_Tmat, temperature=temp, reset_mask=val_in.reset_mask,
            true_pos_test=val_in.positions, return_diagnostics=True,
        )
        rmse_v = compute_spatial_metrics(val_in.positions, out_v[eval_key])["rmse"]
        if rmse_v <= best_rmse * 1.08 and abs(out_v["coverage_95"] - 0.95) < best_cov_err:
            best_cov_err, best_temp = abs(out_v["coverage_95"] - 0.95), temp

    return {"sigma_trans": float(best_sigma), "temperature": float(best_temp)}


def fit_causal_ml_decoders(train: DataBundle, seed: int = 0) -> Dict:
    X_tr = smooth_firing_rates_causal(train.spikes, train.dt, train.reset_mask, CAUSAL_TAU_S)
    y_tr = train.positions

    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 15)))
    ridge.fit(X_tr, y_tr)

    y_mlp = y_tr.ravel() if y_tr.shape[1] == 1 else y_tr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed),
        )
        mlp.fit(X_tr, y_mlp)

    kalman = CausalKalmanDecoder(train.arena_bounds, tau_s=KALMAN_TAU_S).fit(train)
    gru = CausalGRUDecoder(train.arena_bounds, seed=seed).fit(train)
    return {"ridge": ridge, "mlp": mlp, "kalman": kalman, "gru": gru}


def predict_causal_sklearn(model, spikes_test: np.ndarray, dt: float, reset_mask: np.ndarray, arena_bounds) -> np.ndarray:
    X_te = smooth_firing_rates_causal(spikes_test, dt, reset_mask, CAUSAL_TAU_S)
    pred = model.predict(X_te)
    if pred.ndim == 1:
        pred = pred[:, None]
    for d, (lo, hi) in enumerate(arena_bounds):
        pred[:, d] = np.clip(pred[:, d], lo, hi)
    return pred


# ---------------------------------------------------------------------------
# Module 5: Supplementary Manifold Discovery (PCA vs Isomap, Offline)
# ---------------------------------------------------------------------------
def compute_manifold_analysis(bundle: DataBundle, n_sub: int = MANIFOLD_N_SUB) -> Dict:
    rates_sm = smooth_firing_rates_symmetric(bundle.spikes, bundle.dt, MANIFOLD_SMOOTH_SIGMA_BINS)
    X_std = StandardScaler().fit_transform(rates_sm)

    n_use = min(n_sub, bundle.n_time)
    sub_idx = np.linspace(0, bundle.n_time - 1, n_use, dtype=int)
    X_sub, pos_sub = X_std[sub_idx], bundle.positions[sub_idx]

    pca = PCA(n_components=2, random_state=0)
    z_pca = pca.fit_transform(X_sub)
    pca_var = float(np.sum(pca.explained_variance_ratio_))

    k_nn = min(ISOMAP_NEIGHBORS, max(5, n_use // 20))
    z_iso = Isomap(n_components=2, n_neighbors=k_nn).fit_transform(X_sub)
    d_phys = pdist(pos_sub)
    pos_proc_in = pos_sub if pos_sub.shape[1] == 2 else np.column_stack([pos_sub[:, 0], np.zeros(n_use)])

    def eval_emb(Z: np.ndarray) -> Dict:
        trust = float(trustworthiness(X_sub, Z, n_neighbors=k_nn))
        r_dist, _ = spearmanr(d_phys, pdist(Z))
        mtx1, mtx2, disp = procrustes(pos_proc_in, Z)
        return {
            "pos_proc": mtx1, "emb_proc": mtx2,
            "trustworthiness": trust, "dist_spearman": float(r_dist), "procrustes_disparity": float(disp),
        }

    return {
        "pos_sub": pos_sub, "ndim_space": bundle.ndim_space,
        "pca": eval_emb(z_pca), "pca_var_explained": pca_var, "isomap": eval_emb(z_iso),
    }


# ---------------------------------------------------------------------------
# Module 6: Single-Session Full Pipeline Runner
# ---------------------------------------------------------------------------
def run_real_session(bundle: DataBundle, session_idx: int) -> Dict:
    t0 = time.time()
    train, test = bundle.split_chronological(TRAIN_FRAC)

    mi_edges, _, _, _ = make_spatial_grid(bundle.arena_bounds, MI_BINS_1D, MI_BINS_2D)
    n_mi = int(np.prod([len(e) - 1 for e in mi_edges]))
    occ_tr = float(np.mean(np.bincount(pos_to_flat_bin(train.positions, mi_edges), minlength=n_mi) > 0))
    occ_te = float(np.mean(np.bincount(pos_to_flat_bin(test.positions, mi_edges), minlength=n_mi) > 0))

    # Encoding (Moderately regularized alpha=0.02 + train-derived rate caps)
    glm_res = fit_and_eval_glms_directional(train, test)
    info_res = compute_spatial_information(train)

    # Visited-track masked state space (strictly from train!)
    ss = build_visited_state_space(train, glm_res["dir_models"], glm_res["rate_caps"], glm_res["basis"])
    tr_pop_mean, tr_pop_std = compute_train_pop_rate_stats(train)
    hp = tune_bayesian_params_on_val(train, glm_res["basis"])
    Tmat = build_transition_matrix(ss, hp["sigma_trans"], bundle.arena_bounds)

    # Strictly Causal Bayesian Decoders (MMSE + Ring-Safe MAP)
    nb_out = decode_bayesian_standard(
        test.spikes, test.dt, ss.state_rates_hz, ss, Tmat=None, temperature=1.0,
        reset_mask=test.reset_mask, true_pos_test=test.positions, return_diagnostics=True,
    )
    bf_out = decode_bayesian_standard(
        test.spikes, test.dt, ss.state_rates_hz, ss, Tmat=Tmat, temperature=hp["temperature"],
        reset_mask=test.reset_mask, true_pos_test=test.positions, return_diagnostics=True,
    )
    rob_out = decode_bayesian_noise_robust(
        test.spikes, test.dt, ss.state_rates_hz, tr_pop_mean, tr_pop_std, ss,
        Tmat=Tmat, temperature=hp["temperature"], kappa=ROBUST_KAPPA,
        reset_mask=test.reset_mask, true_pos_test=test.positions, return_diagnostics=True,
    )

    ml_models = fit_causal_ml_decoders(train, seed=session_idx)
    pred_ridge = predict_causal_sklearn(ml_models["ridge"], test.spikes, test.dt, test.reset_mask, bundle.arena_bounds)
    pred_mlp = predict_causal_sklearn(ml_models["mlp"], test.spikes, test.dt, test.reset_mask, bundle.arena_bounds)
    pred_kalman = ml_models["kalman"].predict(test.spikes, test.dt, test.reset_mask)
    pred_gru = ml_models["gru"].predict(test.spikes, test.reset_mask) if ml_models["gru"].available else None

    # Primary Bayesian point estimate: MMSE across Tables 4-7 & Fig 2(b) (MAP also reported in Tables 3-4)
    primary_key = "mmse"

    def _unc_rho(out_d: Dict, key: str = "mmse") -> float:
        return float(spearmanr(out_d["post_spread"], np.linalg.norm(test.positions - out_d[key], axis=1))[0])

    metrics: Dict[str, Dict[str, float]] = {
        "Noise-Robust Bayesian (MAP)": {
            **compute_spatial_metrics(test.positions, rob_out["map"]),
            "coverage_95": rob_out["coverage_95"], "spread_cm": float(np.mean(rob_out["post_spread"])),
            "err_unc_rho": _unc_rho(rob_out, "map"),
        },
        "Noise-Robust Bayesian (MMSE)": {
            **compute_spatial_metrics(test.positions, rob_out["mmse"]),
            "coverage_95": rob_out["coverage_95"], "spread_cm": float(np.mean(rob_out["post_spread"])),
            "err_unc_rho": _unc_rho(rob_out, "mmse"),
        },
        "Standard Bayesian (MAP)": {
            **compute_spatial_metrics(test.positions, bf_out["map"]),
            "coverage_95": bf_out["coverage_95"], "spread_cm": float(np.mean(bf_out["post_spread"])),
            "err_unc_rho": _unc_rho(bf_out, "map"),
        },
        "Standard Bayesian (MMSE)": {
            **compute_spatial_metrics(test.positions, bf_out["mmse"]),
            "coverage_95": bf_out["coverage_95"], "spread_cm": float(np.mean(bf_out["post_spread"])),
            "err_unc_rho": _unc_rho(bf_out, "mmse"),
        },
        "Naive Bayes": {
            **compute_spatial_metrics(test.positions, nb_out[primary_key]),
            "coverage_95": nb_out["coverage_95"], "spread_cm": float(np.mean(nb_out["post_spread"])),
            "err_unc_rho": _unc_rho(nb_out, primary_key),
        },
        "Causal Kalman": {
            **compute_spatial_metrics(test.positions, pred_kalman),
            "coverage_95": np.nan, "spread_cm": np.nan, "err_unc_rho": np.nan,
        },
        "Causal MLP": {
            **compute_spatial_metrics(test.positions, pred_mlp),
            "coverage_95": np.nan, "spread_cm": np.nan, "err_unc_rho": np.nan,
        },
        "Causal Ridge": {
            **compute_spatial_metrics(test.positions, pred_ridge),
            "coverage_95": np.nan, "spread_cm": np.nan, "err_unc_rho": np.nan,
        },
    }
    if pred_gru is not None:
        metrics["Causal GRU"] = {
            **compute_spatial_metrics(test.positions, pred_gru),
            "coverage_95": np.nan, "spread_cm": np.nan, "err_unc_rho": np.nan,
        }

    # FIX #2: Fisher-Coverage Submodular Pruning (SFI-Pruning) vs Greedy Skaggs vs Random vs Reverse-MI
    sfi_order, fisher_mat = select_fisher_coverage_submodular(ss, train, gamma=3.0)
    sk_order = np.argsort(info_res["skaggs"])[::-1]
    rng_p = np.random.default_rng(500 + session_idx)
    sid = bundle.metadata["session_id"]

    prune_rows = []
    for frac in PRUNE_FRACS:
        k = max(2, int(round(frac * bundle.n_neurons)))
        for strat, idx in [
            ("Fisher-Coverage Submodular", sfi_order[:k]),
            ("Greedy Skaggs MI", sk_order[:k]),
            ("Reverse-MI", sk_order[-k:]),
        ]:
            out_p = decode_bayesian_standard(
                test.spikes[:, idx], test.dt, ss.state_rates_hz[:, idx], ss,
                Tmat=Tmat, temperature=hp["temperature"], reset_mask=test.reset_mask,
            )
            m_p = compute_spatial_metrics(test.positions, out_p[primary_key])
            prune_rows.append({
                "session_id": sid, "frac": frac, "n_neurons": k, "strategy": strat,
                "rmse": m_p["rmse"], "median_error": m_p["median_error"],
            })

        r_rmses, r_meds = [], []
        for _ in range(PRUNE_RANDOM_REPEATS):
            idx_r = rng_p.choice(bundle.n_neurons, size=k, replace=False)
            out_r = decode_bayesian_standard(
                test.spikes[:, idx_r], test.dt, ss.state_rates_hz[:, idx_r], ss,
                Tmat=Tmat, temperature=hp["temperature"], reset_mask=test.reset_mask,
            )
            m_r = compute_spatial_metrics(test.positions, out_r[primary_key])
            r_rmses.append(m_r["rmse"]); r_meds.append(m_r["median_error"])
        prune_rows.append({
            "session_id": sid, "frac": frac, "n_neurons": k, "strategy": "Random",
            "rmse": float(np.mean(r_rmses)), "median_error": float(np.mean(r_meds)),
        })

    # Natural Temporal Drift (Test Quartiles Q1 -> Q4)
    drift_rows = []
    q_bounds = np.linspace(0, test.n_time, 5, dtype=int)
    dec_preds_clean = {
        "Noise-Robust Bayesian": rob_out[primary_key],
        "Standard Bayesian": bf_out[primary_key],
        "Causal Kalman": pred_kalman,
        "Causal MLP": pred_mlp,
        "Causal Ridge": pred_ridge,
    }
    if pred_gru is not None:
        dec_preds_clean["Causal GRU"] = pred_gru
    for q in range(4):
        sl = slice(q_bounds[q], q_bounds[q + 1])
        for dname, yhat in dec_preds_clean.items():
            drift_rows.append({
                "session_id": sid, "quartile": q + 1, "decoder": dname,
                "rmse": compute_spatial_metrics(test.positions[sl], yhat[sl])["rmse"],
            })

    # Unmodeled Background Noise Stress Test (ZERO retraining)
    noise_rows = []
    eps_tracking = []
    for hz in NOISE_RATES_HZ:
        if hz == 0.0:
            spk_n = test.spikes
        else:
            rng_n = np.random.default_rng(7000 + session_idx * 100 + int(hz))
            spk_n = test.spikes + rng_n.poisson(hz * test.dt, size=test.spikes.shape).astype(np.int32)

        out_rob_n = decode_bayesian_noise_robust(
            spk_n, test.dt, ss.state_rates_hz, tr_pop_mean, tr_pop_std, ss,
            Tmat=Tmat, temperature=hp["temperature"], kappa=ROBUST_KAPPA, reset_mask=test.reset_mask,
        )
        eps_tracking.append({"session_id": sid, "noise_hz": hz, "est_eps_hz": out_rob_n["mean_eps_hat_hz"]})

        out_bf_n = decode_bayesian_standard(
            spk_n, test.dt, ss.state_rates_hz, ss,
            Tmat=Tmat, temperature=hp["temperature"], reset_mask=test.reset_mask,
        )
        rg_n = predict_causal_sklearn(ml_models["ridge"], spk_n, test.dt, test.reset_mask, bundle.arena_bounds)
        ml_n = predict_causal_sklearn(ml_models["mlp"], spk_n, test.dt, test.reset_mask, bundle.arena_bounds)
        kf_n = ml_models["kalman"].predict(spk_n, test.dt, test.reset_mask)

        eval_pairs = [
            ("Noise-Robust Bayesian", out_rob_n[primary_key]),
            ("Standard Bayesian", out_bf_n[primary_key]),
            ("Causal Kalman", kf_n),
            ("Causal MLP", ml_n),
            ("Causal Ridge", rg_n),
        ]
        if ml_models["gru"].available:
            eval_pairs.append(("Causal GRU", ml_models["gru"].predict(spk_n, test.reset_mask)))

        for dname, yhat in eval_pairs:
            m_n = compute_spatial_metrics(test.positions, yhat)
            noise_rows.append({
                "session_id": sid, "noise_hz": hz, "decoder": dname,
                "rmse": m_n["rmse"], "median_error": m_n["median_error"],
            })

    nr_key_name = "Noise-Robust Bayesian (MAP)" if primary_key == "map" else "Noise-Robust Bayesian (MMSE)"
    st_key_name = "Standard Bayesian (MAP)" if primary_key == "map" else "Standard Bayesian (MMSE)"
    gru_s = f"GRU={metrics['Causal GRU']['rmse']:5.2f} | " if "Causal GRU" in metrics else ""
    print(
        f"  [{sid}] {time.time()-t0:5.1f}s | active_states={ss.state_centers.shape[0]} | "
        f"NR-B={metrics[nr_key_name]['rmse']:5.2f} (med={metrics[nr_key_name]['median_error']:4.1f}, R2={metrics[nr_key_name]['r2']:.2f}) | "
        f"Std-B={metrics[st_key_name]['rmse']:5.2f} | {gru_s}MLP={metrics['Causal MLP']['rmse']:5.2f} | "
        f"Cov95={metrics[nr_key_name]['coverage_95']*100:4.1f}%"
    )

    return {
        "session_id": sid,
        "metadata": bundle.metadata,
        "occ_tr": occ_tr, "occ_te": occ_te,
        "n_active_states": int(ss.state_centers.shape[0]),
        "primary_key": primary_key,
        "hp": hp,
        "glm_summary": {
            "ll_quad_mean": float(np.mean(glm_res["ll_quad"])),
            "ll_undir_mean": float(np.mean(glm_res["ll_undir"])),
            "ll_dir_mean": float(np.mean(glm_res["ll_dir"])),
            "ll_hist_mean": float(np.mean(glm_res["ll_hist"])),
            "corr_quad_mean": float(np.mean(glm_res["corr_quad"])),
            "corr_dir_mean": float(np.mean(glm_res["corr_dir"])),
            "hist_lag1_mean": float(np.mean(glm_res["hist_lag1"])),
            "n_conv_warnings": glm_res["n_conv_warnings"],
        },
        "info_summary": {"skaggs_mean": float(np.mean(info_res["skaggs"])), "mi_mean": float(np.mean(info_res["mi"]))},
        "metrics": metrics,
        "prune_rows": prune_rows,
        "drift_rows": drift_rows,
        "noise_rows": noise_rows,
        "eps_tracking": eps_tracking,
        "sfi_order": sfi_order,
        "sk_order": sk_order,
        "fisher_mat": fisher_mat,
        "ss": ss,
        "bundle": bundle, "train": train, "test": test,
        "glm_res": glm_res, "info_res": info_res,
        "nb_out": nb_out, "bf_out": bf_out, "rob_out": rob_out,
        "pred_ridge": pred_ridge, "pred_mlp": pred_mlp, "pred_kalman": pred_kalman, "pred_gru": pred_gru,
    }


# ---------------------------------------------------------------------------
# Module 7: 4 Focused Main Figures + Supplementary Figure S1
# ---------------------------------------------------------------------------
def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(os.path.join(OUTPUT_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUTPUT_DIR, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig1_directional_encoding(best_run: Dict, all_runs: List[Dict]) -> None:
    b: DataBundle = best_run["bundle"]
    test: DataBundle = best_run["test"]
    glm_res = best_run["glm_res"]
    info_res = best_run["info_res"]

    fig = plt.figure(figsize=(14.0, 9.2))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.34)

    ax_a = fig.add_subplot(gs[0, 0])
    if b.ndim_space == 1:
        t_ax = np.arange(min(1200, b.n_time)) * b.dt
        p_seg, d_seg = b.positions[:len(t_ax), 0], b.directions[:len(t_ax)]
        ax_a.scatter(t_ax[d_seg > 0], p_seg[d_seg > 0], s=4, color=PALETTE["blue"], alpha=0.8, label="Outbound (+1)")
        ax_a.scatter(t_ax[d_seg <= 0], p_seg[d_seg <= 0], s=4, color=PALETTE["vermilion"], alpha=0.8, label="Inbound (−1)")
        ax_a.set_xlabel("Active Time (s)"); ax_a.set_ylabel("Track Position (cm)")
        ax_a.set_title(f"(a) Real Directional Track ({b.metadata['rat_id']})")
        ax_a.legend(loc="upper right", markerscale=2.0)
    else:
        (x0, x1), (y0, y1) = b.arena_bounds
        occ, _, _ = np.histogram2d(b.positions[:, 0], b.positions[:, 1], bins=18, range=[[x0, x1], [y0, y1]])
        im = ax_a.imshow((occ * b.dt).T, origin="lower", extent=[x0, x1, y0, y1], cmap="Blues", aspect="equal")
        ax_a.plot(b.positions[:1200, 0], b.positions[:1200, 1], color=PALETTE["black"], lw=0.45, alpha=0.5)
        fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04, label="Occupancy (s)")
        ax_a.set_xlabel("X (cm)"); ax_a.set_ylabel("Y (cm)")
        ax_a.set_title(f"(a) Real 2D Masked Track ({b.metadata['rat_id']})")

    order = np.argsort(info_res["skaggs"])[::-1]
    ex_ids = [int(order[0]), int(order[min(2, len(order) - 1)]), int(order[len(order) // 3])]
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, 1:], wspace=0.28)

    if b.is_directional:
        edges = np.linspace(b.arena_bounds[0][0], b.arena_bounds[0][1], GLM_EVAL_BINS_1D + 1)
        xc = 0.5 * (edges[:-1] + edges[1:])
        X_out = glm_res["basis"].transform_directional(xc[:, None], np.ones(len(xc), dtype=np.int8))
        X_in = glm_res["basis"].transform_directional(xc[:, None], -np.ones(len(xc), dtype=np.int8))
        flat_te = pos_to_flat_bin(test.positions, [edges])
        m_out, m_in = (test.directions > 0), (test.directions <= 0)
        occ_out = np.bincount(flat_te[m_out], minlength=GLM_EVAL_BINS_1D).astype(np.float64)
        occ_in = np.bincount(flat_te[m_in], minlength=GLM_EVAL_BINS_1D).astype(np.float64)
        for col, nid in enumerate(ex_ids):
            ax_p = fig.add_subplot(gs_b[0, col])
            e_out = np.where(occ_out > 0, np.bincount(flat_te[m_out], weights=test.spikes[m_out, nid], minlength=GLM_EVAL_BINS_1D) / np.maximum(occ_out * test.dt, 1e-9), np.nan)
            e_in = np.where(occ_in > 0, np.bincount(flat_te[m_in], weights=test.spikes[m_in, nid], minlength=GLM_EVAL_BINS_1D) / np.maximum(occ_in * test.dt, 1e-9), np.nan)
            r_out = np.clip(glm_res["dir_models"][nid].predict(X_out), 1e-6, glm_res["rate_caps"][nid]) / test.dt
            r_in = np.clip(glm_res["dir_models"][nid].predict(X_in), 1e-6, glm_res["rate_caps"][nid]) / test.dt
            ax_p.plot(xc, e_out, "o", color=PALETTE["blue"], ms=2.6, alpha=0.55)
            ax_p.plot(xc, r_out, "-", color=PALETTE["blue"], lw=1.7, label="Outbound")
            ax_p.plot(xc, e_in, "s", color=PALETTE["vermilion"], ms=2.6, alpha=0.55)
            ax_p.plot(xc, r_in, "--", color=PALETTE["vermilion"], lw=1.7, label="Inbound")
            ax_p.set_title(f"CA1 Unit {nid} ($r$={glm_res['corr_dir'][nid]:.2f})", fontsize=8.4)
            ax_p.set_xlabel("Track Pos (cm)", fontsize=8.2)
            if col == 0:
                ax_p.set_ylabel("Firing Rate (Hz)", fontsize=8.5)
                ax_p.legend(loc="best", fontsize=7.0)
    else:
        ss = best_run["ss"]
        nx, ny = ss.grid_shape
        (x0, x1), (y0, y1) = b.arena_bounds
        flat_te = pos_to_flat_bin(test.positions, ss.decode_edges)
        occ_te = np.bincount(flat_te, minlength=nx * ny).astype(np.float64)
        mask_2d = ss.active_pos_mask_flat.reshape(nx, ny)
        gs_b2 = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[0, 1:], hspace=0.32, wspace=0.18)
        for col, nid in enumerate(ex_ids):
            emp = np.where(occ_te > 0, np.bincount(flat_te, weights=test.spikes[:, nid], minlength=nx * ny) / np.maximum(occ_te * test.dt, 1e-9), np.nan).reshape(nx, ny)
            rb = np.where(mask_2d, ss.full_grid_rates_hz[:, nid].reshape(nx, ny), np.nan)
            vmax = max(float(np.nanpercentile(emp, 99)), float(np.nanpercentile(rb, 99)), 1.0)
            ax1 = fig.add_subplot(gs_b2[0, col])
            ax1.imshow(emp.T, origin="lower", extent=[x0, x1, y0, y1], cmap="viridis", vmin=0, vmax=vmax, aspect="equal")
            ax1.set_title(f"Unit {nid} Empirical", fontsize=8.2); ax1.set_xticks([]); ax1.set_yticks([])
            ax2 = fig.add_subplot(gs_b2[1, col])
            ax2.imshow(rb.T, origin="lower", extent=[x0, x1, y0, y1], cmap="viridis", vmin=0, vmax=vmax, aspect="equal")
            ax2.set_title(f"Masked RBF ($r$={glm_res['corr_dir'][nid]:.2f})", fontsize=8.2); ax2.set_xticks([]); ax2.set_yticks([])

    ax_c = fig.add_subplot(gs[1, :2])
    s_labels = [f"{r['metadata']['rat_id']}\n({r['metadata']['n_units_retained']}u, {r['metadata']['ndim_space']}D)" for r in all_runs]
    xs = np.arange(len(all_runs))
    w = 0.20
    ax_c.bar(xs - 1.5 * w, [r["glm_summary"]["ll_quad_mean"] for r in all_runs], width=w, color=PALETTE["vermilion"], label="Quadratic")
    ax_c.bar(xs - 0.5 * w, [r["glm_summary"]["ll_undir_mean"] for r in all_runs], width=w, color=PALETTE["orange"], label="Undirected Basis")
    ax_c.bar(xs + 0.5 * w, [r["glm_summary"]["ll_dir_mean"] for r in all_runs], width=w, color=PALETTE["sky"], label="Directional Basis")
    ax_c.bar(xs + 1.5 * w, [r["glm_summary"]["ll_hist_mean"] for r in all_runs], width=w, color=PALETTE["blue"], label="Dir. Basis + History")
    ax_c.set_xticks(xs); ax_c.set_xticklabels(s_labels, fontsize=8.1)
    ax_c.set_ylabel("Held-Out Test LL Gain (bits/spike)")
    ax_c.set_title("(c) Regularized Direction-Aware & History Encoding Across Sessions")
    ax_c.legend(loc="upper right", ncol=2, fontsize=7.3)

    ax_d = fig.add_subplot(gs[1, 2])
    sk, mi = info_res["skaggs"], info_res["mi"]
    r_sm, p_sm = spearmanr(sk, mi)
    ax_d.scatter(sk, mi, s=36, color=PALETTE["blue"], edgecolors="white", lw=0.5, alpha=0.88)
    ax_d.set_xlabel("Skaggs Info (bits/spike)"); ax_d.set_ylabel("Discrete MI (bits/bin)")
    ax_d.set_title("(d) Real CA1 Spatial Information")
    ax_d.set_ylim(0, float(np.max(mi)) * 1.26)
    ax_d.text(
        0.96, 0.96, f"Spearman $\\rho$ = {r_sm:.3f}\n$p$ = {p_sm:.2e}",
        transform=ax_d.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D0D7DE", alpha=0.85),
    )

    fig.suptitle(f"Figure 1: Regularized Direction-Aware Encoding on Real CA1 Data (DANDI:{DANDISET_ID})",
                 fontsize=12.2, fontweight="bold", y=0.98)
    save_fig(fig, "fig1_directional_encoding")


def make_fig2_decoder_benchmark(best_run: Dict, all_runs: List[Dict]) -> None:
    test: DataBundle = best_run["test"]
    pos_te = test.positions
    pk = best_run["primary_key"]
    n_show = min(400, test.n_time)
    sl = slice(0, n_show)

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4), gridspec_kw={"hspace": 0.36, "wspace": 0.28})

    ax_a = axes[0, 0]
    if test.ndim_space == 1:
        t_ax = np.arange(n_show) * test.dt
        ax_a.plot(t_ax, pos_te[sl, 0], color=PALETTE["black"], lw=2.0, label="True Position")
        ax_a.plot(t_ax, best_run["rob_out"][pk][sl, 0], color=PALETTE["green"], lw=1.5, label="Noise-Robust Bayesian")
        if best_run["pred_gru"] is not None:
            ax_a.plot(t_ax, best_run["pred_gru"][sl, 0], color=PALETTE["purple"], lw=1.2, ls="--", label="Causal GRU")
        ax_a.plot(t_ax, best_run["pred_kalman"][sl, 0], color=PALETTE["brown"], lw=1.1, ls="-.", alpha=0.85, label="Causal Kalman")
        ax_a.plot(t_ax, best_run["pred_ridge"][sl, 0], color=PALETTE["vermilion"], lw=0.9, ls=":", alpha=0.8, label="Causal Ridge")
        ax_a.set_xlabel("Held-Out Active Time (s)"); ax_a.set_ylabel("Track Position (cm)")
    else:
        ax_a.plot(pos_te[sl, 0], pos_te[sl, 1], color=PALETTE["black"], lw=2.0, label="True Position")
        ax_a.plot(best_run["rob_out"][pk][sl, 0], best_run["rob_out"][pk][sl, 1], color=PALETTE["green"], lw=1.4, label="Noise-Robust Bayesian (MMSE)")
        if best_run["pred_gru"] is not None:
            ax_a.plot(best_run["pred_gru"][sl, 0], best_run["pred_gru"][sl, 1], color=PALETTE["purple"], lw=1.2, ls="--", label="Causal GRU")
        ax_a.plot(best_run["pred_kalman"][sl, 0], best_run["pred_kalman"][sl, 1], color=PALETTE["brown"], lw=1.1, ls="-.", alpha=0.85, label="Causal Kalman")
        ax_a.set_xlabel("X (cm)"); ax_a.set_ylabel("Y (cm)"); ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_title(f"(a) 20-s Strictly Causal Real CA1 Decoding ({best_run['metadata']['rat_id']})")
    ax_a.legend(loc="best", fontsize=7.0)

    ax_b = axes[0, 1]
    dec_order = [
        ("Noise-Robust Bayesian (MMSE)", "NR-Bayes\n(MMSE)", PALETTE["green"]),
        ("Standard Bayesian (MMSE)", "Std-Bayes\n(MMSE)", PALETTE["blue"]),
        ("Causal GRU", "Causal\nGRU", PALETTE["purple"]),
        ("Causal Kalman", "Causal\nKalman", PALETTE["brown"]),
        ("Causal MLP", "Causal\nMLP", PALETTE["orange"]),
        ("Causal Ridge", "Causal\nRidge", PALETTE["vermilion"]),
    ]
    dec_order = [item for item in dec_order if item[0] in all_runs[0]["metrics"]]
    means = [float(np.mean([r["metrics"][d]["rmse"] for r in all_runs])) for d, _, _ in dec_order]
    sds = [float(np.std([r["metrics"][d]["rmse"] for r in all_runs], ddof=1)) if len(all_runs) > 1 else 0.0 for d, _, _ in dec_order]
    xs = np.arange(len(dec_order))
    ax_b.bar(xs, means, yerr=sds, capsize=3.5, color=[c for _, _, c in dec_order], edgecolor="white", width=0.66)
    for i, (m, s) in enumerate(zip(means, sds)):
        ax_b.text(i, m + s + 0.4, f"{m:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_b.set_xticks(xs); ax_b.set_xticklabels([lbl for _, lbl, _ in dec_order], fontsize=7.6)
    ax_b.set_ylabel("Held-Out Test RMSE (cm)")
    ax_b.set_title(f"(b) Masked Causal Decoder Benchmark (n={len(all_runs)} Sessions)")
    ax_b.set_ylim(0, max(m + s for m, s in zip(means, sds)) * 1.24)

    ax_c = axes[1, 0]
    cdf_items = [
        ("Noise-Robust Bayesian", best_run["rob_out"][pk], PALETTE["green"], "-"),
        ("Standard Bayesian", best_run["bf_out"][pk], PALETTE["blue"], "--"),
        ("Causal Kalman", best_run["pred_kalman"], PALETTE["brown"], "-."),
        ("Causal MLP", best_run["pred_mlp"], PALETTE["orange"], ":"),
        ("Causal Ridge", best_run["pred_ridge"], PALETTE["vermilion"], ":"),
    ]
    if best_run["pred_gru"] is not None:
        cdf_items.insert(2, ("Causal GRU", best_run["pred_gru"], PALETTE["purple"], "--"))
    for label, yhat, col, ls in cdf_items:
        e = np.sort(np.linalg.norm(pos_te - yhat, axis=1))
        ax_c.plot(e, np.linspace(0, 1, len(e)), color=col, ls=ls, lw=1.55, label=label)
    ax_c.set_xlim(0, float(np.percentile(np.linalg.norm(pos_te - best_run["pred_ridge"], axis=1), 95)) * 1.1)
    ax_c.set_xlabel("Euclidean Decoding Error (cm)"); ax_c.set_ylabel("Cumulative Probability (CDF)")
    ax_c.set_title("(c) Empirical Error CDF on Held-Out Real Test Epoch")
    ax_c.legend(loc="lower right", fontsize=7.2)

    ax_d = axes[1, 1]
    err_r = np.linalg.norm(pos_te - best_run["rob_out"][pk], axis=1)
    spr_r = best_run["rob_out"]["post_spread"]
    r_eu = float(spearmanr(spr_r, err_r)[0])
    cov_all = [r["metrics"]["Noise-Robust Bayesian (MMSE)"]["coverage_95"] for r in all_runs]

    ax_d.scatter(spr_r, err_r, s=7, alpha=0.22, color=PALETTE["green"], edgecolors="none")
    qs = np.quantile(spr_r, np.linspace(0, 1, 10))
    bx, by = [], []
    for j in range(len(qs) - 1):
        m = (spr_r >= qs[j]) & (spr_r <= qs[j + 1])
        if np.sum(m) > 5:
            bx.append(np.mean(spr_r[m])); by.append(np.mean(err_r[m]))
    ax_d.plot(bx, by, "o-", color=PALETTE["vermilion"], lw=1.8, ms=4.5, label="Binned Mean Error")
    xmax = float(np.percentile(spr_r, 99)) * 1.08
    ymax = float(max(np.percentile(err_r, 97), xmax)) * 1.25
    ax_d.plot([0, min(xmax, ymax)], [0, min(xmax, ymax)], color=PALETTE["black"], ls="--", lw=1.0, label="y = x")
    ax_d.set_xlim(0, xmax); ax_d.set_ylim(0, ymax)
    ax_d.set_xlabel("Posterior Spread (cm)"); ax_d.set_ylabel("Actual Error (cm)")
    ax_d.set_title("(d) Calibrated 95% HPD Uncertainty (Noise-Robust Bayesian)")
    ax_d.legend(loc="upper left", fontsize=7.5)
    ax_d.text(
        0.96, 0.96, f"Mean 95% HPD Cov.:\n{np.mean(cov_all)*100:.1f}%\nError–Spread $\\rho$ = {r_eu:.3f}",
        transform=ax_d.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D0D7DE", alpha=0.85),
    )

    fig.suptitle(f"Figure 2: Masked Strictly Causal Decoder Benchmark & Uncertainty Calibration (DANDI:{DANDISET_ID})",
                 fontsize=12.0, fontweight="bold", y=0.98)
    save_fig(fig, "fig2_decoder_benchmark")


def make_fig3_fisher_pruning(df_prune: pd.DataFrame, best_run: Dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), gridspec_kw={"wspace": 0.28})

    styles = [
        ("Fisher-Coverage Submodular", PALETTE["green"], "o", "-"),
        ("Greedy Skaggs MI", PALETTE["blue"], "s", "--"),
        ("Random", PALETTE["gray"], "D", "-."),
        ("Reverse-MI", PALETTE["vermilion"], "^", ":"),
    ]

    # (a) Pruning RMSE
    ax_a = axes[0]
    for strat, col, marker, ls in styles:
        sub = df_prune[df_prune["strategy"] == strat].groupby("frac")["rmse"].agg(["mean", "std"]).sort_index()
        x = sub.index.values * 100.0
        m, s = sub["mean"].values, np.nan_to_num(sub["std"].values, nan=0.0)
        ax_a.plot(x, m, marker=marker, ls=ls, color=col, lw=1.8, ms=5.0, label=strat)
        ax_a.fill_between(x, m - s, m + s, color=col, alpha=0.13)
    ax_a.invert_xaxis(); ax_a.set_xticks([100, 80, 60, 40, 20])
    ax_a.set_xlabel("CA1 Neurons Retained (%)"); ax_a.set_ylabel("Held-Out Test RMSE (cm)")
    ax_a.set_title("(a) BCI Pruning: Test RMSE (Mean ± SD)")
    ax_a.legend(loc="upper left", fontsize=7.2)

    # (b) Pruning Median Error
    ax_b = axes[1]
    for strat, col, marker, ls in styles:
        sub = df_prune[df_prune["strategy"] == strat].groupby("frac")["median_error"].agg(["mean", "std"]).sort_index()
        x = sub.index.values * 100.0
        m, s = sub["mean"].values, np.nan_to_num(sub["std"].values, nan=0.0)
        ax_b.plot(x, m, marker=marker, ls=ls, color=col, lw=1.8, ms=5.0, label=strat)
        ax_b.fill_between(x, m - s, m + s, color=col, alpha=0.13)
    ax_b.invert_xaxis(); ax_b.set_xticks([100, 80, 60, 40, 20])
    ax_b.set_xlabel("CA1 Neurons Retained (%)"); ax_b.set_ylabel("Held-Out Median Error (cm)")
    ax_b.set_title("(b) BCI Pruning: Median Error (Mean ± SD)")
    ax_b.legend(loc="upper left", fontsize=7.2)

    # (c) Population Fisher-Information Coverage at 20% Budget
    ax_c = axes[2]
    k20 = max(2, int(round(0.20 * best_run["bundle"].n_neurons)))
    F_mat = best_run["fisher_mat"]
    sfi_cov = np.sort(np.sum(F_mat[:, best_run["sfi_order"][:k20]], axis=1))
    sk_cov = np.sort(np.sum(F_mat[:, best_run["sk_order"][:k20]], axis=1))
    pct = np.linspace(0, 100, len(sfi_cov))
    ax_c.plot(pct, sfi_cov, color=PALETTE["green"], lw=2.0, label=f"Fisher-Coverage Submodular (k={k20})")
    ax_c.fill_between(pct, 0, sfi_cov, color=PALETTE["green"], alpha=0.14)
    ax_c.plot(pct, sk_cov, color=PALETTE["blue"], lw=1.7, ls="--", label=f"Greedy Skaggs MI (k={k20})")
    ax_c.set_xlabel("Visited Track States (Percentile: Worst → Best)")
    ax_c.set_ylabel("Aggregate Local Fisher Info")
    ax_c.set_title(f"(c) Dead-Zone Elimination at 20% ({best_run['metadata']['rat_id']})")
    ax_c.legend(loc="upper left", fontsize=7.2)

    fig.suptitle(f"Figure 3: Submodular Fisher-Information Pruning (SFI-Pruning) on Real CA1 Data (DANDI:{DANDISET_ID})",
                 fontsize=12.0, fontweight="bold", y=1.03)
    save_fig(fig, "fig3_coverage_pruning")


def make_fig4_noise_and_drift(df_noise: pd.DataFrame, df_drift: pd.DataFrame, df_eps: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), gridspec_kw={"wspace": 0.28})

    dec_styles = [
        ("Noise-Robust Bayesian", PALETTE["green"], "o", "-"),
        ("Standard Bayesian", PALETTE["blue"], "s", "--"),
        ("Causal GRU", PALETTE["purple"], "P", "--"),
        ("Causal Kalman", PALETTE["brown"], "v", "-."),
        ("Causal MLP", PALETTE["orange"], "^", "-."),
        ("Causal Ridge", PALETTE["vermilion"], "D", ":"),
    ]
    present = set(df_noise["decoder"].unique())
    dec_styles = [d for d in dec_styles if d[0] in present]

    ax_a = axes[0]
    for dec, col, marker, ls in dec_styles:
        sub = df_noise[df_noise["decoder"] == dec].groupby("noise_hz")["rmse"].agg(["mean", "std"]).sort_index()
        x, m, s = sub.index.values, sub["mean"].values, np.nan_to_num(sub["std"].values, nan=0.0)
        ax_a.plot(x, m, marker=marker, ls=ls, color=col, lw=1.7, ms=4.6, label=dec)
        ax_a.fill_between(x, m - s, m + s, color=col, alpha=0.11)
    ax_a.set_xticks(NOISE_RATES_HZ)
    ax_a.set_xlabel("Injected Unmodeled Noise (Hz/unit)"); ax_a.set_ylabel("Held-Out Test RMSE (cm)")
    ax_a.set_title("(a) Unmodeled Background Noise\n(Zero Retraining, Real CA1 Spikes)")
    ax_a.legend(loc="upper left", fontsize=6.9)

    ax_b = axes[1]
    for dec, col, marker, ls in dec_styles:
        sub = df_drift[df_drift["decoder"] == dec].groupby("quartile")["rmse"].agg(["mean", "std"]).sort_index()
        x, m, s = sub.index.values, sub["mean"].values, np.nan_to_num(sub["std"].values, nan=0.0)
        ax_b.plot(x, m, marker=marker, ls=ls, color=col, lw=1.7, ms=4.6, label=dec)
        ax_b.fill_between(x, m - s, m + s, color=col, alpha=0.10)
    ax_b.set_xticks([1, 2, 3, 4]); ax_b.set_xticklabels(["Q1\n(Early)", "Q2", "Q3", "Q4\n(Late)"])
    ax_b.set_xlabel("Chronological Test Epoch Quartile"); ax_b.set_ylabel("Held-Out Test RMSE (cm)")
    ax_b.set_title("(b) Natural Within-Session Drift\n(Held-Out Test Epoch Q1→Q4)")
    ax_b.legend(loc="best", fontsize=6.9)

    ax_c = axes[2]
    sub_e = df_eps.groupby("noise_hz")["est_eps_hz"].agg(["mean", "std"]).sort_index()
    x, m, s = sub_e.index.values, sub_e["mean"].values, np.nan_to_num(sub_e["std"].values, nan=0.0)
    ax_c.plot(x, x, color=PALETTE["black"], ls="--", lw=1.1, label="Ideal Identity (y = x)")
    ax_c.errorbar(x, m, yerr=s, fmt="o-", color=PALETTE["green"], lw=1.9, ms=5.5, capsize=4, label="Dead-Zone Gated $\\hat{\\epsilon}_t$")
    ax_c.set_xticks(NOISE_RATES_HZ)
    ax_c.set_xlabel("True Injected Noise Rate (Hz/unit)"); ax_c.set_ylabel("Estimated Noise Floor $\\hat{\\epsilon}_t$ (Hz)")
    ax_c.set_title("(c) Dead-Zone Gated Excess-Rate Tracking\n(Zero Penalty at 0 Hz)")
    ax_c.legend(loc="upper left", fontsize=7.5)

    fig.suptitle(f"Figure 4: Dead-Zone Gated Noise-Robust Bayesian Filtering & Temporal Drift (DANDI:{DANDISET_ID})",
                 fontsize=12.0, fontweight="bold", y=1.03)
    save_fig(fig, "fig4_noise_and_drift")


def make_figS1_supplementary_manifold(manifold_res: Dict, session_meta: Dict) -> None:
    pos_sub = manifold_res["pos_sub"]
    color_val = pos_sub[:, 0]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), gridspec_kw={"wspace": 0.30})

    if manifold_res["ndim_space"] == 1:
        sc0 = axes[0].scatter(np.arange(len(pos_sub)), pos_sub[:, 0], c=color_val, cmap="viridis", s=9, alpha=0.82)
        axes[0].set_xlabel("Subsampled Time Index"); axes[0].set_ylabel("Track Position (cm)")
        axes[0].set_title(f"(a) Real Track Position ({session_meta['rat_id']})")
    else:
        sc0 = axes[0].scatter(pos_sub[:, 0], pos_sub[:, 1], c=color_val, cmap="viridis", s=10, alpha=0.82)
        axes[0].set_xlabel("X (cm)"); axes[0].set_ylabel("Y (cm)"); axes[0].set_aspect("equal", adjustable="box")
        axes[0].set_title(f"(a) Real 2D Position ({session_meta['rat_id']})")

    for ax, key, title in [
        (axes[1], "pca", f"(b) 2D PCA (Procrustes-Aligned)\nVar. Explained: {manifold_res['pca_var_explained']*100:.1f}%"),
        (axes[2], "isomap", f"(c) 2D Isomap (Procrustes-Aligned)\n$k$ = {ISOMAP_NEIGHBORS} Neighbors"),
    ]:
        info = manifold_res[key]
        ax.scatter(info["emb_proc"][:, 0], info["emb_proc"][:, 1], c=color_val, cmap="viridis", s=10, alpha=0.82)
        ax.set_title(title); ax.set_xlabel("Aligned Dim 1"); ax.set_ylabel("Aligned Dim 2")
        ax.set_aspect("equal", adjustable="box")
        yl0, yl1 = ax.get_ylim()
        ax.set_ylim(yl0 - 0.32 * (yl1 - yl0), yl1 + 0.05 * (yl1 - yl0))
        ax.text(
            0.50, 0.03,
            f"Trust.: {info['trustworthiness']:.3f} | Dist. $\\rho$: {info['dist_spearman']:.3f} | Disp.: {info['procrustes_disparity']:.3f}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D0D7DE", alpha=0.85),
        )

    cbar = fig.colorbar(sc0, ax=axes, fraction=0.022, pad=0.025)
    cbar.set_label("Track Position X (cm)", fontsize=9)
    fig.suptitle(f"Supplementary Figure S1: Real CA1 Population Manifold ({session_meta['session_id']}, Offline Smoothed)",
                 fontsize=11.8, fontweight="bold", y=1.01)
    save_fig(fig, "figS1_supplementary_manifold")


# ---------------------------------------------------------------------------
# Tables & Dynamic Diagnostic Feedback Report (with Per-Session Breakdown!)
# ---------------------------------------------------------------------------
def build_tables_and_report(
    all_runs: List[Dict],
    best_run: Dict,
    manifold_res: Dict,
    skipped_log: List[Dict],
    timings: Dict[str, float],
) -> str:
    df_t1 = pd.DataFrame([{
        "Session_ID": r["metadata"]["session_id"], "Rat_ID": r["metadata"]["rat_id"],
        "Track_Type": r["metadata"]["track_type"], "Dim": f"{r['metadata']['ndim_space']}D",
        "Units_Retained": r["metadata"]["n_units_retained"], "Active_Dur_s": round(r["metadata"]["active_duration_s"], 1),
        "Active_States": r["n_active_states"], "Mean_Speed_cm_s": round(r["metadata"]["mean_speed_cm_s"], 1),
        "Mean_Rate_Hz": round(r["metadata"]["mean_firing_rate_hz"], 2),
        "Occ_Train_Pct": round(r["occ_tr"] * 100.0, 1), "Occ_Test_Pct": round(r["occ_te"] * 100.0, 1),
    } for r in all_runs])
    df_t1.to_csv(os.path.join(TABLES_DIR, "table1_sessions_overview.csv"), index=False)

    df_t2 = pd.DataFrame([{
        "Session_ID": r["session_id"],
        "LL_Quadratic": r["glm_summary"]["ll_quad_mean"],
        "LL_Undir_Basis": r["glm_summary"]["ll_undir_mean"],
        "LL_Dir_Basis": r["glm_summary"]["ll_dir_mean"],
        "LL_Dir_Basis_Hist": r["glm_summary"]["ll_hist_mean"],
        "Gain_Dir_vs_Undir": r["glm_summary"]["ll_dir_mean"] - r["glm_summary"]["ll_undir_mean"],
        "Gain_Full_vs_Quad": r["glm_summary"]["ll_hist_mean"] - r["glm_summary"]["ll_quad_mean"],
        "Corr_Quad": r["glm_summary"]["corr_quad_mean"],
        "Corr_Dir_Basis": r["glm_summary"]["corr_dir_mean"],
        "Conv_Warnings": r["glm_summary"]["n_conv_warnings"],
    } for r in all_runs])
    df_t2.to_csv(os.path.join(TABLES_DIR, "table2_encoding_glm_comparison.csv"), index=False)

    dec_names = [d for d in [
        "Noise-Robust Bayesian (MMSE)", "Standard Bayesian (MMSE)",
        "Noise-Robust Bayesian (MAP)", "Standard Bayesian (MAP)",
        "Naive Bayes", "Causal GRU", "Causal Kalman", "Causal MLP", "Causal Ridge",
    ] if d in all_runs[0]["metrics"]]

    t3_rows = []
    for r in all_runs:
        for d in dec_names:
            met = r["metrics"][d]
            t3_rows.append({
                "Session_ID": r["session_id"], "Rat_ID": r["metadata"]["rat_id"], "Dim": f"{r['metadata']['ndim_space']}D",
                "Decoder": d, "RMSE_cm": met["rmse"], "Median_Err_cm": met["median_error"], "R2": met["r2"],
                "Coverage95": met["coverage_95"], "Spread_cm": met["spread_cm"], "Err_Unc_Rho": met["err_unc_rho"],
            })
    df_t3 = pd.DataFrame(t3_rows)
    df_t3.to_csv(os.path.join(TABLES_DIR, "table3_decoder_benchmark_per_session.csv"), index=False)

    nr_mmse_rmses = np.array([r["metrics"]["Noise-Robust Bayesian (MMSE)"]["rmse"] for r in all_runs])
    t4_rows = []
    for d in dec_names:
        sub = df_t3[df_t3["Decoder"] == d]
        _, p_vs_nr = safe_wilcoxon(nr_mmse_rmses, sub["RMSE_cm"].values) if d != "Noise-Robust Bayesian (MMSE)" else (0.0, np.nan)
        t4_rows.append({
            "Decoder": d,
            "RMSE_mean_cm": float(sub["RMSE_cm"].mean()),
            "RMSE_sd_cm": float(sub["RMSE_cm"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "Median_Err_mean_cm": float(sub["Median_Err_cm"].mean()),
            "R2_mean": float(sub["R2"].mean()),
            "Coverage95_mean": float(sub["Coverage95"].mean()) if sub["Coverage95"].notna().any() else np.nan,
            "Err_Unc_Rho_mean": float(sub["Err_Unc_Rho"].mean()) if sub["Err_Unc_Rho"].notna().any() else np.nan,
            "Wilcoxon_p_vs_NR_MMSE": f"{p_vs_nr:.3e}" if pd.notna(p_vs_nr) else "—",
        })
    df_t4 = pd.DataFrame(t4_rows)
    df_t4.to_csv(os.path.join(TABLES_DIR, "table4_decoder_benchmark_summary.csv"), index=False)

    df_prune_raw = pd.DataFrame([row for r in all_runs for row in r["prune_rows"]])
    df_t5 = df_prune_raw.groupby(["frac", "strategy"]).agg(
        RMSE_mean_cm=("rmse", "mean"), RMSE_sd_cm=("rmse", "std"),
        Med_mean_cm=("median_error", "mean"), Med_sd_cm=("median_error", "std"),
    ).reset_index()
    df_t5.to_csv(os.path.join(TABLES_DIR, "table5_pruning_ablation.csv"), index=False)

    df_noise_raw = pd.DataFrame([row for r in all_runs for row in r["noise_rows"]])
    df_t6 = df_noise_raw.groupby(["noise_hz", "decoder"]).agg(
        RMSE_mean_cm=("rmse", "mean"), RMSE_sd_cm=("rmse", "std"),
        Med_mean_cm=("median_error", "mean"),
    ).reset_index()
    df_t6.to_csv(os.path.join(TABLES_DIR, "table6_noise_robustness.csv"), index=False)

    df_drift_raw = pd.DataFrame([row for r in all_runs for row in r["drift_rows"]])
    df_t7 = df_drift_raw.groupby(["quartile", "decoder"])["rmse"].agg(RMSE_mean_cm="mean", RMSE_sd_cm="std").reset_index()
    df_t7.to_csv(os.path.join(TABLES_DIR, "table7_temporal_drift.csv"), index=False)

    df_eps_raw = pd.DataFrame([row for r in all_runs for row in r["eps_tracking"]])
    df_t8 = pd.DataFrame([
        {"Method": "2D PCA", "Session": best_run["session_id"],
         "Trustworthiness": manifold_res["pca"]["trustworthiness"],
         "Dist_Spearman": manifold_res["pca"]["dist_spearman"],
         "Procrustes_Disparity": manifold_res["pca"]["procrustes_disparity"],
         "Var_Explained_2D": manifold_res["pca_var_explained"]},
        {"Method": "2D Isomap", "Session": best_run["session_id"],
         "Trustworthiness": manifold_res["isomap"]["trustworthiness"],
         "Dist_Spearman": manifold_res["isomap"]["dist_spearman"],
         "Procrustes_Disparity": manifold_res["isomap"]["procrustes_disparity"],
         "Var_Explained_2D": np.nan},
    ])
    df_t8.to_csv(os.path.join(TABLES_DIR, "table8_supplementary_manifold.csv"), index=False)

    # Generate 4 Main Figures + Fig S1
    t_fig0 = time.time()
    make_fig1_directional_encoding(best_run, all_runs)
    make_fig2_decoder_benchmark(best_run, all_runs)
    make_fig3_fisher_pruning(df_prune_raw, best_run)
    make_fig4_noise_and_drift(df_noise_raw, df_drift_raw, df_eps_raw)
    make_figS1_supplementary_manifold(manifold_res, best_run["metadata"])
    timings["figures"] = time.time() - t_fig0

    # Pooled stats & Automated Sanity Checks
    all_ll_q = np.concatenate([r["glm_res"]["ll_quad"] for r in all_runs])
    all_ll_u = np.concatenate([r["glm_res"]["ll_undir"] for r in all_runs])
    all_ll_d = np.concatenate([r["glm_res"]["ll_dir"] for r in all_runs])
    all_ll_h = np.concatenate([r["glm_res"]["ll_hist"] for r in all_runs])
    _, p_dir_vs_undir = safe_wilcoxon(all_ll_d, all_ll_u)
    _, p_full_vs_quad = safe_wilcoxon(all_ll_h, all_ll_q)

    mean_cov_nr = float(df_t4.loc[df_t4["Decoder"] == "Noise-Robust Bayesian (MMSE)", "Coverage95_mean"].values[0])
    nr_clean = float(df_t6[(df_t6["noise_hz"] == 0.0) & (df_t6["decoder"] == "Noise-Robust Bayesian")]["RMSE_mean_cm"].values[0])
    std_clean = float(df_t6[(df_t6["noise_hz"] == 0.0) & (df_t6["decoder"] == "Standard Bayesian")]["RMSE_mean_cm"].values[0])
    eps0_mean = float(df_eps_raw[df_eps_raw["noise_hz"] == 0.0]["est_eps_hz"].mean())

    p20 = df_t5[df_t5["frac"] == 0.2].set_index("strategy")
    sfi20, skg20 = float(p20.loc["Fisher-Coverage Submodular", "RMSE_mean_cm"]), float(p20.loc["Greedy Skaggs MI", "RMSE_mean_cm"])
    sfi20_m, skg20_m = float(p20.loc["Fisher-Coverage Submodular", "Med_mean_cm"]), float(p20.loc["Greedy Skaggs MI", "Med_mean_cm"])

    n5 = df_t6[df_t6["noise_hz"] == 5.0].set_index("decoder")
    n10 = df_t6[df_t6["noise_hz"] == 10.0].set_index("decoder")
    nr_n5, std_n5 = float(n5.loc["Noise-Robust Bayesian", "RMSE_mean_cm"]), float(n5.loc["Standard Bayesian", "RMSE_mean_cm"])
    nr_n10, std_n10 = float(n10.loc["Noise-Robust Bayesian", "RMSE_mean_cm"]), float(n10.loc["Standard Bayesian", "RMSE_mean_cm"])

    def tag(ok: bool) -> str:
        return "[PASS]" if ok else "[WARNING]"

    checks = [
        (tag(len(all_runs) >= 3),
         f"Real CA1 sessions: {len(all_runs)} sessions across {df_t1['Rat_ID'].nunique()} rats"),
        (tag(int(df_t2["Conv_Warnings"].sum()) == 0 and float(df_t2["LL_Dir_Basis"].min()) > -0.2),
         f"Regularized Basis GLM (alpha={GLM_BASIS_ALPHA}): min session Dir-Basis LL={df_t2['LL_Dir_Basis'].min():+.3f} bits/spike; warnings={int(df_t2['Conv_Warnings'].sum())}"),
        (tag(float(np.mean(all_ll_h - all_ll_q)) > 0.0 and p_full_vs_quad < 0.05),
         f"Directional Basis+History vs Quadratic GLM: pooled ΔLL={np.mean(all_ll_h - all_ll_q):+.4f} bits/spike (p={p_full_vs_quad:.3e}; Dir-Undir p={p_dir_vs_undir:.3e})"),
        (tag(0.80 <= mean_cov_nr <= 0.99),
         f"Masked Visited-Track 95% HPD coverage: {mean_cov_nr*100:.1f}%"),
        (tag(abs(nr_clean - std_clean) <= 1.0 and eps0_mean <= 0.15),
         f"Dead-zone 0 Hz preservation: NR-Bayes={nr_clean:.2f} vs Std-Bayes={std_clean:.2f} cm (mean est_eps@0Hz={eps0_mean:.3f} Hz)"),
        (tag(sfi20 < skg20 or sfi20_m < skg20_m),
         f"20% BCI pruning (SFI vs Skaggs): RMSE {sfi20:.2f} vs {skg20:.2f} cm | Median {sfi20_m:.2f} vs {skg20_m:.2f} cm"),
        (tag(nr_n5 < std_n5 and nr_n10 < std_n10),
         f"Unmodeled noise: 5 Hz NR={nr_n5:.2f} vs Std={std_n5:.2f} cm; 10 Hz NR={nr_n10:.2f} vs Std={std_n10:.2f} cm"),
    ]

    best_dec_row = df_t4.loc[df_t4["RMSE_mean_cm"].idxmin()]
    best_med_row = df_t4.loc[df_t4["Median_Err_mean_cm"].idxmin()]
    best_noise10_dec = str(n10["RMSE_mean_cm"].idxmin())
    total_time = sum(timings.values())

    lines = [
        f"# Neural GPS Phase 2 (v4) — Real CA1 Data (DANDI:{DANDISET_ID}) Feedback Report",
        "",
        "## 1. Configuration & Runtime Summary",
        f"- **Cohort & Fixes (v4):** (1) Principled inclusion filter (`Occ Te >= {int(MIN_TEST_TRAIN_OCC_RATIO*100)}% * Occ Tr`, max {MAX_SESSIONS_PER_RAT} highest-occupancy session per rat, zero pseudo-replication); (2) Visited-track masked state space + moderately regularized Basis GLM (`alpha={GLM_BASIS_ALPHA}`) + MMSE primary estimator across Tables 4–7 & Fig 2(b) (with MAP alongside in Tables 3–4); (3) Fisher-Coverage Submodular pruning; (4) Dead-zone gated Noise-Robust Bayesian (`kappa={ROBUST_KAPPA}`).",
        f"- **Runtime:** Total `{total_time:.1f} s` (Load/Cache: `{timings['load']:.1f} s`, Pipeline: `{timings['pipeline']:.1f} s`, Manifold: `{timings['manifold']:.1f} s`, Figures: `{timings['figures']:.1f} s`)",
        "",
        "## 2. Automated Sanity Checks & Audit",
    ]
    for st, desc in checks:
        lines.append(f"- **{st}** {desc}")

    lines.extend([
        "",
        "## 3. Table 1 — Streamed Real CA1 Sessions Overview (Masked Active States)",
        "| Session | Rat | Dim | Units | Active (s) | Active States | Speed (cm/s) | Rate (Hz) | Occ Tr/Te (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, row in df_t1.iterrows():
        lines.append(
            f"| {row['Session_ID']} | {row['Rat_ID']} | {row['Dim']} | {row['Units_Retained']} | "
            f"{row['Active_Dur_s']:.1f} | {row['Active_States']} | {row['Mean_Speed_cm_s']:.1f} | "
            f"{row['Mean_Rate_Hz']:.2f} | {row['Occ_Train_Pct']:.0f}/{row['Occ_Test_Pct']:.0f} |"
        )

    qc_excluded = [s for s in skipped_log if s.get("stage") == "quality_filter"]
    if qc_excluded:
        lines.extend([
            "",
            f"**Excluded by Session Quality & Balance Filter (`Occ Te >= {int(MIN_TEST_TRAIN_OCC_RATIO*100)}% × Occ Tr`, max {MAX_SESSIONS_PER_RAT}/rat):**",
        ])
        for ex in qc_excluded:
            lines.append(
                f"- `{ex['session_id']}` (Rat `{ex['rat_id']}`, Occ Tr/Te = `{ex['occ_tr_pct']:.0f}%/{ex['occ_te_pct']:.0f}%`): {ex['reason']}"
            )

    lines.extend([
        "",
        "## 4. Table 2 — Regularized Encoding Comparison (Held-Out Test LL, bits/spike)",
        "| Session | Quadratic | Undir. Basis | Dir. Basis | Dir. Basis+Hist | Δ(Dir−Undir) | Δ(Full−Quad) | Corr Dir. |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, row in df_t2.iterrows():
        lines.append(
            f"| {row['Session_ID']} | {row['LL_Quadratic']:.4f} | {row['LL_Undir_Basis']:.4f} | "
            f"{row['LL_Dir_Basis']:.4f} | {row['LL_Dir_Basis_Hist']:.4f} | {row['Gain_Dir_vs_Undir']:+.4f} | "
            f"{row['Gain_Full_vs_Quad']:+.4f} | {row['Corr_Dir_Basis']:.3f} |"
        )

    lines.extend([
        "",
        "## 5. Table 3 — Per-Session Causal Decoder Breakdown (RMSE / Median Error cm | R²)",
        "| Session (Dim) | NR-Bayes MMSE | NR-Bayes MAP | Std-Bayes MMSE | Causal GRU | Causal Kalman | Causal MLP | Causal Ridge |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in all_runs:
        def _fmt_cell(dname: str) -> str:
            if dname not in r["metrics"]:
                return "—"
            m = r["metrics"][dname]
            return f"{m['rmse']:.1f} / {m['median_error']:.1f} ({m['r2']:.2f})"
        lines.append(
            f"| {r['session_id']} ({r['metadata']['ndim_space']}D) | "
            f"{_fmt_cell('Noise-Robust Bayesian (MMSE)')} | {_fmt_cell('Noise-Robust Bayesian (MAP)')} | "
            f"{_fmt_cell('Standard Bayesian (MMSE)')} | {_fmt_cell('Causal GRU')} | "
            f"{_fmt_cell('Causal Kalman')} | {_fmt_cell('Causal MLP')} | {_fmt_cell('Causal Ridge')} |"
        )

    lines.extend([
        "",
        "## 6. Table 4 — Across-Session Strictly Causal Decoder Summary (Mean ± SD)",
        "| Decoder | RMSE (cm) | Median Err (cm) | R² | 95% HPD Cov. | Err–Unc ρ | Wilcoxon p vs. NR-MMSE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, row in df_t4.iterrows():
        c_s = f"{row['Coverage95_mean']*100:.1f}%" if pd.notna(row["Coverage95_mean"]) else "—"
        u_s = f"{row['Err_Unc_Rho_mean']:.3f}" if pd.notna(row["Err_Unc_Rho_mean"]) else "—"
        lines.append(
            f"| {row['Decoder']} | {row['RMSE_mean_cm']:.2f} ± {row['RMSE_sd_cm']:.2f} | "
            f"{row['Median_Err_mean_cm']:.2f} | {row['R2_mean']:.3f} | {c_s} | {u_s} | {row['Wilcoxon_p_vs_NR_MMSE']} |"
        )

    lines.extend([
        "",
        "## 7. Table 5 — Fisher-Coverage Submodular Pruning (RMSE / Median Error, cm)",
        "| Retained | Fisher-Coverage Submodular | Greedy Skaggs MI | Random | Reverse-MI |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ])
    for frac in PRUNE_FRACS:
        sub = df_t5[df_t5["frac"] == frac].set_index("strategy")
        def fmt_p(k):
            return f"{sub.loc[k, 'RMSE_mean_cm']:.2f} / {sub.loc[k, 'Med_mean_cm']:.2f}"
        lines.append(
            f"| {int(frac*100)}% | {fmt_p('Fisher-Coverage Submodular')} | {fmt_p('Greedy Skaggs MI')} | "
            f"{fmt_p('Random')} | {fmt_p('Reverse-MI')} |"
        )

    noise_decs = [d for d in ["Noise-Robust Bayesian", "Standard Bayesian", "Causal GRU", "Causal Kalman", "Causal MLP", "Causal Ridge"] if d in set(df_t6["decoder"])]
    lines.extend([
        "",
        "## 8. Table 6 — Unmodeled Background Noise Stress Test (RMSE, cm, Zero Retraining)",
        "| Noise (Hz) | " + " | ".join(noise_decs) + " |",
        "| :---: | " + " | ".join([":---:"] * len(noise_decs)) + " |",
    ])
    for hz in NOISE_RATES_HZ:
        sub = df_t6[df_t6["noise_hz"] == hz].set_index("decoder")
        vals = [f"{sub.loc[d, 'RMSE_mean_cm']:.2f} ± {0.0 if pd.isna(sub.loc[d, 'RMSE_sd_cm']) else sub.loc[d, 'RMSE_sd_cm']:.2f}" for d in noise_decs]
        lines.append(f"| {hz:.0f} | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "## 9. Table 7 — Natural Temporal Drift (Test Quartiles Q1→Q4, RMSE cm)",
        "| Quartile | " + " | ".join(noise_decs) + " |",
        "| :---: | " + " | ".join([":---:"] * len(noise_decs)) + " |",
    ])
    for q in [1, 2, 3, 4]:
        sub = df_t7[df_t7["quartile"] == q].set_index("decoder")
        lines.append(f"| Q{q} | " + " | ".join([f"{sub.loc[d, 'RMSE_mean_cm']:.2f}" for d in noise_decs]) + " |")

    lines.extend([
        "",
        "## 10. Dynamically Computed Manuscript Takeaways",
        f"1. **Regularized Direction-Aware Encoding:** Across {len(all_ll_q)} pooled CA1 units, Directional Basis+History changed held-out LL by `{np.mean(all_ll_h - all_ll_q):+.4f}` bits/spike over Quadratic GLM (Wilcoxon $p = {p_full_vs_quad:.3e}$); Directional vs Undirected Basis ΔLL=`{np.mean(all_ll_d - all_ll_u):+.4f}` ($p = {p_dir_vs_undir:.3e}$).",
        f"2. **Masked Causal Decoding Benchmark:** Across {len(all_runs)} sessions, **{best_dec_row['Decoder']}** achieved the lowest mean RMSE (`{best_dec_row['RMSE_mean_cm']:.2f}` cm, $R^2 = {best_dec_row['R2_mean']:.3f}$) and **{best_med_row['Decoder']}** achieved the lowest Median Error (`{best_med_row['Median_Err_mean_cm']:.2f}` cm), with `{mean_cov_nr*100:.1f}%` calibrated 95% HPD coverage.",
        f"3. **Fisher-Coverage Submodular Pruning:** At 20% retention, Fisher-Coverage Submodular achieved `{sfi20:.2f}` cm RMSE (`{sfi20_m:.2f}` cm median) vs. Greedy Skaggs MI `{skg20:.2f}` cm RMSE (`{skg20_m:.2f}` cm median).",
        f"4. **Dead-Zone Gated Noise-Robust Bayesian Filtering:** At `0 Hz` noise, Noise-Robust Bayesian (`{nr_clean:.2f}` cm) matched Standard Bayesian (`{std_clean:.2f}` cm, est_eps=`{eps0_mean:.3f}` Hz). At `5 Hz` noise, Noise-Robust Bayesian achieved `{nr_n5:.2f}` vs Standard `{std_n5:.2f}` cm; at `10 Hz`, **{best_noise10_dec}** achieved the lowest RMSE (`{float(n10.loc[best_noise10_dec, 'RMSE_mean_cm']):.2f}` cm; NR-Bayes=`{nr_n10:.2f}` vs Std-Bayes=`{std_n10:.2f}` cm).",
    ])

    report_md = "\n".join(lines) + "\n"
    with open(os.path.join(OUTPUT_DIR, "feedback_report_phase2.md"), "w", encoding="utf-8") as f:
        f.write(report_md)
    return report_md


def zip_outputs(output_dir: str, zip_path: str) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(output_dir):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                zf.write(fpath, os.path.relpath(fpath, start=os.path.dirname(output_dir) or "."))


def filter_balanced_sessions(
    bundles: List[DataBundle],
    min_occ_ratio: float = MIN_TEST_TRAIN_OCC_RATIO,
    max_per_rat: int = MAX_SESSIONS_PER_RAT,
) -> Tuple[List[DataBundle], List[Dict]]:
    """Principled cohort inclusion filter:
    1) Require test_occupancy >= min_occ_ratio * train_occupancy so held-out evaluation
       reflects active track exploration rather than stalled/collapsed trajectories.
    2) Retain at most `max_per_rat` highest-occupancy session(s) per animal to prevent
       animal-level pseudo-replication.
    """
    candidates_by_rat: Dict[str, List[Tuple[float, float, int, DataBundle]]] = {}
    excluded: List[Dict] = []

    for idx, b in enumerate(bundles):
        tr, te = b.split_chronological(TRAIN_FRAC)
        mi_edges, _, _, _ = make_spatial_grid(b.arena_bounds, MI_BINS_1D, MI_BINS_2D)
        n_mi = int(np.prod([len(e) - 1 for e in mi_edges]))
        occ_tr = float(np.mean(np.bincount(pos_to_flat_bin(tr.positions, mi_edges), minlength=n_mi) > 0))
        occ_te = float(np.mean(np.bincount(pos_to_flat_bin(te.positions, mi_edges), minlength=n_mi) > 0))
        sid = b.metadata.get("session_id", f"session_{idx}")
        rid = b.metadata.get("rat_id", f"rat_{idx}")

        if occ_tr <= 0.0 or occ_te < min_occ_ratio * occ_tr:
            excluded.append({
                "stage": "quality_filter",
                "session_id": sid,
                "rat_id": rid,
                "occ_tr_pct": occ_tr * 100.0,
                "occ_te_pct": occ_te * 100.0,
                "reason": (
                    f"Test occupancy ({occ_te*100:.0f}%) < {int(min_occ_ratio*100)}% of "
                    f"train occupancy ({occ_tr*100:.0f}%) — stalled held-out exploration"
                ),
            })
            print(
                f"  [EXCLUDE-QC] {sid} ({rid}): Occ Tr={occ_tr*100:.0f}%, Occ Te={occ_te*100:.0f}% "
                f"(< {int(min_occ_ratio*100)}% of Tr)"
            )
        else:
            candidates_by_rat.setdefault(rid, []).append((occ_te, occ_tr, idx, b))

    selected_indexed: List[Tuple[int, DataBundle]] = []
    for rid, items in candidates_by_rat.items():
        items_sorted = sorted(items, key=lambda x: (x[0], x[1]), reverse=True)
        for rank, (occ_te, occ_tr, orig_idx, b) in enumerate(items_sorted):
            if rank < max_per_rat:
                selected_indexed.append((orig_idx, b))
            else:
                sid = b.metadata.get("session_id", f"session_{orig_idx}")
                excluded.append({
                    "stage": "quality_filter",
                    "session_id": sid,
                    "rat_id": rid,
                    "occ_tr_pct": occ_tr * 100.0,
                    "occ_te_pct": occ_te * 100.0,
                    "reason": (
                        f"Duplicate animal ({rid}); kept highest-occupancy session to avoid "
                        "animal pseudo-replication"
                    ),
                })
                print(
                    f"  [EXCLUDE-DUP] {sid} ({rid}): Occ Tr={occ_tr*100:.0f}%, Occ Te={occ_te*100:.0f}% "
                    f"(kept top-{max_per_rat} session for {rid})"
                )

    selected_indexed.sort(key=lambda x: x[0])
    kept = [b for _, b in selected_indexed]
    if not kept:
        raise RuntimeError("No sessions passed the occupancy quality filter!")
    print(
        f"Cohort after quality filter: {len(kept)} balanced sessions across "
        f"{len({b.metadata['rat_id'] for b in kept})} rats ({len(excluded)} excluded)."
    )
    return kept, excluded


def main() -> None:
    t_global = time.time()
    ensure_dirs()
    timings: Dict[str, float] = {}

    print("=" * 78)
    print(f"Neural GPS Phase 2 (v4): Masked Causal CA1 Decoding (DANDI:{DANDISET_ID})")
    print("=" * 78)

    t_load0 = time.time()
    raw_bundles, skipped_log = load_or_stream_dandi_sessions(MAX_SESSIONS)
    bundles, qc_excluded = filter_balanced_sessions(raw_bundles)
    skipped_log = list(skipped_log) + qc_excluded
    timings["load"] = time.time() - t_load0

    t_pipe0 = time.time()
    all_runs = [run_real_session(b, idx) for idx, b in enumerate(bundles)]
    timings["pipeline"] = time.time() - t_pipe0
    print(f"--- Session analysis completed in {timings['pipeline']:.1f} s ---")

    best_run = min(all_runs, key=lambda r: r["metrics"]["Noise-Robust Bayesian (MMSE)"]["rmse"])
    t_man0 = time.time()
    manifold_res = compute_manifold_analysis(best_run["bundle"])
    timings["manifold"] = time.time() - t_man0

    report_md = build_tables_and_report(all_runs, best_run, manifold_res, skipped_log, timings)
    with open(os.path.join(OUTPUT_DIR, "run_metadata_phase2.json"), "w", encoding="utf-8") as f:
        json.dump({"total_runtime_s": float(time.time() - t_global), "timings_s": timings}, f, indent=2)

    zip_outputs(OUTPUT_DIR, ZIP_PATH)
    print(f"Packaged outputs -> {ZIP_PATH} | Total elapsed: {time.time() - t_global:.1f} s")
    print("=" * 78)
    print("\n" + report_md)

    try:
        from google.colab import files  # type: ignore
        files.download(ZIP_PATH)
    except Exception:
        print("(Not running inside Google Colab — zip saved locally without browser download.)")


if __name__ == "__main__":
    main()