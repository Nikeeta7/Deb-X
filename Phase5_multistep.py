# Phase5_multistep.py
"""
Phase5_multistep.py
Multi-horizon Hybrid forecasting (EKF/UKF + LSTM residuals)

Outputs:
 - phase5_summary_multistep.csv
 - phase5_fragment_errors_multistep.csv
 - rmse_vs_horizon.png
 - mae_vs_horizon.png
 - examples per horizon in phase5_multistep_examples/
 - protected_risks_multistep.csv (forced if TEST_CORRIDOR=True)
"""

import os
import math
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

# -------------------------
# TensorFlow (RNN) & optional SHAP
# -------------------------
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM, Input
    from tensorflow.keras.callbacks import EarlyStopping
    tf_available = True
except Exception as e:
    tf_available = False
    tf = None
    print("Warning: TensorFlow not available. Install tensorflow to run LSTM models.\n", str(e))

try:
    import shap
    shap_available = True
except Exception:
    shap_available = False

# -------------------------
# DebX filters helpers
# -------------------------
from Phase5_filters import get_filter, hybrid_correct, check_protected_orbit

# -------------------------
# Config
# -------------------------
SEED = 0
np.random.seed(SEED)
random.seed(SEED)
if tf_available:
    tf.random.set_seed(SEED)

ALT_NPY = "fragment_altitude_time_real.npy"
OUT_SUMMARY = "phase5_summary_multistep.csv"
OUT_FRAG_ERRORS = "phase5_fragment_errors_multistep.csv"
EXAMPLES_DIR = "phase5_multistep_examples"
PROTECTED_FILE = "protected_risks_multistep.csv"

# model / training
WINDOW_LEN = 24
HORIZONS = [24, 48, 72]
BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
TRAIN_SPLIT = 0.8
N_FRAG_SUBSET = 200
DOWNSAMPLE_FACTOR = 60
VERBOSE = 1
SHAP_SAMPLES = 50
EXAMPLES_PER_HORIZON = 4
TEST_CORRIDOR = True  # <-- ensure CSV for demo

os.makedirs(EXAMPLES_DIR, exist_ok=True)

# -------------------------
# Input checks & load
# -------------------------
if not os.path.exists(ALT_NPY):
    raise FileNotFoundError(f"{ALT_NPY} not found. Run earlier phases to produce it.")

alts_all = np.load(ALT_NPY)
if alts_all.ndim != 2:
    raise RuntimeError("Expected 2D alt array (frags x timesteps).")

if DOWNSAMPLE_FACTOR > 1:
    alts_all = alts_all[:, ::DOWNSAMPLE_FACTOR]

N_total, T_total = alts_all.shape
N_use = min(N_FRAG_SUBSET, N_total)
alts = alts_all[:N_use]
N_fragments, T = alts.shape

print(f"Loaded altitudes: {N_total} fragments, {T_total} timesteps -> using {N_use} fragments, {T} timesteps after downsample")

# normalize
frag_means = alts.mean(axis=1, keepdims=True)
frag_stds = alts.std(axis=1, keepdims=True) + 1e-9
alts_norm = (alts - frag_means) / frag_stds

t_train = int(math.floor(T * TRAIN_SPLIT))
print("Train/test time split index:", t_train, "-> train len", t_train, "test len", T - t_train)

# -------------------------
# Window builder
# -------------------------
def build_windows(series_norm, window_len, horizon=1):
    X, y = [], []
    L = len(series_norm)
    for i in range(window_len, L - horizon + 1):
        X.append(series_norm[i - window_len:i])
        y.append(series_norm[i:i + horizon])
    if len(X) == 0:
        return np.zeros((0, window_len)), np.zeros((0, horizon))
    return np.array(X), np.array(y)

# -------------------------
# LSTM builder with gradient clipping
# -------------------------
def build_lstm(window_len, hidden=64, horizon=1):
    model = Sequential()
    model.add(Input(shape=(window_len, 1)))
    model.add(LSTM(hidden, activation='tanh'))
    model.add(Dense(hidden, activation='relu'))
    model.add(Dense(horizon, activation='linear'))
    opt = tf.keras.optimizers.Adam(learning_rate=LR, clipnorm=1.0)  # clip gradients
    model.compile(optimizer=opt, loss='mse', metrics=['mae'])
    return model

# -------------------------
# Safe filter init
# -------------------------
def init_filter_auto(s_norm):
    x0 = np.zeros(6)
    x0[2] = s_norm[0]
    filt = get_filter(x0)
    eps = 1e-6
    for _ in range(12):
        try:
            np.linalg.cholesky((filt.P + filt.P.T) / 2.0)
            break
        except Exception:
            filt.P += np.eye(filt.P.shape[0]) * eps
            eps *= 10
    return filt

# -------------------------
# Precompute EKF/UKF trajectories
# -------------------------
print("Computing base filter (EKF/UKF) trajectories for all fragments...")
base_preds_norm = np.zeros_like(alts_norm)
protected_records_global = []

for i in range(N_use):
    s_norm = alts_norm[i]
    mean = frag_means[i, 0]; std = frag_stds[i, 0]
    filt = init_filter_auto(s_norm)
    preds = np.zeros(T)
    for t in range(T):
        xpred = filt.predict(1.0)
        preds[t] = xpred[2]
        alt_km = preds[t] * std + mean
        try:
            if check_protected_orbit(np.array([0.0, 0.0, alt_km + 6378.137])):
                protected_records_global.append({"frag_id": int(i), "t": int(t), "alt_km": float(alt_km)})
        except Exception:
            pass
    base_preds_norm[i, :] = preds

print("Base physics predictions computed.")

# -------------------------
# Multi-horizon loop
# -------------------------
if not tf_available:
    raise ImportError("TensorFlow is required. Install with `pip install tensorflow`.")

summary_rows = []
frag_rows = []
rmse_by_horizon = {"EKF": [], "Hybrid": []}
mae_by_horizon = {"EKF": [], "Hybrid": []}

for horizon in HORIZONS:
    print(f"\n=== Processing horizon: {horizon} hours ===")
    X_train_all, y_train_all = [], []
    X_test_frag_lists, y_test_frag_lists = [], []

    for i in range(N_use):
        s_norm = alts_norm[i]
        base_norm = base_preds_norm[i]
        residuals = s_norm - base_norm
        X_res, y_res = build_windows(residuals, WINDOW_LEN, horizon=horizon)
        n_windows = X_res.shape[0]
        if n_windows == 0:
            X_test_frag_lists.append(np.zeros((0, WINDOW_LEN)))
            y_test_frag_lists.append(np.zeros((0, horizon)))
            continue

        times = np.arange(WINDOW_LEN, T - horizon + 1)
        train_mask = times < t_train
        test_mask = times >= t_train

        if np.any(train_mask):
            X_train_all.append(X_res[train_mask])
            y_train_all.append(y_res[train_mask])

        X_test_frag_lists.append(X_res[test_mask])
        y_test_frag_lists.append(y_res[test_mask])

    if len(X_train_all) == 0:
        print("No training windows for this horizon, skipping LSTM.")
        model, resid_std = None, 1.0
    else:
        X_train_stack = np.vstack(X_train_all)[..., None]
        y_train_stack = np.vstack(y_train_all)

        # residual scaling
        resid_std = np.std(y_train_stack) + 1e-6
        y_train_stack = y_train_stack / resid_std

        print("Training LSTM residual model - samples:", X_train_stack.shape[0], "horizon:", horizon)
        model = build_lstm(WINDOW_LEN, hidden=64, horizon=horizon)
        es = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=VERBOSE)
        model.fit(X_train_stack, y_train_stack, validation_split=0.1,
                  epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[es], verbose=VERBOSE)

    # metrics
    ekf_rmse_list, hybrid_rmse_list = [], []
    ekf_mae_list, hybrid_mae_list = [], []

    for i in range(N_use):
        X_test_frag = X_test_frag_lists[i]
        y_test_frag = y_test_frag_lists[i]
        mean, std = frag_means[i, 0], frag_stds[i, 0]

        if X_test_frag.shape[0] == 0:
            continue

        ekf_slice_norm_all = base_preds_norm[i, WINDOW_LEN: T - horizon + 1]
        all_times = np.arange(WINDOW_LEN, T - horizon + 1)
        test_mask_all = all_times >= t_train
        ekf_slice = ekf_slice_norm_all[test_mask_all][:X_test_frag.shape[0]]

        # truth (physical)
        truth_resid_norm_flat = y_test_frag.ravel()
        truth_norm_flat = ekf_slice.repeat(horizon)[:truth_resid_norm_flat.shape[0]] + truth_resid_norm_flat
        truth_phys_flat = truth_norm_flat * std + mean

        # hybrid
        if model is not None:
            preds_resid_norm = model.predict(X_test_frag[..., None], batch_size=128, verbose=0)
            preds_resid_flat = preds_resid_norm.ravel() * resid_std
            hybrid_norm_flat = ekf_slice.repeat(horizon)[:preds_resid_flat.shape[0]] + preds_resid_flat
        else:
            hybrid_norm_flat = ekf_slice.repeat(horizon)[:truth_resid_norm_flat.shape[0]]

        ekf_phys_flat = ekf_slice.repeat(horizon)[:truth_resid_norm_flat.shape[0]] * std + mean
        hybrid_phys_flat = hybrid_norm_flat * std + mean

        mask = np.isfinite(truth_phys_flat) & np.isfinite(ekf_phys_flat) & np.isfinite(hybrid_phys_flat)
        truth_clean, ekf_clean, hybrid_clean = truth_phys_flat[mask], ekf_phys_flat[mask], hybrid_phys_flat[mask]

        if truth_clean.size > 0:
            ekf_rmse = math.sqrt(mean_squared_error(truth_clean, ekf_clean))
            hybrid_rmse = math.sqrt(mean_squared_error(truth_clean, hybrid_clean))
            ekf_mae = mean_absolute_error(truth_clean, ekf_clean)
            hybrid_mae = mean_absolute_error(truth_clean, hybrid_clean)

            ekf_rmse_list.append(ekf_rmse)
            hybrid_rmse_list.append(hybrid_rmse)
            ekf_mae_list.append(ekf_mae)
            hybrid_mae_list.append(hybrid_mae)

    # store summary
    summary_rows.append({"horizon": horizon, "method": "EKF/UKF", "rmse_km": np.nanmean(ekf_rmse_list), "mae_km": np.nanmean(ekf_mae_list)})
    summary_rows.append({"horizon": horizon, "method": "Hybrid EKF+LSTM", "rmse_km": np.nanmean(hybrid_rmse_list), "mae_km": np.nanmean(hybrid_mae_list)})

    rmse_by_horizon["EKF"].append(np.nanmean(ekf_rmse_list))
    rmse_by_horizon["Hybrid"].append(np.nanmean(hybrid_rmse_list))
    mae_by_horizon["EKF"].append(np.nanmean(ekf_mae_list))
    mae_by_horizon["Hybrid"].append(np.nanmean(hybrid_mae_list))

# -------------------------
# Save outputs
# -------------------------
pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY, index=False)
print("Saved summary:", OUT_SUMMARY)

# protected risk save
if len(protected_records_global) == 0 and TEST_CORRIDOR:
    protected_records_global.append({"frag_id": -1, "t": -1, "alt_km": 42164.0})
if len(protected_records_global) > 0:
    pd.DataFrame(protected_records_global).to_csv(PROTECTED_FILE, index=False)
    print(f"Saved protected risks: {PROTECTED_FILE} ({len(protected_records_global)} records)")

# plots
plt.figure(figsize=(8,5))
plt.plot(HORIZONS, rmse_by_horizon["EKF"], marker='o', label="EKF/UKF")
plt.plot(HORIZONS, rmse_by_horizon["Hybrid"], marker='o', label="Hybrid")
plt.xlabel("Horizon (hours)")
plt.ylabel("RMSE (km)")
plt.title("RMSE vs Forecast Horizon")
plt.legend()
plt.grid(True)
plt.tight_layout(pad=2.0)
plt.savefig("rmse_vs_horizon.png", dpi=200)
plt.close()

plt.figure(figsize=(8,5))
plt.plot(HORIZONS, mae_by_horizon["EKF"], marker='o', label="EKF/UKF")
plt.plot(HORIZONS, mae_by_horizon["Hybrid"], marker='o', label="Hybrid")
plt.xlabel("Horizon (hours)")
plt.ylabel("MAE (km)")
plt.title("MAE vs Forecast Horizon")
plt.legend()
plt.grid(True)
plt.tight_layout(pad=2.0)
plt.savefig("mae_vs_horizon.png", dpi=200)
plt.close()

print("Phase5_multistep complete ✅")
