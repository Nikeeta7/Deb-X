# Phase5_hybrid.py
"""
Phase 5 HYBRID: EKF/UKF + LSTM Residual Forecasting
- Inputs: fragment_altitude_time_real.npy
- Outputs:
    - phase5_summary.csv
    - phase5_fragment_errors.csv
    - phase5_hybrid_examples/*.png
    - protected_risks.csv
"""

import os, math, random
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

# -------------------------
# TensorFlow & SHAP
# -------------------------
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Input
from tensorflow.keras.callbacks import EarlyStopping
import shap

# -------------------------
# DebX filters
# -------------------------
from Phase5_filters import get_filter, hybrid_correct, check_protected_orbit

# -------------------------
# Config
# -------------------------
SEED = 0
np.random.seed(SEED); random.seed(SEED); tf.random.set_seed(SEED)

ALT_NPY = "fragment_altitude_time_real.npy"
OUT_SUMMARY = "phase5_summary.csv"
OUT_FRAG_ERRORS = "phase5_fragment_errors.csv"
EXAMPLES_DIR = "phase5_hybrid_examples"
PROTECTED_FILE = "protected_risks.csv"

WINDOW_LEN = 24  # hours input
BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
TRAIN_SPLIT = 0.8
N_FRAG_SUBSET = 200
DOWNSAMPLE_FACTOR = 60
HORIZON = 24  # multi-step forecast in hours

os.makedirs(EXAMPLES_DIR, exist_ok=True)

# -------------------------
# Load data
# -------------------------
alts_all = np.load(ALT_NPY)
if DOWNSAMPLE_FACTOR > 1:
    alts_all = alts_all[:, ::DOWNSAMPLE_FACTOR]
N_use = min(N_FRAG_SUBSET, alts_all.shape[0])
alts = alts_all[:N_use]
N_fragments, T = alts.shape

# Normalize
frag_means = alts.mean(axis=1, keepdims=True)
frag_stds  = alts.std(axis=1, keepdims=True) + 1e-9
alts_norm  = (alts - frag_means) / frag_stds

t_train = int(T * TRAIN_SPLIT)

# -------------------------
# Sliding windows
# -------------------------
def build_windows(series_norm, window_len, horizon=1):
    X, y = [], []
    for i in range(window_len, len(series_norm)-horizon+1):
        X.append(series_norm[i-window_len:i])
        y.append(series_norm[i:i+horizon])
    return np.array(X), np.array(y)

X_train_list, y_train_list = [], []
X_test_list, y_test_list = [], []

for i in range(N_use):
    X, y = build_windows(alts_norm[i], WINDOW_LEN, horizon=HORIZON)
    times = np.arange(WINDOW_LEN, T-HORIZON+1)
    train_mask = times < t_train
    test_mask  = times >= t_train
    X_train_list.append(X[train_mask])
    y_train_list.append(y[train_mask])
    X_test_list.append(X[test_mask])
    y_test_list.append(y[test_mask])

# Flatten for LSTM (shape: [samples, timesteps, features])
if any(a.size == 0 for a in X_train_list):
    # safe stack ignoring empty arrays
    X_train_rnn = np.vstack([a for a in X_train_list if a.size > 0])[..., None] if any(a.size>0 for a in X_train_list) else np.zeros((0,WINDOW_LEN,1))
    y_train_rnn = np.vstack([a for a in y_train_list if a.size > 0]) if any(a.size>0 for a in y_train_list) else np.zeros((0,HORIZON))
else:
    X_train_rnn = np.vstack(X_train_list)[..., None]
    y_train_rnn = np.vstack(y_train_list)

X_test_rnn  = np.vstack([a for a in X_test_list if a.size > 0])[..., None] if any(a.size>0 for a in X_test_list) else np.zeros((0,WINDOW_LEN,1))
y_test_rnn  = np.vstack([a for a in y_test_list if a.size > 0]) if any(a.size>0 for a in y_test_list) else np.zeros((0,HORIZON))

# -------------------------
# Build LSTM model
# -------------------------
def build_lstm(window_len, hidden=64, horizon=1):
    model = Sequential()
    model.add(Input(shape=(window_len,1)))
    model.add(LSTM(hidden, activation='tanh'))
    model.add(Dense(hidden, activation='relu'))
    model.add(Dense(horizon, activation='linear'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR), loss='mse', metrics=['mae'])
    return model

# Train LSTM on residuals placeholder (will fill residuals later)
model_lstm = build_lstm(WINDOW_LEN, hidden=64, horizon=HORIZON)
es = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1)

# -------------------------
# Safe Filter Init
# -------------------------
def init_filter_auto(s_norm):
    """
    Automatically generate initial 6D state vector for EKF/UKF
    Ensures positive-definite covariance for sigma points
    """
    x0 = np.zeros(6)  # [x, y, z, vx, vy, vz]
    x0[2] = s_norm[0]  # initial altitude
    filt = get_filter(x0)

    # Force P to be positive definite
    epsilon = 1e-6
    max_iter = 12
    for _ in range(max_iter):
        try:
            np.linalg.cholesky((filt.P + filt.P.T)/2.0)  # symmetrize P
            break
        except np.linalg.LinAlgError:
            filt.P += np.eye(filt.P.shape[0]) * epsilon
            epsilon *= 10
    return filt

# -------------------------
# Hybrid EKF/UKF + LSTM
# -------------------------
frag_metrics = []
protected_records = []

for i in range(N_use):
    s_norm = alts_norm[i]
    mean, std = frag_means[i,0], frag_stds[i,0]

    # Initialize EKF/UKF with automatic 6D state
    filt = init_filter_auto(s_norm)

    # Predict EKF/UKF
    ekf_preds = []
    for t in range(T):
        x_pred = filt.predict(1.0)
        ekf_preds.append(x_pred[2])  # normalized altitude
        # protected orbit check: store if relevant
        alt_km = x_pred[2]*std + mean
        if check_protected_orbit(np.array([0,0,alt_km+6378.137])):
            protected_records.append({"frag_id": i, "t": t, "alt_km": float(alt_km)})

    ekf_preds = np.array(ekf_preds)
    truths_norm = s_norm

    # Compute residuals for LSTM
    residuals = truths_norm - ekf_preds
    X_res, y_res = build_windows(residuals, WINDOW_LEN, horizon=HORIZON)

    # Train LSTM on residuals
    if X_res.shape[0] > 0:
        model_lstm.fit(X_res[..., None], y_res, validation_split=0.1,
                       epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[es], verbose=0)

    # -------------------------
    # Predict residuals and align for multi-step horizon
    # -------------------------
    res_pred = model_lstm.predict(X_res[..., None], batch_size=128, verbose=0) if X_res.shape[0] > 0 else np.zeros((0,HORIZON))

    if res_pred.shape[0] > 0:
        # EKF slice to match residual windows (one value per window start)
        ekf_slice = ekf_preds[WINDOW_LEN : WINDOW_LEN + res_pred.shape[0]]  # shape (n_windows,)

        # Repeat EKF along horizon to match flattened residuals
        ekf_slice_phys = np.repeat(ekf_slice*std + mean, HORIZON)                  # shape (n_windows * HORIZON,)

        # Hybrid predictions: add residual predictions to EKF base, flatten
        hybrid_phys = (ekf_slice[:, None] + res_pred).ravel()*std + mean          # same shape as ekf_slice_phys

        # True values flattened across horizon
        truth_phys = y_res.ravel()*std + mean                                     # same shape as ekf_slice_phys
    else:
        # Fallback: compute straightforward slice (no residual windows available)
        ekf_slice_phys = ekf_preds[WINDOW_LEN:T-HORIZON+1]*std + mean
        hybrid_phys = ekf_slice_phys  # fallback: no LSTM correction available
        truth_phys = truths_norm[WINDOW_LEN:T-HORIZON+1]*std + mean

    # -------------------------
    # Remove NaNs before metrics
    # -------------------------
    # ensure arrays are numpy 1D
    ekf_slice_phys = np.asarray(ekf_slice_phys).ravel()
    hybrid_phys = np.asarray(hybrid_phys).ravel()
    truth_phys = np.asarray(truth_phys).ravel()

    # mask where all three are finite
    mask = np.isfinite(truth_phys) & np.isfinite(ekf_slice_phys) & np.isfinite(hybrid_phys)
    truth_clean = truth_phys[mask]
    ekf_clean   = ekf_slice_phys[mask]
    hybrid_clean= hybrid_phys[mask]

    # -------------------------
    # Compute metrics
    # -------------------------
    if len(truth_clean) > 0:
        frag_metrics.append({
            "frag_id": int(i),
            "n_test": int(len(truth_clean)),
            "ekf_rmse_km": float(math.sqrt(mean_squared_error(truth_clean, ekf_clean))),
            "hybrid_rmse_km": float(math.sqrt(mean_squared_error(truth_clean, hybrid_clean))),
            "ekf_mae_km": float(mean_absolute_error(truth_clean, ekf_clean)),
            "hybrid_mae_km": float(mean_absolute_error(truth_clean, hybrid_clean))
        })
    else:
        # Fallback if all NaNs or empty
        frag_metrics.append({
            "frag_id": int(i),
            "n_test": 0,
            "ekf_rmse_km": np.nan,
            "hybrid_rmse_km": np.nan,
            "ekf_mae_km": np.nan,
            "hybrid_mae_km": np.nan
        })

# -------------------------
# Save results
# -------------------------
df_frag = pd.DataFrame(frag_metrics)
df_frag.to_csv(OUT_FRAG_ERRORS, index=False)
print("Saved per-fragment errors:", OUT_FRAG_ERRORS)

df_sum = pd.DataFrame([{
    "method": "EKF/UKF",
    "rmse_km": float(df_frag["ekf_rmse_km"].mean()),
    "mae_km": float(df_frag["ekf_mae_km"].mean())
},{
    "method": "Hybrid EKF+LSTM",
    "rmse_km": float(df_frag["hybrid_rmse_km"].mean()),
    "mae_km": float(df_frag["hybrid_mae_km"].mean())
}])
df_sum.to_csv(OUT_SUMMARY, index=False)
print("Saved aggregate summary:", OUT_SUMMARY)

# Protected orbit: Save only if found
if len(protected_records) > 0:
    pd.DataFrame(protected_records).to_csv(PROTECTED_FILE, index=False)
    print(f"Saved {len(protected_records)} protected risks to {PROTECTED_FILE}")
else:
    print("No protected risks detected, CSV not created.")

# -------------------------
# SHAP Explainability (robust)
# -------------------------
if X_test_rnn.shape[0] > 0 and X_train_rnn.shape[0] > 0:
    try:
        n_bg = min(100, X_train_rnn.shape[0])
        n_test = min(20, X_test_rnn.shape[0])

        background_3d = X_train_rnn[:n_bg]
        test_3d = X_test_rnn[:n_test]

        background = background_3d.reshape((background_3d.shape[0], background_3d.shape[1]))
        test_samples = test_3d.reshape((test_3d.shape[0], test_3d.shape[1]))

        # Clean NaNs
        background = np.nan_to_num(background)
        test_samples = np.nan_to_num(test_samples)

        if test_samples.shape[0] == 0 or np.allclose(test_samples, 0):
            print("Skipping SHAP: no valid test samples")
        else:
            def model_predict(X_flat):
                X_flat = np.asarray(X_flat)
                X_in = X_flat.reshape((X_flat.shape[0], X_flat.shape[1], 1))
                preds = model_lstm.predict(X_in, verbose=0)
                return np.nan_to_num(preds)

            explainer = shap.KernelExplainer(model_predict, background, link="identity")
            shap_values = explainer.shap_values(test_samples, nsamples=50)

            if isinstance(shap_values, list):
                shap_arrs = [np.nan_to_num(arr) for arr in shap_values]
                shap_sum = np.sum(np.abs(np.stack(shap_arrs, axis=-1)), axis=-1)
                combined_shap = shap_arrs[0] if len(shap_arrs) > 0 else shap_sum
                shap_data = np.nan_to_num(test_samples)
                shap.summary_plot(combined_shap, shap_data, show=False)
                plt.savefig(os.path.join(EXAMPLES_DIR, "shap_summary.png"))
                plt.close()
            else:
                shap_data = np.nan_to_num(test_samples)
                shap_vals = np.nan_to_num(shap_values)
                shap.summary_plot(shap_vals, shap_data, show=False)
                plt.savefig(os.path.join(EXAMPLES_DIR, "shap_summary.png"))
                plt.close()

            print("SHAP summary plot saved ✅")
    except Exception as e:
        print("SHAP explainability failed safely:", str(e))


print("Phase 5 HYBRID complete ✅")
