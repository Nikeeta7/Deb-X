# Phase5.py
"""
Phase 5 (FINAL): AI Forecasting module for DebX (accurate per-fragment metrics)

- Inputs:
    fragment_altitude_time_real.npy  (N_fragments x N_timesteps)
    (produced by Phase4_real integrated run)
- Outputs:
    phase5_summary.csv                (aggregate RMSE/MAE)
    phase5_fragment_errors.csv        (per-fragment RMSE/MAE in km)
    phase5_error_hist_norm.png
    phase5_examples/*.png
- Methods:
    - Kalman (simple altitude+rate 2-state)
    - Vanilla RNN (SimpleRNN)
    - LSTM
"""
import os, math, time, random
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 0
np.random.seed(SEED)
random.seed(SEED)

# -------------------------
# Config
# -------------------------
ALT_NPY = "fragment_altitude_time_real.npy"
OUT_SUMMARY = "phase5_summary.csv"
OUT_FRAG_ERRORS = "phase5_fragment_errors.csv"
EXAMPLES_DIR = "phase5_examples"
N_FRAG_SUBSET = 200        # use this many fragments (increase if you want)
DOWNSAMPLE_FACTOR = 60     # set to 1 for no downsample (watch runtime)
TRAIN_SPLIT = 0.8
WINDOW_LEN = 24            # hours input window
BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
VERBOSE = 1

# -------------------------
# Checks
# -------------------------
if not os.path.exists(ALT_NPY):
    raise FileNotFoundError(f"{ALT_NPY} not found. Run Phase4_real first.")

# Load
alts_all = np.load(ALT_NPY)   # (N_fragments, N_steps)
if alts_all.ndim != 2:
    raise RuntimeError("Expected 2D alt array (frags x timesteps).")

N_frag_total, N_steps = alts_all.shape
print(f"Loaded altitudes: {N_frag_total} fragments, {N_steps} timesteps")

# Downsample
if DOWNSAMPLE_FACTOR > 1:
    alts = alts_all[:, ::DOWNSAMPLE_FACTOR]
else:
    alts = alts_all.copy()
print("After downsample, timesteps =", alts.shape[1])

# Subset fragments (deterministic first N)
N_use = min(N_FRAG_SUBSET, alts.shape[0])
alts = alts[:N_use]
print("Using", N_use, "fragments for Phase5 (configurable)")

T = alts.shape[1]

# Normalize per-fragment
frag_means = alts.mean(axis=1, keepdims=True)  # (N,1)
frag_stds = alts.std(axis=1, keepdims=True) + 1e-9
alts_norm = (alts - frag_means) / frag_stds

# Train/test split in time
t_train = int(math.floor(T * TRAIN_SPLIT))
t_test = T - t_train
if t_test <= WINDOW_LEN:
    raise RuntimeError("Not enough test samples after split/windowing: reduce WINDOW_LEN or change TRAIN_SPLIT")

print(f"Train/test times: {t_train}/{t_test} (window {WINDOW_LEN})")

# Build sliding windows helper
def build_windows(series_norm, window_len):
    X, y = [], []
    for i in range(window_len, len(series_norm)):
        X.append(series_norm[i-window_len:i])
        y.append(series_norm[i])
    return np.array(X), np.array(y)

# Create per-fragment X_train/X_test lists and also build flattened training arrays
X_train_list, y_train_list = [], []
X_test_list, y_test_list = [], []
frag_test_counts = []

for i in range(N_use):
    s = alts_norm[i]
    X, y = build_windows(s, WINDOW_LEN)
    times = np.arange(WINDOW_LEN, T)
    train_mask = times < t_train
    test_mask  = times >= t_train
    if train_mask.sum() > 0:
        X_train_list.append(X[train_mask])
        y_train_list.append(y[train_mask])
    else:
        X_train_list.append(np.empty((0, WINDOW_LEN)))
        y_train_list.append(np.empty((0,)))
    if test_mask.sum() > 0:
        X_test_list.append(X[test_mask])
        y_test_list.append(y[test_mask])
        frag_test_counts.append(test_mask.sum())
    else:
        X_test_list.append(np.empty((0, WINDOW_LEN)))
        y_test_list.append(np.empty((0,)))
        frag_test_counts.append(0)

# Flatten training/test arrays (for ML)
X_train = np.vstack([a for a in X_train_list if a.size>0]) if any(a.size>0 for a in X_train_list) else np.empty((0,WINDOW_LEN))
y_train = np.hstack([a for a in y_train_list if a.size>0]) if any(a.size>0 for a in y_train_list) else np.empty((0,))
X_test  = np.vstack([a for a in X_test_list if a.size>0])
y_test  = np.hstack([a for a in y_test_list if a.size>0])

print("Built datasets:", X_train.shape, y_train.shape, X_test.shape, y_test.shape)

# Reshape RNN inputs
X_train_rnn = X_train[..., None]
X_test_rnn  = X_test[..., None]

# -------------------------
# Kalman: per-fragment 2-state altitude+rate filter (returns per-frag normalized preds for test)
# -------------------------
def kalman_fragment_preds(s_norm, window_len, t_train):
    # returns preds_norm (for test times)
    Tloc = len(s_norm)
    times = np.arange(window_len, Tloc)
    # initialize
    dt = 1.0
    x = np.array([s_norm[window_len-1], s_norm[window_len-1] - s_norm[window_len-2]])
    F = np.array([[1., dt],[0.,1.]])
    H = np.array([[1.,0.]])
    Q = np.diag([1e-5, 1e-6])
    R = 1e-2
    P = np.eye(2)*0.01
    preds = np.zeros(len(times))
    for k, tidx in enumerate(times):
        # predict
        x_prior = F.dot(x)
        P = F.dot(P).dot(F.T) + Q
        # measurement
        z = s_norm[tidx]
        # update
        y = z - H.dot(x_prior)
        S = H.dot(P).dot(H.T) + R
        K = P.dot(H.T) / (S + 1e-12)
        x = x_prior + (K.flatten() * y)
        P = (np.eye(2) - K.dot(H)).dot(P)
        # use updated state as estimate for that time-sample
        preds[k] = x[0]
    # select test part
    return preds[times >= t_train]

# Compute per-frag Kalman preds and truths & physical conversions
kalman_preds_all = []
kalman_truths_all = []
for i in range(N_use):
    s_norm = alts_norm[i]
    preds_norm = kalman_fragment_preds(s_norm, WINDOW_LEN, t_train)
    # truths normalized
    Xfull, yfull = build_windows(s_norm, WINDOW_LEN)
    times = np.arange(WINDOW_LEN, T)
    truths_norm = yfull[times >= t_train]
    if truths_norm.size == 0:
        continue
    kalman_preds_all.append(preds_norm)
    kalman_truths_all.append(truths_norm)

# Flatten for global norm metrics
kalman_preds_flat = np.hstack(kalman_preds_all)
kalman_truths_flat = np.hstack(kalman_truths_all)
kalman_rmse_norm = math.sqrt(mean_squared_error(kalman_truths_flat, kalman_preds_flat))
kalman_mae_norm  = mean_absolute_error(kalman_truths_flat, kalman_preds_flat)
print("Kalman normalized RMSE/MAE:", kalman_rmse_norm, kalman_mae_norm)

# -------------------------
# Neural models - require tensorflow
# -------------------------
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, SimpleRNN, LSTM, Input
    from tensorflow.keras.callbacks import EarlyStopping
except Exception as e:
    raise ImportError("TensorFlow required for RNN/LSTM. Install with `pip install tensorflow`.\n" + str(e))
tf.random.set_seed(SEED)

def build_rnn(window_len, rnn_type="RNN", hidden=64):
    model = Sequential()
    model.add(Input(shape=(window_len,1)))
    if rnn_type == "RNN":
        model.add(SimpleRNN(hidden, activation='tanh'))
    else:
        model.add(LSTM(hidden, activation='tanh'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='linear'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR), loss='mse', metrics=['mae'])
    return model

# Train RNN
print("Training SimpleRNN...")
model_rnn = build_rnn(WINDOW_LEN, "RNN", hidden=64)
es = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=VERBOSE)
t0 = time.time()
model_rnn.fit(X_train_rnn, y_train, validation_split=0.1, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[es], verbose=VERBOSE)
print("RNN trained in {:.1f}s".format(time.time()-t0))

# Train LSTM
print("Training LSTM...")
model_lstm = build_rnn(WINDOW_LEN, "LSTM", hidden=64)
es2 = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=VERBOSE)
t0 = time.time()
model_lstm.fit(X_train_rnn, y_train, validation_split=0.1, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[es2], verbose=VERBOSE)
print("LSTM trained in {:.1f}s".format(time.time()-t0))

# Predict flattened
preds_rnn_flat = model_rnn.predict(X_test_rnn, batch_size=256, verbose=0).ravel()
preds_lstm_flat = model_lstm.predict(X_test_rnn, batch_size=256, verbose=0).ravel()

# Compute normalized RMSE/MAE (global)
rnn_rmse_norm = math.sqrt(mean_squared_error(y_test, preds_rnn_flat))
rnn_mae_norm  = mean_absolute_error(y_test, preds_rnn_flat)
lstm_rmse_norm = math.sqrt(mean_squared_error(y_test, preds_lstm_flat))
lstm_mae_norm  = mean_absolute_error(y_test, preds_lstm_flat)

print("RNN norm RMSE/MAE:", rnn_rmse_norm, rnn_mae_norm)
print("LSTM norm RMSE/MAE:", lstm_rmse_norm, lstm_mae_norm)

# -------------------------
# Reconstruct per-fragment predictions in physical units and compute per-frag RMSE/MAE (km)
# We'll iterate fragments again, use model.predict on each fragment's test windows to avoid fragile slicing.
# -------------------------
frag_metrics = []
ptr_flat = 0
for i in range(N_use):
    X_test_frag = X_test_list[i]  # shape (m_i, WINDOW_LEN) normalized
    y_test_frag = y_test_list[i]  # normalized truths
    m = y_test_frag.shape[0]
    if m == 0:
        frag_metrics.append({"frag_id": i, "n_test":0, "kalman_rmse_km":np.nan, "rnn_rmse_km":np.nan, "lstm_rmse_km":np.nan,
                             "kalman_mae_km":np.nan, "rnn_mae_km":np.nan, "lstm_mae_km":np.nan})
        continue
    # Kalman preds: we already have per-frag predictions in kalman_preds_all in same order as fragments with test samples.
    # But to ensure mapping, recompute kalman for this frag
    kal_preds_norm_frag = kalman_fragment_preds(alts_norm[i], WINDOW_LEN, t_train)
    # limit to m samples (some fragments might have identical counts)
    kal_preds_norm_frag = kal_preds_norm_frag[:m]
    # RNN/LSTM preds
    Xfrag_rnn = X_test_frag[..., None]
    preds_rnn_frag = model_rnn.predict(Xfrag_rnn, batch_size=128, verbose=0).ravel()
    preds_lstm_frag = model_lstm.predict(Xfrag_rnn, batch_size=128, verbose=0).ravel()
    # truths normalized
    truths_norm_frag = y_test_frag
    # convert to physical km
    mean = frag_means[i,0]; std = frag_stds[i,0]
    kal_phys = kal_preds_norm_frag * std + mean
    rnn_phys = preds_rnn_frag * std + mean
    lstm_phys = preds_lstm_frag * std + mean
    truth_phys = truths_norm_frag * std + mean
    # metrics
    kal_rmse = math.sqrt(mean_squared_error(truth_phys, kal_phys))
    rnn_rmse = math.sqrt(mean_squared_error(truth_phys, rnn_phys))
    lstm_rmse = math.sqrt(mean_squared_error(truth_phys, lstm_phys))
    kal_mae = mean_absolute_error(truth_phys, kal_phys)
    rnn_mae = mean_absolute_error(truth_phys, rnn_phys)
    lstm_mae = mean_absolute_error(truth_phys, lstm_phys)
    frag_metrics.append({
        "frag_id": i,
        "n_test": int(m),
        "kalman_rmse_km": float(kal_rmse),
        "rnn_rmse_km": float(rnn_rmse),
        "lstm_rmse_km": float(lstm_rmse),
        "kalman_mae_km": float(kal_mae),
        "rnn_mae_km": float(rnn_mae),
        "lstm_mae_km": float(lstm_mae),
    })

# Save per-fragment errors
df_frag = pd.DataFrame(frag_metrics)
df_frag.to_csv(OUT_FRAG_ERRORS, index=False)
print("Saved per-fragment errors:", OUT_FRAG_ERRORS)

# Aggregate summary (mean across fragments, ignoring NaNs)
summary_rows = [
    {"method":"Kalman (1-step avg per-frag)", "rmse_km": float(df_frag["kalman_rmse_km"].dropna().mean()), "mae_km": float(df_frag["kalman_mae_km"].dropna().mean())},
    {"method":"Vanilla RNN (SimpleRNN)", "rmse_km": float(df_frag["rnn_rmse_km"].dropna().mean()), "mae_km": float(df_frag["rnn_mae_km"].dropna().mean())},
    {"method":"LSTM", "rmse_km": float(df_frag["lstm_rmse_km"].dropna().mean()), "mae_km": float(df_frag["lstm_mae_km"].dropna().mean())},
]
df_sum = pd.DataFrame(summary_rows)
df_sum.to_csv(OUT_SUMMARY, index=False)
print("Saved aggregate summary:", OUT_SUMMARY)
print(df_sum)

# -------------------------
# Plots: examples per fragment
# -------------------------
os.makedirs(EXAMPLES_DIR, exist_ok=True)
n_examples = min(6, N_use)
for fid in range(n_examples):
    Xfrag = X_test_list[fid]
    if Xfrag.shape[0] == 0: continue
    # select first test segment (plot m points)
    m = Xfrag.shape[0]
    mean = frag_means[fid,0]; std = frag_stds[fid,0]
    kal_preds = kalman_fragment_preds(alts_norm[fid], WINDOW_LEN, t_train)[:m] * std + mean
    rnn_preds = model_rnn.predict(Xfrag[...,None], verbose=0).ravel() * std + mean
    lstm_preds = model_lstm.predict(Xfrag[...,None], verbose=0).ravel() * std + mean
    truths = y_test_list[fid] * std + mean
    t_rel = np.arange(len(truths))
    plt.figure(figsize=(8,4))
    plt.plot(t_rel, truths, label="Truth")
    plt.plot(t_rel, kal_preds, label="Kalman")
    plt.plot(t_rel, rnn_preds, label="RNN")
    plt.plot(t_rel, lstm_preds, label="LSTM")
    plt.xlabel("Test sample (hourly)")
    plt.ylabel("Altitude (km)")
    plt.title(f"Fragment #{fid} - truth vs preds (test, m={len(truths)})")
    plt.legend()
    fname = os.path.join(EXAMPLES_DIR, f"frag_{fid}_preds.png")
    plt.tight_layout(); plt.savefig(fname, dpi=200); plt.close()
    print("Saved example:", fname)

# Error histogram (normalized space)
errs_kal = kalman_preds_flat - kalman_truths_flat
errs_rnn = preds_rnn_flat - y_test
errs_lstm = preds_lstm_flat - y_test

plt.figure(figsize=(8,5))
plt.hist(errs_kal, bins=80, alpha=0.6, label="Kalman (norm)", density=True)
plt.hist(errs_rnn, bins=80, alpha=0.6, label="RNN (norm)", density=True)
plt.hist(errs_lstm, bins=80, alpha=0.6, label="LSTM (norm)", density=True)
plt.legend(); plt.xlabel("Normalized error"); plt.ylabel("Density")
plt.title("Prediction error distributions (normalized)")
plt.tight_layout(); plt.savefig("phase5_error_hist_norm.png", dpi=200); plt.close()
print("Saved phase5_error_hist_norm.png")

print("Phase5_final complete ✅")
