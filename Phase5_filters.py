"""
DebX Filters: EKF + UKF (with toggle + hybrid hooks)

- SimpleEKF: 2-body dynamics (fast, light)
- SimpleUKF: with J2 perturbation (accurate, research-grade)

✅ Toggle between EKF/UKF using USE_UKF
✅ get_filter() helper for other scripts
✅ Hybrid hooks for LSTM residual correction
✅ Pc computation placeholder
✅ Protected orbit checker (Gaganyaan corridor)
✅ Automatic 2D/3D handling in predict()
✅ Robust PD covariance handling for UKF sigma points
"""

import numpy as np
from scipy.linalg import block_diag

# ------------------------------------------------------
# Global toggle
# ------------------------------------------------------
USE_UKF = True   # 🔀 Set True for UKF, False for EKF

# ------------------------------------------------------
# Physics constants
# ------------------------------------------------------
MU = 398600.4418      # km^3/s^2, Earth's gravitational parameter
R_E = 6378.137        # km, Earth's radius
J2 = 1.08262668e-3    # Earth's J2 coefficient

# ------------------------------------------------------
# Utility: make matrix symmetric positive definite (PD)
# ------------------------------------------------------
def make_pos_def(P, min_eig=1e-8):
    """
    Return a symmetric matrix with eigenvalues clipped to >= min_eig.
    This reliably produces a positive-definite matrix suitable for Cholesky.
    """
    P = np.array(P, dtype=float)
    # Symmetrize
    P = 0.5 * (P + P.T)
    # Eigen-decomposition
    vals, vecs = np.linalg.eigh(P)
    vals_clipped = np.clip(vals, a_min=min_eig, a_max=None)
    P_pd = (vecs * vals_clipped) @ vecs.T
    # Ensure symmetry to machine precision
    P_pd = 0.5 * (P_pd + P_pd.T)
    return P_pd

# ------------------------------------------------------
# EKF implementation (2-body)
# ------------------------------------------------------
def two_body_acc(r):
    rnorm = np.linalg.norm(r)
    return -MU * r / (rnorm**3 + 1e-12)

def f_state(x, dt):
    r = x[:3]; v = x[3:]
    a = two_body_acc(r)
    r_new = r + v*dt
    v_new = v + a*dt
    return np.hstack((r_new, v_new))

def numeric_jacobian_f(x, dt, eps=1e-6):
    n = x.size
    F = np.zeros((n,n))
    fx = f_state(x, dt)
    for i in range(n):
        xp = x.copy()
        xp[i] += eps
        fxp = f_state(xp, dt)
        F[:,i] = (fxp - fx) / eps
    return F

class SimpleEKF:
    def __init__(self, x0, P0=None, process_q=1e-6, meas_r=1e-2):
        self.x = x0.astype(float)
        n = x0.size
        if P0 is None:
            self.P = np.eye(n) * 1.0
        else:
            self.P = make_pos_def(P0, min_eig=1e-10)

        # Build process noise Q
        q_pos = process_q
        q_vel = process_q * 0.1
        if n >= 6:
            self.Q = block_diag(np.eye(3)*q_pos, np.eye(3)*q_vel)
        elif n == 4:
            self.Q = block_diag(np.eye(2)*q_pos, np.eye(2)*q_vel)
        elif n == 3:
            self.Q = np.eye(3) * q_pos
        else:
            self.Q = np.eye(n) * q_pos

        # Measurement R
        if n >= 3:
            self.R = np.eye(3) * meas_r
        elif n == 2:
            self.R = np.eye(2) * meas_r
        else:
            self.R = np.eye(n) * meas_r

    def predict(self, dt):
        F = numeric_jacobian_f(self.x, dt)
        self.x = f_state(self.x, dt)
        self.P = F.dot(self.P).dot(F.T) + self.Q
        self.P = make_pos_def(self.P, min_eig=1e-12)
        return self.x.copy()

    def update_pos(self, z_pos):
        n = self.x.size
        H = np.eye(min(n, 3))
        y = z_pos - H.dot(self.x)
        S = H.dot(self.P).dot(H.T) + self.R
        K = self.P.dot(H.T).dot(np.linalg.inv(S))
        self.x = self.x + K.dot(y)
        self.P = (np.eye(n) - K.dot(H)).dot(self.P)
        self.P = make_pos_def(self.P, min_eig=1e-12)
        return self.x.copy(), self.P.copy()

# ------------------------------------------------------
# UKF implementation (with J2)
# ------------------------------------------------------
def accel_j2(r):
    r = np.asarray(r, dtype=float)
    if r.size == 2:
        x, y = r; z = 0.0; dim=2
    elif r.size == 3:
        x, y, z = r; dim=3
    else:
        raise ValueError(f"r must have 2 or 3 elements, got {r.size}")
    r_norm = np.sqrt(x**2 + y**2 + z**2)
    factor = 1.5 * J2 * MU * R_E**2 / (r_norm**5 + 1e-12)
    a_x = -MU * x / (r_norm**3 + 1e-12) * (1 - factor * (5*z**2/r_norm**2 - 1))
    a_y = -MU * y / (r_norm**3 + 1e-12) * (1 - factor * (5*z**2/r_norm**2 - 1))
    a_z = -MU * z / (r_norm**3 + 1e-12) * (1 - factor * (5*z**2/r_norm**2 - 3))
    return np.array([a_x, a_y] if dim==2 else [a_x, a_y, a_z])

def f_state_j2(state, dt):
    state = np.asarray(state, dtype=float)
    if state.size in [2,4]:
        r = state[:2]; v = state[2:] if state.size==4 else np.zeros(2)
        a = accel_j2(r)
        r_next = r + v*dt + 0.5*a*dt**2
        v_next = v + a*dt
        return np.concatenate([r_next, v_next])
    elif state.size in [3,6]:
        r = state[:3]; v = state[3:] if state.size==6 else np.zeros(3)
        a = accel_j2(r)
        r_next = r + v*dt + 0.5*a*dt**2
        v_next = v + a*dt
        return np.concatenate([r_next, v_next])
    else:
        raise ValueError(f"state must have 2,3,4,6 elements, got {state.size}")

class SimpleUKF:
    def __init__(self, x0, P0=None, process_q=1e-6, meas_r=1e-2,
                 alpha=1e-3, beta=2, kappa=0):
        self.x = x0.astype(float)
        n = len(x0); self.n = n
        if P0 is None:
            scale = max(1e-6, np.linalg.norm(self.x)*1e-6)
            self.P = np.eye(n) * (1.0 if scale==0 else scale)
        else:
            self.P = make_pos_def(P0, min_eig=1e-10)

        # Process & measurement noise
        q_pos = process_q; q_vel = process_q*0.1
        if n>=6: self.Q = block_diag(np.eye(3)*q_pos, np.eye(3)*q_vel)
        elif n==4: self.Q = block_diag(np.eye(2)*q_pos, np.eye(2)*q_vel)
        else: self.Q = np.eye(n)*q_pos
        if n>=3: self.R = np.eye(3)*meas_r
        elif n==2: self.R = np.eye(2)*meas_r
        else: self.R = np.eye(n)*meas_r

        # UKF params
        self.alpha=alpha; self.beta=beta; self.kappa=kappa
        self.lmbda = alpha**2*(n+kappa)-n
        self.gamma = np.sqrt(max(1e-12, n+self.lmbda))
        self.Wm = np.full(2*n+1, 1/(2*(n+self.lmbda)))
        self.Wc = np.full(2*n+1, 1/(2*(n+self.lmbda)))
        self.Wm[0] = self.lmbda/(n+self.lmbda)
        self.Wc[0] = self.lmbda/(n+self.lmbda) + (1-alpha**2+beta)

    # ---------- ROBUST SIGMA POINTS ----------
    def sigma_points(self, x, P):
        n = x.shape[0]
        eps = 1e-8  # tiny jitter for PD
        max_attempts = 5
        P_local = 0.5 * (P + P.T)  # ensure symmetry

        # Try Cholesky with retries
        for attempt in range(max_attempts):
            try:
                scale = max(n + self.lmbda, 1e-12)
                A = np.linalg.cholesky(scale * P_local)
                break
            except np.linalg.LinAlgError:
                # Add small jitter proportional to attempt number
                P_local += np.eye(n) * eps * (attempt + 1)
                # Force PD via eigen-decomposition as last resort
                eigvals, eigvecs = np.linalg.eigh(P_local)
                eigvals[eigvals < eps] = eps
                P_local = eigvecs @ np.diag(eigvals) @ eigvecs.T
                P_local = 0.5 * (P_local + P_local.T)
        else:
            # If all attempts fail, just use tiny identity
            A = np.linalg.cholesky(np.eye(n) * 1e-6)

        sigma_pts = np.zeros((2*n + 1, n))
        sigma_pts[0] = x
        for k in range(n):
            sigma_pts[k+1]     = x + A[:,k]
            sigma_pts[n+k+1]   = x - A[:,k]
        return sigma_pts
    # ---------- END OF SIGMA POINTS ----------

    def predict(self, dt):
        X = self.sigma_points(self.x, self.P)
        X_prop = np.array([f_state_j2(xi, dt) for xi in X])
        x_pred = np.sum(self.Wm[:,None]*X_prop, axis=0)
        P_pred = self.Q.copy()
        for i in range(2*self.n+1):
            d = (X_prop[i]-x_pred).reshape(-1,1)
            P_pred += self.Wc[i]*d.dot(d.T)
        self.x = x_pred
        self.P = make_pos_def(P_pred, min_eig=1e-12)
        self.X_prop = X_prop
        return self.x.copy()

    def update_pos(self, z_pos):
        Z = self.X_prop[:,:3]
        z_pred = np.sum(self.Wm[:,None]*Z, axis=0)
        Pz = self.R.copy()
        for i in range(2*self.n+1):
            d = (Z[i]-z_pred).reshape(-1,1)
            Pz += self.Wc[i]*d.dot(d.T)
        Pxz = np.zeros((self.n,3))
        for i in range(2*self.n+1):
            dx = (self.X_prop[i]-self.x).reshape(-1,1)
            dz = (Z[i]-z_pred).reshape(-1,1)
            Pxz += self.Wc[i]*dx.dot(dz.T)
        Pz = make_pos_def(Pz, min_eig=1e-12)
        K = Pxz.dot(np.linalg.inv(Pz))
        self.x = self.x + K.dot(z_pos - z_pred)
        self.P = make_pos_def(self.P - K.dot(Pz).dot(K.T), min_eig=1e-12)
        return self.x.copy(), self.P.copy()


# ------------------------------------------------------
# Factory
# ------------------------------------------------------
def get_filter(x0, **kwargs):
    filt = SimpleUKF(x0, **kwargs) if USE_UKF else SimpleEKF(x0, **kwargs)
    filt.P = make_pos_def(filt.P, min_eig=1e-10)
    return filt

# ------------------------------------------------------
# Placeholders
# ------------------------------------------------------
def hybrid_correct(x_pred, residual):
    return x_pred + residual

def compute_pc(cov1, cov2, r_rel, threshold=0.1):
    return np.exp(-np.linalg.norm(r_rel)/threshold)

def check_protected_orbit(x, corridor=(375,420)):
    r = np.linalg.norm(x[:3])
    alt = r - R_E
    return corridor[0]<=alt<=corridor[1]
