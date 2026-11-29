"""Behavioral fingerprint of an Ag2S triplet, measured from outside (inputs in, electrodes out).

See experiments/fingerprint/README.md and the project doc behavioral-fingerprinting-notes.md.

The substrate is the open-loop triplet: two sensor electrodes on A driven by voltages we choose,
all 15 output electrodes read back. No body, no world. Every wiring receives the *same* input
protocol, so snapshots are paired across wirings by input history (notes R4).

Pieces:
  baseline()      shared warm input stream (two channels, volts)
  perturb()       the four generic input attributes: common, diff, contrast, tempo
  warm_state()    a triplet warmed for WARM_S seconds on the baseline (notes R1)
  fim()           local Fisher information per attribute, per time step (notes Q2)
  forgetting()    branch, kick apart, rejoin on identical input, watch them merge (notes Q1)
  resolution()    which nearby inputs the reservoir can tell apart (blind spots, notes Q1)
  skin()          response-equivalence snapshots along baseline + hypercone ramps (notes Q4)
  diffusion_map() nonlinear embedding of a distance matrix
"""
import copy
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2STriplet  # noqa: E402

DT = 0.05            # s per step (agent setting)
VMAX = 0.1           # V, soft link cap and sensor range (confirmatory setting)
MID = 0.05           # V, middle of the sensor range
WARM_S = 20.0        # s of baseline before measuring
WIN_S = 30.0         # s measurement window
NOISE = 0.0          # V, input-electrode noise. Kept at 0: bridges grow on the sign of dV, so even
                     # 2 mV of per-step noise randomises growth and the network never warms.
SIG_OBS = 0.01       # readout noise, in output units (electrode V / VMAX): a 1 mV voltmeter
N_OUT = 15           # 3 nets x 5 electrodes
ATTRS = ("common", "diff", "contrast", "tempo")
# One "unit" of each attribute: 10 mV for the voltage attributes, 100% for the relative ones.
UNIT = {"common": 0.01, "diff": 0.01, "contrast": 1.0, "tempo": 1.0}
H_FD = {"common": 2.5, "diff": 2.5, "contrast": 0.1, "tempo": 0.1}   # finite-difference step, in units


MODEL = {}   # extra Ag2STriplet kwargs, e.g. V2 below; empty = v1 (all results before 2026-11-22 pm)
V2 = dict(model_version="v2", growth_rate=1e-11, model_kw={"v_set": 0.05})   # v2_rerun settings


def make(seed, gains=None, noise=NOISE, noise_seed=0):
    t = Ag2STriplet(seed=seed, loop_gain=1.0, v_max=VMAX, link_mode="soft", input_noise=noise, **MODEL)
    t.link_gains = np.full(6, 4.0) if gains is None else np.asarray(gains, float).copy()
    t.noise_rng = np.random.default_rng(noise_seed)
    return t


def clone(tri, noise_seed):
    c = copy.deepcopy(tri)
    c.noise_rng = np.random.default_rng(noise_seed)
    return c


# ---------------------------------------------------------------- inputs

def _ou(n, tau, rng):
    a = np.exp(-DT / tau)
    x = np.zeros(n)
    e = rng.normal(size=n) * np.sqrt(1 - a * a)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def baseline(total_s=WARM_S + WIN_S + 60.0, seed=2026, sd_common=0.24, sd_diff=0.12, tau1=1.5, tau2=0.5):
    """Shared two-channel input, in volts *before* the sensor clip to [0, VMAX].

    Calibrated to closed-loop foraging (untrained wirings 8-15, sensor gain 6): after clipping the
    sensors sit at a limit ~86% of the time, common-mode sd ~0.046 V, left-right sd ~0.027 V, mean
    step change ~2 mV. Smooth (OU filtered twice) because the body's motion makes it smooth; that
    matters, since bridges in this model grow only while their junction voltage is rising.
    Returned at 4x the step rate so the tempo attribute can resample it smoothly.
    """
    rng = np.random.default_rng(seed)
    sub = DT / 4
    n = int(total_s / DT) * 4

    def smooth():
        x = np.zeros(n); y = np.zeros(n)
        a1, a2 = np.exp(-sub / tau1), np.exp(-sub / tau2)
        e = rng.normal(size=n)
        for i in range(1, n):
            x[i] = a1 * x[i - 1] + e[i]
            y[i] = a2 * y[i - 1] + (1 - a2) * x[i]
        return (y - y.mean()) / y.std()

    c, d = sd_common * smooth(), sd_diff * smooth()
    return {"t": np.arange(n) * sub, "u": np.c_[MID + c + d / 2, MID + c - d / 2]}


def segment(base, t0, n_steps, attr=None, theta=0.0, ramp=False):
    """Steps [t0, t0 + n_steps*DT) of the baseline, with an attribute perturbation in units.

    ramp=True grows theta linearly from 0 to its value over the segment (the hypercone banana).
    """
    th = theta * (np.linspace(0, 1, n_steps) if ramp else np.ones(n_steps))
    tt = t0 + np.arange(n_steps) * DT
    if attr == "tempo":   # time runs faster by (1 + theta): changes arrive sooner and steeper
        tt = t0 + np.cumsum(np.r_[0, (1 + th[:-1]) * DT])
    u = np.c_[np.interp(tt, base["t"], base["u"][:, 0]), np.interp(tt, base["t"], base["u"][:, 1])]
    if attr == "common":
        u = u + (th * UNIT["common"])[:, None]
    elif attr == "diff":
        u = u + (th * UNIT["diff"])[:, None] * np.array([0.5, -0.5])
    elif attr == "contrast":
        u = MID + (1 + th[:, None]) * (u - MID)
    return np.clip(u, 0.0, VMAX)


def drive(tri, U, record_state=False):
    Y = np.empty((len(U), N_OUT))
    S = [] if record_state else None
    for i, (a, b) in enumerate(U):
        tri.step(a, b)
        Y[i] = tri.h.ravel() / VMAX
        if record_state:
            S.append(np.concatenate([n._L for n in tri.nets]) / 1.53e-9)
    return (Y, np.array(S)) if record_state else Y


def warm_state(seed, gains=None, base=None):
    base = base or baseline()
    tri = make(seed, gains)
    drive(tri, segment(base, 0.0, int(WARM_S / DT)))
    return tri, base


def motors(Y, seed):
    """The two wheel commands an Ag2SAgent would read from these electrodes (task tier)."""
    rng = np.random.default_rng(1000 * seed + 23)
    wL = (lambda v: v / v.sum())(rng.uniform(0.2, 1.0, 5))
    wR = (lambda v: v / v.sum())(rng.uniform(0.2, 1.0, 5))
    return np.c_[2 * Y[:, 5:10] @ wL - 1, 2 * Y[:, 10:15] @ wR - 1]


# ---------------------------------------------------------------- 1. local Fisher information

def fim(W, base, seed, attrs=ATTRS, h_scale=1.0, win_s=1.0):
    """Local Fisher information per attribute, per 1-s window, for a perturbation held across the window.

    The dynamics are deterministic and the sensors clip, so the response to a tiny change is
    piecewise flat with sharp switching events, and a pointwise derivative is ill-defined (it
    depends on the step size). We therefore use finite, stated perturbation sizes (H_FD units) and
    pool over 1-s windows: F_ab(w) = sum over steps t in window w of D_a(t) . D_b(t) / SIG_OBS^2,
    where D_a = [Y(+h_a) - Y(-h_a)] / (2 h_a). F = 1 means a one-unit change of that attribute is
    just detectable (d' = 1) from one second of readout. Electrodes and motor commands.
    """
    n = int(WIN_S / DT)
    k = int(win_s / DT)
    J = {}
    for a in attrs:
        h = H_FD[a] * h_scale
        J[a] = (drive(clone(W, 0), segment(base, WARM_S, n, a, +h))
                - drive(clone(W, 0), segment(base, WARM_S, n, a, -h))) / (2 * h)
    out = {}
    for name, Js in (("electrodes", [J[a] for a in attrs]), ("motors", [motors(J[a], seed) + 1 for a in attrs])):
        M = np.stack(Js, -1)                                       # (n, k_out, A)
        Ft = np.einsum("tka,tkb->tab", M, M) / SIG_OBS ** 2
        out[name] = Ft[: n // k * k].reshape(n // k, k, len(attrs), len(attrs)).sum(1)
    out["J"] = np.stack([J[a] for a in attrs], -1)
    return out


# ---------------------------------------------------------------- 2. forgetting

KICKS = {
    # name: (what copy 1 gets, what copy 2 gets) during the kick, as functions of the baseline U
    "left_vs_right": (lambda U: np.tile([VMAX, 0.0], (len(U), 1)), lambda U: np.tile([0.0, VMAX], (len(U), 1))),
    "tiny": (lambda U: U, lambda U: U * np.array([0.98, 1.0])),   # left sensor 2% dimmer
}


def forgetting(W, base, kick="left_vs_right", kick_s=2.0, t_branch=(0.0, 10.0, 20.0), after_s=40.0,
               smooth_s=1.0):
    """Branch a warm state into two copies, give them different inputs for kick_s, then feed both
    the same baseline. Kicks act after the sensor clip, so they register even when sensors are
    saturated.

    Returns the separation of the copies' electrode outputs (1-s running mean) in units of the
    readout noise of that mean (< 1: a voltmeter can no longer tell them apart), and the mean
    absolute difference of their bridge lengths (gap units), per branch time.
    """
    nk, na = int(kick_s / DT), int(after_s / DT)
    k = int(smooth_s / DT)
    floor = SIG_OBS * np.sqrt(2.0 / k * N_OUT)
    sm = lambda x: np.apply_along_axis(lambda v: np.convolve(v, np.ones(k) / k, "valid"), 0, x)
    res = []
    for tb in t_branch:
        S = clone(W, 0)
        if tb > 0:
            drive(S, segment(base, WARM_S, int(tb / DT)))
        t0 = WARM_S + tb
        Uk = segment(base, t0, nk)
        runs = []
        for f in KICKS[kick]:
            c = clone(S, 0)
            Yk, Lk = drive(c, np.clip(f(Uk), 0, VMAX), True)
            Ya, La = drive(c, segment(base, t0 + kick_s, na), True)
            runs.append((np.r_[Yk, Ya], np.r_[Lk, La]))
        dy = np.linalg.norm(sm(runs[0][0]) - sm(runs[1][0]), axis=1) / floor
        dl = np.abs(runs[0][1] - runs[1][1]).mean(1)
        res.append({"t_branch": tb, "sep": np.r_[np.full(k - 1, np.nan), dy], "dl": dl})
    return {"t": (np.arange(nk + na) - nk) * DT, "branches": res, "kick_s": kick_s, "kick": kick}


def forgetting_summary(fg):
    """Per branch: separation at the end of the kick, time after the kick until it first falls below
    half of that, separation and bridge difference left 30-40 s after the kick (all in the units
    of forgetting())."""
    t = fg["t"]
    out = []
    for b in fg["branches"]:
        sep = np.nan_to_num(b["sep"])
        i0 = np.searchsorted(t, 0.0)
        peak = sep[i0]
        below = np.where((t >= 0) & (sep < 0.5 * peak))[0]
        late = (t >= 30) & (t < 40)
        out.append({"end_kick": float(peak), "half_s": float(t[below[0]]) if len(below) else np.inf,
                    "late_sep": float(sep[late].mean()), "late_bridge": float(b["dl"][late].mean()),
                    "kick_bridge": float(b["dl"][i0])})
    return out


# ---------------------------------------------------------------- 3. resolution / blind spots

GRID = np.arange(-3, 4)
GRID_V = 0.025        # V per grid step (pre-clip), about one closed-loop left-right sd


def resolution(W, base, probe_s=2.0):
    """Response to every (common, diff) offset on GRID x GRID_V, held for probe_s from the warm state.

    Returns the responses R (7, 7, T*15). Discriminability d'(i, j) = |R_i - R_j| / (sqrt(2) SIG_OBS).
    """
    n = int(probe_s / DT)
    R = np.zeros((len(GRID), len(GRID), n * N_OUT))
    U0 = segment(base, WARM_S, n)
    for i, c in enumerate(GRID):
        for j, d in enumerate(GRID):
            U = np.clip(U0 + c * GRID_V + d * GRID_V * np.array([0.5, -0.5]), 0, VMAX)
            R[i, j] = drive(clone(W, 0), U).ravel()
    return {"R": R, "noise": float(np.sqrt(2) * SIG_OBS)}


def resolution_maps(res):
    """Local resolution: mean d' to the grid neighbours, separately along common and along diff."""
    R, nz = res["R"], res["noise"]
    m = len(GRID)
    dc = np.full((m, m), np.nan); dd = np.full((m, m), np.nan)
    for i in range(m):
        for j in range(m):
            a = [np.linalg.norm(R[i, j] - R[k, j]) / nz for k in (i - 1, i + 1) if 0 <= k < m]
            b = [np.linalg.norm(R[i, j] - R[i, k]) / nz for k in (j - 1, j + 1) if 0 <= k < m]
            dc[i, j], dd[i, j] = np.mean(a), np.mean(b)
    return dc, dd


# ---------------------------------------------------------------- 4. the skin

PROBES = (("hold", None, 0.0), ("+common", "common", 2.0), ("-common", "common", -2.0),
          ("+diff", "diff", 2.0), ("-diff", "diff", -2.0))


def skin(W, base, ramps=(("diff", 4.0), ("diff", -4.0), ("common", 3.0), ("common", -3.0)),
         every_s=1.0, probe_s=1.0):
    """Snapshots along the baseline window and along four hypercone ramps (notes section 2).

    Each snapshot is described by how it *responds*: the clone is hit with each probe for probe_s
    (noise-free, so differences are the reservoir's, not the noise's). Feature = concatenated
    electrode responses. Snapshots are paired across wirings by (path, time).
    """
    n = int(WIN_S / DT); every = int(every_s / DT); npb = int(probe_s / DT)
    paths = [("baseline", None, 0.0)] + [(f"{a}{'+' if th > 0 else '-'}", a, th) for a, th in ramps]
    feats, meta = [], []
    for name, a, th in paths:
        c = clone(W, 3)
        U = segment(base, WARM_S, n, a, th, ramp=True)
        for k in range(0, n, every):
            drive(c, U[k:k + every])
            t_here = WARM_S + (k + every) * DT
            f = []
            for _, pa, pth in PROBES:
                p = clone(c, 0)
                Up = segment(base, t_here, npb, pa, pth)
                if a is not None and a != "tempo":   # keep the path's current offset under the probe
                    off = segment(base, t_here, npb, a, th * (k + every) / n) - segment(base, t_here, npb)
                    Up = np.clip(Up + off, 0, VMAX)
                f.append(drive(p, Up).ravel())
            feats.append(np.concatenate(f))
            meta.append((name, (k + every) * DT, th * (k + every) / n))
    return np.array(feats), meta


def pdist(X):
    sq = (X * X).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))


def diffusion_map(D, k=3, eps=None, t=1):
    """Coifman-Lafon diffusion map (alpha = 1) of a distance matrix. Returns (coords, eigenvalues)."""
    if eps is None:   # kernel width: twice the median squared distance to the 10th neighbour
        eps = 2 * np.median(np.sort(D, 1)[:, min(10, len(D) - 1)]) ** 2
    K = np.exp(-D ** 2 / eps)
    q = K.sum(1)
    K = K / np.outer(q, q)
    d = K.sum(1)
    A = K / np.sqrt(np.outer(d, d))
    w, v = np.linalg.eigh(A)
    idx = np.argsort(w)[::-1]
    w, v = w[idx], v[:, idx]
    psi = v / v[:, [0]]
    return psi[:, 1:k + 1] * (w[1:k + 1] ** t), w[:k + 1]
