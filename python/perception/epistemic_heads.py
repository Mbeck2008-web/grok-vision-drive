"""P11A: small calibrated epistemic uncertainty head (FP32, numpy only, advisory).

The head is a tiny L2 logistic model on causal perception/kinematic signals.
It outputs a probability, isotonic-calibrated on the same clip used to fit the
model, that the current lane path is
EGO-PATH CONSISTENT: the lane-path lateral position at y = 10 m is within
CONSISTENCY_TOL_M of where the ego vehicle's own future path crosses
y = 10 m. Per P12 section 0b that reference comes from future ego poses, so
it measures ego-path consistency, NOT lane accuracy. Nothing here is a lane
detector score.

This isotonic map did not transfer across clips: cross-clip ECE worsened
compared with the raw probability, to 0.4024 (fit clip015, eval clip000_ctrl)
and 0.1923 (fit clip000_ctrl, eval clip015). Use the output as advisory only,
not as a calibrated confidence.

Outputs are advisory only. This module has no control output and does not
import or reference heartbeat, AEB, engage or actuation code.

Invalid input (NaN, inf, wrong shape, non-numeric) never raises on the
inference path: the frame is marked invalid and gets the most uncertain
answer (p = 0.5, epistemic std = the largest value seen at fit time).

Fit, save and load live in python/train/fit_epistemic_cal.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SCHEMA = "gvd.epistemic_heads.v1"
LABEL_KIND = "ego_path_consistency"
CONSISTENCY_TOL_M = 1.0
LOOKAHEAD_M = 10.0

FEATURE_NAMES: tuple[str, ...] = (
    "lane_conf",
    "path_conf",
    "path_drivable",
    "n_lane_polys_div4",
    "lane_curv_x20_clipped",
    "max_det_conf",
    "n_veh_dets_div5",
    "ego_speed_div20",
    "ego_yaw_rate_x3_clipped",
    "luma_mean",
    "bright_frac",
    "luma_std",
)
N_FEATURES = len(FEATURE_NAMES)

STD_FLOOR = 1e-6
_STD_FLOOR_SCALE = 1e-6


class EpistemicInputError(ValueError):
    """Raised by strict helpers when an input is not finite / well formed."""


def _is_number(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return True
    return isinstance(v, (int, float, np.integer, np.floating))


def feature_vector(signals: dict[str, Any]) -> np.ndarray:
    """Build the FP32 feature row from raw per-frame signals.

    Required keys: lane_conf, path_conf, path_drivable, n_lane_polys,
    lane_curv, max_det_conf, n_veh_dets, ego_speed, ego_yaw_rate,
    luma_mean, bright_frac, luma_std. Missing, non-numeric or non-finite
    values raise EpistemicInputError.
    """
    if not isinstance(signals, dict):
        raise EpistemicInputError("signals must be a dict")
    keys = (
        "lane_conf", "path_conf", "path_drivable", "n_lane_polys", "lane_curv",
        "max_det_conf", "n_veh_dets", "ego_speed", "ego_yaw_rate",
        "luma_mean", "bright_frac", "luma_std",
    )
    vals: list[float] = []
    for k in keys:
        if k not in signals:
            raise EpistemicInputError("missing signal: " + k)
        v = signals[k]
        if not _is_number(v):
            raise EpistemicInputError("non-numeric signal: " + k)
        try:
            f = float(v)
        except (OverflowError, ValueError):
            # e.g. an int too large for a float
            raise EpistemicInputError("non-finite signal: " + k) from None
        if not math.isfinite(f):
            raise EpistemicInputError("non-finite signal: " + k)
        vals.append(f)
    (lane_conf, path_conf, drivable, n_polys, curv, max_det, n_veh,
     speed, yr, luma, bright, luma_sd) = vals
    row = np.array([
        lane_conf,
        path_conf,
        1.0 if drivable != 0.0 else 0.0,
        n_polys / 4.0,
        min(3.0, max(-3.0, curv * 20.0)),
        max_det,
        n_veh / 5.0,
        speed / 20.0,
        min(3.0, max(-3.0, yr * 3.0)),
        luma,
        bright,
        luma_sd,
    ], dtype=np.float32)
    if not np.all(np.isfinite(row)):
        raise EpistemicInputError("feature overflow to non-finite")
    return row


def _as_matrix(x: Any) -> tuple[np.ndarray | None, np.ndarray]:
    """Return (float64 matrix or None, valid mask). None means unusable shape."""
    try:
        arr = np.asarray(x)
    except Exception:
        return None, np.zeros(0, dtype=bool)
    if arr.dtype == object or arr.dtype.kind not in "biuf":
        return None, np.zeros(0, dtype=bool)
    if arr.ndim == 0:
        return None, np.zeros(0, dtype=bool)
    if arr.ndim == 1:
        if arr.shape[0] == N_FEATURES:
            arr = arr.reshape(1, N_FEATURES)
        elif arr.shape[0] == 0:
            arr = arr.reshape(0, N_FEATURES)
        else:
            return None, np.zeros(0, dtype=bool)
    if arr.ndim != 2 or arr.shape[1] != N_FEATURES:
        return None, np.zeros(0, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        m = arr.astype(np.float64)
    valid = np.all(np.isfinite(m), axis=1)
    return m, valid


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: weighted isotonic (non-decreasing) fit."""
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = len(y)
    vals: list[float] = []
    wts: list[float] = []
    cnts: list[int] = []
    for i in range(n):
        vals.append(float(y[i]))
        wts.append(float(w[i]))
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnts.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnts.pop()
            nw = w1 + w2
            vals.append((v1 * w1 + v2 * w2) / nw if nw > 0 else 0.5 * (v1 + v2))
            wts.append(nw)
            cnts.append(c1 + c2)
    out = np.empty(n, dtype=np.float64)
    k = 0
    for v, c in zip(vals, cnts):
        out[k:k + c] = v
        k += c
    return out


@dataclass
class IsotonicMap:
    """Monotone non-decreasing map from raw probability to calibrated probability.

    x are strictly increasing raw-probability knots, y the fitted values
    (non-decreasing, in [0, 1]). Prediction is linear interpolation, clipped
    to the end knots. An empty map is the identity.
    """
    x: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        if len(self.x) == 0:
            return np.clip(p, 0.0, 1.0)
        if len(self.x) == 1:
            return np.full(p.shape, float(self.y[0]))
        return np.clip(np.interp(p, self.x, self.y), 0.0, 1.0)

    def is_monotone(self) -> bool:
        return bool(np.all(np.diff(self.y) >= 0.0) and np.all(np.diff(self.x) > 0.0))


def fit_isotonic(p: np.ndarray, y: np.ndarray) -> IsotonicMap:
    """Fit an isotonic calibration map. Ties in p are pooled first."""
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(p) == 0:
        return IsotonicMap()
    order = np.argsort(p, kind="mergesort")
    ps, ys = p[order], y[order]
    uniq, inv, counts = np.unique(ps, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq), dtype=np.float64)
    np.add.at(sums, inv.reshape(-1), ys)
    means = sums / counts
    fitted = pava(means, counts.astype(np.float64))
    return IsotonicMap(x=uniq.astype(np.float64), y=np.clip(fitted, 0.0, 1.0))


def _guess_rows(x: Any) -> int:
    if x is None:
        return 0
    if isinstance(x, (list, tuple)):
        if len(x) and isinstance(x[0], (list, tuple, np.ndarray)):
            return len(x)
        return 1
    if isinstance(x, np.ndarray):
        if x.ndim >= 2:
            return int(x.shape[0])
        if x.ndim == 1 and x.dtype == object and len(x) and isinstance(x[0], (list, tuple, np.ndarray)):
            return int(len(x))
        return 1
    return 1


@dataclass
class EpistemicOutput:
    """Advisory output. Float arrays are FP32, length = number of input rows."""
    p_consistent: np.ndarray
    p_raw: np.ndarray
    epistemic_std: np.ndarray
    valid: np.ndarray
    label_kind: str = LABEL_KIND

    def __len__(self) -> int:
        return int(len(self.p_consistent))


@dataclass
class EpistemicFusedHead:
    """Small fused head: standardized linear logit + last-layer Laplace + isotonic map."""
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    precision: np.ndarray  # posterior precision of [w, b], (d+1, d+1)
    iso: IsotonicMap
    max_epi_std: float
    base_rate: float
    n_fit: int
    fit_clips: tuple[str, ...] = ()
    label_kind: str = LABEL_KIND
    tol_m: float = CONSISTENCY_TOL_M

    def _standardize(self, m: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            z = (m - self.mean) / self.scale
        return np.where(np.isfinite(z), z, 0.0)

    def logit(self, m: np.ndarray) -> np.ndarray:
        z = self._standardize(m)
        with np.errstate(over="ignore", invalid="ignore"):
            return z @ self.weights + self.bias

    def epistemic_std_logit(self, m: np.ndarray) -> np.ndarray:
        z = self._standardize(m)
        phi = np.concatenate([z, np.ones((len(z), 1))], axis=1)
        cov = np.linalg.inv(self.precision)
        with np.errstate(over="ignore", invalid="ignore"):
            var = np.einsum("ij,jk,ik->i", phi, cov, phi)
        var = np.maximum(var, 0.0)
        return np.sqrt(var)

    def predict(self, x: Any) -> EpistemicOutput:
        """Advisory prediction. Never raises on bad input; marks it invalid."""
        m, valid = _as_matrix(x)
        if m is None:
            n = _guess_rows(x)
            return EpistemicOutput(
                p_consistent=np.full(n, 0.5, dtype=np.float32),
                p_raw=np.full(n, 0.5, dtype=np.float32),
                epistemic_std=np.full(n, self.max_epi_std, dtype=np.float32),
                valid=np.zeros(n, dtype=bool),
            )
        n = len(m)
        p_raw = np.full(n, 0.5, dtype=np.float64)
        p_cal = np.full(n, 0.5, dtype=np.float64)
        epi = np.full(n, float(self.max_epi_std), dtype=np.float64)
        if np.any(valid):
            mv = m[valid]
            pr = sigmoid(self.logit(mv))
            pr = pr.astype(np.float32).astype(np.float64)
            pc = self.iso(pr)
            ev = self.epistemic_std_logit(mv)
            p_raw[valid] = pr
            p_cal[valid] = pc
            epi[valid] = ev
        p_raw = np.clip(np.where(np.isfinite(p_raw), p_raw, 0.5), 0.0, 1.0)
        p_cal = np.clip(np.where(np.isfinite(p_cal), p_cal, 0.5), 0.0, 1.0)
        epi = np.where(np.isfinite(epi), epi, self.max_epi_std)
        epi = np.clip(epi, 0.0, float(np.finfo(np.float32).max))
        return EpistemicOutput(
            p_consistent=p_cal.astype(np.float32),
            p_raw=p_raw.astype(np.float32),
            epistemic_std=epi.astype(np.float32),
            valid=valid.astype(bool),
        )

    def to_dict(self) -> dict[str, Any]:
        def hexes(a: np.ndarray) -> list[str]:
            return [float(v).hex() for v in np.asarray(a, dtype=np.float64).reshape(-1)]
        return {
            "schema": SCHEMA,
            "label_kind": self.label_kind,
            "tol_m": float(self.tol_m).hex(),
            "feature_names": list(FEATURE_NAMES),
            "mean": hexes(self.mean),
            "scale": hexes(self.scale),
            "weights": hexes(self.weights),
            "bias": float(self.bias).hex(),
            "precision": hexes(self.precision),
            "iso_x": hexes(self.iso.x),
            "iso_y": hexes(self.iso.y),
            "max_epi_std": float(self.max_epi_std).hex(),
            "base_rate": float(self.base_rate).hex(),
            "n_fit": int(self.n_fit),
            "fit_clips": list(self.fit_clips),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EpistemicFusedHead":
        if not isinstance(d, dict) or d.get("schema") != SCHEMA:
            raise EpistemicInputError("not an epistemic head file (schema mismatch)")
        if list(d.get("feature_names") or []) != list(FEATURE_NAMES):
            raise EpistemicInputError("feature names mismatch")
        if d.get("label_kind") != LABEL_KIND:
            raise EpistemicInputError("label kind mismatch")

        def arr(key: str) -> np.ndarray:
            v = d.get(key)
            if not isinstance(v, list):
                raise EpistemicInputError("bad field: " + key)
            try:
                out = np.array([float.fromhex(s) for s in v], dtype=np.float64)
            except (TypeError, ValueError):
                raise EpistemicInputError("bad field: " + key) from None
            if not np.all(np.isfinite(out)):
                raise EpistemicInputError("non-finite field: " + key)
            return out

        def scal(key: str) -> float:
            try:
                v = float.fromhex(d[key])
            except (KeyError, TypeError, ValueError):
                raise EpistemicInputError("bad field: " + key) from None
            if not math.isfinite(v):
                raise EpistemicInputError("non-finite field: " + key)
            return v

        mean, scale, w = arr("mean"), arr("scale"), arr("weights")
        if len(mean) != N_FEATURES or len(scale) != N_FEATURES or len(w) != N_FEATURES:
            raise EpistemicInputError("parameter length mismatch")
        if np.any(scale <= 0.0):
            raise EpistemicInputError("scale must be positive")
        prec = arr("precision")
        if len(prec) != (N_FEATURES + 1) ** 2:
            raise EpistemicInputError("precision shape mismatch")
        prec = prec.reshape(N_FEATURES + 1, N_FEATURES + 1)
        if not np.allclose(prec, prec.T, rtol=0, atol=1e-9):
            raise EpistemicInputError("precision not symmetric")
        try:
            np.linalg.cholesky(prec)
        except np.linalg.LinAlgError:
            raise EpistemicInputError("precision not positive definite") from None
        ix, iy = arr("iso_x"), arr("iso_y")
        if len(ix) != len(iy):
            raise EpistemicInputError("isotonic length mismatch")
        iso = IsotonicMap(x=ix, y=iy)
        if not iso.is_monotone():
            raise EpistemicInputError("calibration map is not monotone")
        if np.any(iy < 0.0) or np.any(iy > 1.0):
            raise EpistemicInputError("calibration values outside [0, 1]")
        mx = scal("max_epi_std")
        if mx < 0.0:
            raise EpistemicInputError("max_epi_std negative")
        return cls(
            mean=mean, scale=scale, weights=w, bias=scal("bias"), precision=prec,
            iso=iso, max_epi_std=mx, base_rate=scal("base_rate"),
            n_fit=int(d.get("n_fit", 0)), fit_clips=tuple(d.get("fit_clips") or ()),
            tol_m=scal("tol_m"),
        )


def fit_logistic(z: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 100) -> tuple[np.ndarray, float]:
    """Newton-IRLS for L2 logistic regression. Deterministic, starts at zero.

    The intercept is not penalized. Returns (weights, bias).
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = z.shape
    phi = np.concatenate([z, np.ones((n, 1))], axis=1)
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.full(d + 1, float(l2))
    reg[-1] = 0.0
    for _ in range(int(iters)):
        p = sigmoid(phi @ theta)
        g = phi.T @ (p - y) + reg * theta
        s = np.maximum(p * (1.0 - p), 1e-12)
        h = (phi * s[:, None]).T @ phi + np.diag(reg) + 1e-10 * np.eye(d + 1)
        step = np.linalg.solve(h, g)
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-12:
            break
    return theta[:d].copy(), float(theta[d])


def laplace_precision(z: np.ndarray, w: np.ndarray, b: float, l2: float = 1.0) -> np.ndarray:
    """GGN posterior precision H = Phi^T S Phi + diag(l2, ..., l2, eps) (+ jitter)."""
    z = np.asarray(z, dtype=np.float64)
    n, d = z.shape
    phi = np.concatenate([z, np.ones((n, 1))], axis=1)
    p = sigmoid(phi @ np.concatenate([w, [b]]))
    s = p * (1.0 - p)
    reg = np.full(d + 1, float(l2))
    reg[-1] = 1e-6  # weak intercept prior keeps H positive definite
    return (phi * s[:, None]).T @ phi + np.diag(reg) + 1e-10 * np.eye(d + 1)


def fit_head(
    x: Any,
    y: Any,
    *,
    l2: float = 1.0,
    fit_clips: tuple[str, ...] = (),
    tol_m: float = CONSISTENCY_TOL_M,
) -> EpistemicFusedHead:
    """Fit the head and its isotonic calibration on one fit set.

    x: (n, N_FEATURES) finite features. y: (n,) labels in {0, 1}
    (1 = ego-path consistent). Strict: raises EpistemicInputError on empty,
    non-finite, wrong-shape or non-binary input. Degenerate label sets
    (all one class, single sample) are allowed.
    """
    try:
        raw = np.asarray(x)
    except Exception:
        raise EpistemicInputError("features must be numeric") from None
    m, valid = _as_matrix(x)
    if m is None:
        raise EpistemicInputError("features must be (n, %d)" % N_FEATURES)
    if raw.ndim == 1 and raw.shape[0] != N_FEATURES:
        raise EpistemicInputError("features must be (n, %d)" % N_FEATURES)
    if len(m) == 0:
        raise EpistemicInputError("empty fit set")
    if not np.all(valid):
        raise EpistemicInputError("non-finite feature in fit set")
    try:
        yy = np.asarray(y, dtype=np.float64).reshape(-1)
    except Exception:
        raise EpistemicInputError("labels must be numeric") from None
    if len(yy) != len(m):
        raise EpistemicInputError("label count mismatch")
    if not np.all(np.isfinite(yy)) or not np.all((yy == 0.0) | (yy == 1.0)):
        raise EpistemicInputError("labels must be 0 or 1")
    if not (math.isfinite(l2) and l2 > 0.0):
        raise EpistemicInputError("l2 must be positive and finite")

    mean = m.mean(axis=0)
    sd = m.std(axis=0)
    scale = np.where(sd > _STD_FLOOR_SCALE, sd, 1.0)
    z = (m - mean) / scale
    w, b = fit_logistic(z, yy, l2=l2)
    prec = laplace_precision(z, w, b, l2=l2)
    p_raw = sigmoid(z @ w + b)
    iso = fit_isotonic(p_raw, yy)
    head = EpistemicFusedHead(
        mean=mean, scale=scale, weights=w, bias=b, precision=prec, iso=iso,
        max_epi_std=0.0, base_rate=float(yy.mean()), n_fit=int(len(m)),
        fit_clips=tuple(fit_clips), tol_m=float(tol_m),
    )
    ev = head.epistemic_std_logit(m)
    head.max_epi_std = float(max(np.max(ev), STD_FLOOR)) if len(ev) else STD_FLOOR
    return head


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials. n == 0 -> (nan, nan)."""
    k = int(k)
    n = int(n)
    if n <= 0:
        return float("nan"), float("nan")
    if k < 0 or k > n:
        raise EpistemicInputError("wilson_ci needs 0 <= k <= n")
    ph = k / n
    den = 1.0 + z * z / n
    centre = (ph + z * z / (2.0 * n)) / den
    half = z * math.sqrt(ph * (1.0 - ph) / n + z * z / (4.0 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return float(lo), float(hi)


def binary_ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width binned ECE for binary labels."""
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(p) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if np.any(m):
            e += (m.sum() / len(p)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(e)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(p) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC with ties counted as 0.5. nan if one class missing."""
    y = np.asarray(y).reshape(-1).astype(np.int64)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    r_pos = ranks[y == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))
