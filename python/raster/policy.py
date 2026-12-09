"""Tiny CPU policy for the Argus raster sim (spec ``gvd-argus-raster-spec.md`` phase 1, piece 4).

Phase-1 proof that the loop learns, not a driving model: a numpy MLP (38 -> 64 -> 64 -> 12,
~7.4k parameters) over the sim's vector observation plus an 11-number road-map preview read from
the sim's RoadIndex (``preview_features``; a stand-in for the raster encoder of the spec), trained by behaviour cloning from a
lookahead expert, with DAgger rounds (the learner drives, the expert labels the states it
visits). No raster input yet (the twin renderer is a separate piece) and no torch: numpy only.

Expert (privileged, documented): ``LookaheadExpert`` plans on a copy of the sim state. For each
of the 12 actions it steps the copy once with that action and then ``horizon - 1`` steps with
``scripted_controller`` (pure pursuit to the next goal, lane-heading fallback, curvature speed
cap), scores the rollout as the sim reward sum - ``event_penalty`` if it ends off-road or in a
collision + ``progress_w`` * metres driven, and takes the best first action (ties -> lowest
index). The copy is a separate ``BatchSim`` holding only the next ``horizon + 1`` traffic /
signal frames, so the planned env is never touched.

Nothing here changes sim semantics; it only reads ``BatchSim`` state arrays.
"""
from __future__ import annotations

import dataclasses
import math
import zipfile
from pathlib import Path

import numpy as np

from python.raster import sim as S

N_ACTIONS = S.N_ACTIONS
OBS_DIM = 27                     # ego 8 + goals 3x3 (ego frame) + goal mask 3 + 7 derived (see obs_features)
FEATURE_CLIP = 10.0
PREVIEW_S = (5.0, 10.0, 20.0, 35.0)   # metres along the route (centre -> goal 0 -> goal 1 -> goal 2)
AHEAD_S = (5.0, 10.0, 20.0)           # metres straight ahead along the ego heading
PREVIEW_DIM = 2 * len(PREVIEW_S) + len(AHEAD_S)
FEAT_DIM = OBS_DIM + PREVIEW_DIM      # policy input
# ego = [v, a_long, a_lat, delta, lane_off, theta, on_road, speed_limit]
EGO_SCALE = np.array([20.0, 5.0, 4.0, 0.55, 5.0, math.pi, 1.0, 30.0])
GOAL_SCALE = 50.0
ZERO_ACTION = 7                  # long jerk 0, lat jerk 0


# --------------------------------------------------------------------------- features
def _sanitize(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=FEATURE_CLIP, neginf=-FEATURE_CLIP)
    return np.clip(X, -FEATURE_CLIP, FEATURE_CLIP)


def obs_features(obs: dict) -> np.ndarray:
    """Sim observation (BatchSim batch or RasterSim single) -> finite (N, OBS_DIM) float64."""
    try:
        ego = np.asarray(obs["ego"], dtype=np.float64)
        goals = np.asarray(obs["goals"], dtype=np.float64)
        mask = np.asarray(obs["goal_mask"], dtype=np.float64)
    except (KeyError, TypeError) as e:
        raise ValueError(f"observation needs ego/goals/goal_mask: {e}") from None
    if ego.ndim == 1:
        ego, goals, mask = ego[None], goals[None], mask[None]
    n = ego.shape[0]
    if ego.shape != (n, 8) or goals.shape != (n, 3, 3) or mask.shape != (n, 3):
        raise ValueError(f"bad observation shapes ego {ego.shape} goals {goals.shape} mask {mask.shape}")
    with np.errstate(invalid="ignore", over="ignore"):
        m = np.nan_to_num(mask, nan=0.0) > 0.5
        e = ego / EGO_SCALE
        g = np.where(m[..., None], goals / GOAL_SCALE, 0.0).reshape(n, 9)
        # derived (same information, easier for a tiny MLP): heading error as cos/sin (theta wraps at
        # +-pi exactly where wrong-way driving lives), next-goal distance / bearing, pursuit curvature
        # and the lateral acceleration it needs at the current speed
        er = np.nan_to_num(ego, nan=0.0, posinf=1e6, neginf=-1e6)
        g0 = np.nan_to_num(goals[:, 0], nan=0.0, posinf=1e6, neginf=-1e6)
        m0 = m[:, 0]
        th = er[:, 5]
        dist = np.hypot(g0[:, 0], g0[:, 1])
        bear = np.arctan2(g0[:, 1], g0[:, 0])
        kap = 2.0 * g0[:, 1] / np.maximum(dist * dist, 4.0)
        d = np.stack([np.cos(th), np.sin(th), np.where(m0, dist / GOAL_SCALE, 0.0), np.where(m0, np.cos(bear), 0.0),
                      np.where(m0, np.sin(bear), 0.0), np.where(m0, 20.0 * kap, 0.0),
                      np.where(m0, er[:, 0] ** 2 * kap / 4.0, 0.0)], axis=1)
    return _sanitize(np.concatenate([e, g, m.astype(np.float64), d], axis=1))


def preview_features(env: S.BatchSim) -> np.ndarray:
    """Road-map preview (a vector stand-in for the raster the spec's encoder will see): for points
    PREVIEW_S metres along the route polyline (box centre -> next goals; straight ahead when no goal
    is left) the on-road flag and on-road * cos(route direction - lane direction) (-1 = that stretch
    is wrong-way), and for AHEAD_S points along the heading the on-road flag. Read-only on env."""
    n = env.n
    cx, cy = env._center()
    c, s = np.cos(env.psi), np.sin(env.psi)
    rows = np.arange(n)
    pts = [np.stack([cx, cy], 1)]
    last = pts[0] + 50.0 * np.stack([c, s], 1)
    for j in range(3):
        gi = env.gi + j
        g = env.goals[rows, np.minimum(gi, env.p.max_goals - 1), :2]
        ok = gi < env.n_goals
        last = np.where(ok[:, None], g, last)
        pts.append(last.copy())
    P_ = np.stack(pts, 1)                                    # (N, 4, 2)
    seg = P_[:, 1:] - P_[:, :-1]
    L = np.hypot(seg[..., 0], seg[..., 1])                   # (N, 3)
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(L, 1)], 1)
    qs = np.asarray(PREVIEW_S)
    xy, hd = [], []
    for sq in qs:
        k = np.clip((cum[:, 1:] < sq).sum(1), 0, 2)          # segment holding arc length sq
        k = np.where(cum[:, -1] < sq, 2, k)
        Lk = L[rows, k]
        u = np.where(Lk > 1e-9, (sq - cum[rows, k]) / np.where(Lk > 1e-9, Lk, 1.0), 0.0)
        p0, d = P_[rows, k], seg[rows, k]
        dirk = np.where(Lk > 1e-9, np.arctan2(d[:, 1], d[:, 0]), env.psi)
        beyond = sq - cum[:, -1]                             # past the last point: extend straight
        pt = np.where((beyond > 0)[:, None], P_[:, -1] + beyond[:, None] * np.stack([np.cos(dirk), np.sin(dirk)], 1),
                      p0 + u[:, None] * d)
        xy.append(pt)
        hd.append(dirk)
    for sq in AHEAD_S:
        xy.append(np.stack([cx + sq * c, cy + sq * s], 1))
        hd.append(env.psi)
    K = len(xy)
    XY = np.stack(xy, 1).reshape(-1, 2)
    HD = np.stack(hd, 1).reshape(-1)
    q = env.road.query(XY, np.repeat(env.z, K), env.p.z_gate, heading=HD)
    on = q["on_road"].reshape(n, K).astype(np.float64)
    cos_l = (np.cos(S._wrap(HD - q["lane_head"])).reshape(n, K)) * on
    m = len(PREVIEW_S)
    out = np.concatenate([on[:, :m], cos_l[:, :m], on[:, m:]], 1)
    return _sanitize(out)


def env_features(env: S.BatchSim, obs: dict) -> np.ndarray:
    """Policy input: ``obs_features(obs)`` + ``preview_features(env)`` -> (N, FEAT_DIM)."""
    return np.concatenate([obs_features(obs), preview_features(env)], axis=1)


# --------------------------------------------------------------------------- MLP
class MLPPolicy:
    """ReLU MLP over ``obs_features``; logits for the 12 actions. Pure numpy."""

    def __init__(self, obs_dim: int = FEAT_DIM, hidden: tuple = (64, 64), n_actions: int = N_ACTIONS, seed: int = 0):
        self.obs_dim, self.n_actions = int(obs_dim), int(n_actions)
        self.hidden = tuple(int(h) for h in hidden)
        if self.obs_dim < 1 or self.n_actions < 1 or any(h < 1 for h in self.hidden):
            raise ValueError("dims must be >= 1")
        rng = np.random.default_rng(seed)
        sizes = (self.obs_dim, *self.hidden, self.n_actions)
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            self.W.append(rng.normal(0.0, math.sqrt(2.0 / sizes[i]), size=(sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))

    @property
    def n_params(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))

    # -- state
    def _meta(self) -> np.ndarray:
        return np.array([self.obs_dim, self.n_actions, *self.hidden], dtype=np.int64)

    def state_dict(self) -> dict:
        sd = {"meta": self._meta()}
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            sd[f"W{i}"] = w.copy()
            sd[f"b{i}"] = b.copy()
        return sd

    def load_state_dict(self, sd: dict) -> None:
        meta = np.asarray(sd.get("meta", self._meta()))
        if meta.shape != self._meta().shape or not np.array_equal(meta, self._meta()):
            raise ValueError(f"checkpoint meta {meta.tolist()} != policy {self._meta().tolist()}")
        Ws, bs = [], []
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            if f"W{i}" not in sd or f"b{i}" not in sd:
                raise ValueError(f"checkpoint misses layer {i}")
            nw = np.asarray(sd[f"W{i}"], dtype=np.float64)
            nb = np.asarray(sd[f"b{i}"], dtype=np.float64)
            if nw.shape != w.shape or nb.shape != b.shape:
                raise ValueError(f"layer {i} shape {nw.shape}/{nb.shape} != {w.shape}/{b.shape}")
            if not (np.all(np.isfinite(nw)) and np.all(np.isfinite(nb))):
                raise ValueError(f"layer {i} has non-finite weights")
            Ws.append(nw.copy()); bs.append(nb.copy())
        extra = set(sd) - {"meta"} - {f"{p}{i}" for p in "Wb" for i in range(len(self.W))}
        if extra:
            raise ValueError(f"unexpected checkpoint keys {sorted(extra)}")
        self.W, self.b = Ws, bs

    def save(self, path) -> None:
        with open(Path(path), "wb") as fh:
            np.savez(fh, **self.state_dict())

    @classmethod
    def load(cls, path) -> "MLPPolicy":
        try:
            with np.load(Path(path), allow_pickle=False) as z:
                sd = {k: z[k] for k in z.files}
        except (OSError, ValueError, zipfile.BadZipFile, EOFError) as e:
            raise ValueError(f"unreadable checkpoint {path}: {e}") from None
        meta = sd.get("meta")
        if meta is None or meta.ndim != 1 or len(meta) < 3 or meta.dtype.kind not in "iu":
            raise ValueError("checkpoint has no valid meta")
        pol = cls(obs_dim=int(meta[0]), n_actions=int(meta[1]), hidden=tuple(int(h) for h in meta[2:]), seed=0)
        pol.load_state_dict(sd)
        return pol

    # -- forward / backward
    def _check_X(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None]
        if X.ndim != 2 or X.shape[1] != self.obs_dim:
            raise ValueError(f"features must be (N, {self.obs_dim}), got {X.shape}")
        return _sanitize(X)

    def _forward(self, X):
        hs = [X]
        h = X
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            h = h @ w + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
            hs.append(h)
        return hs

    def logits(self, X) -> np.ndarray:
        return self._forward(self._check_X(X))[-1]

    def act(self, X, greedy: bool = True, rng: np.random.Generator | None = None) -> np.ndarray:
        lg = self.logits(X)
        if greedy:
            return np.argmax(lg, axis=1).astype(np.int64)
        if rng is None:
            raise ValueError("sampling needs an rng")
        p = _softmax(lg)
        u = rng.random(len(p))[:, None]
        return np.minimum((np.cumsum(p, axis=1) < u).sum(axis=1), self.n_actions - 1).astype(np.int64)

    def act_env(self, env: S.BatchSim, obs: dict, **kw) -> np.ndarray:
        return self.act(env_features(env, obs), **kw)

    def loss_and_grads(self, X, y):
        """Mean cross-entropy of labels ``y`` and its gradient for every W/b."""
        X = self._check_X(X)
        y = np.asarray(y, dtype=np.int64)
        hs = self._forward(X)
        p = _softmax(hs[-1])
        n = len(X)
        loss = float(-np.mean(np.log(np.maximum(p[np.arange(n), y], 1e-300))))
        d = p.copy()
        d[np.arange(n), y] -= 1.0
        d /= n
        grads = {}
        for i in range(len(self.W) - 1, -1, -1):
            grads[f"W{i}"] = hs[i].T @ d
            grads[f"b{i}"] = d.sum(axis=0)
            if i > 0:
                d = (d @ self.W[i].T) * (hs[i] > 0.0)
        return loss, grads


def _softmax(lg):
    z = lg - lg.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_bc(policy: MLPPolicy, X, y, epochs: int = 10, batch: int = 256, lr: float = 3e-3, seed: int = 0) -> list:
    """Adam on mean cross-entropy, shuffled minibatches from ``seed``. Returns per-epoch mean losses."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] != policy.obs_dim or y.shape != (len(X),) or len(X) == 0:
        raise ValueError(f"bad BC data X {X.shape} y {y.shape}")
    if y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y >= policy.n_actions):
        raise ValueError("labels must be ints in [0, n_actions)")
    X = _sanitize(X)
    y = y.astype(np.int64)
    rng = np.random.default_rng(seed)
    keys = [f"{p}{i}" for i in range(len(policy.W)) for p in "Wb"]
    ref = {f"W{i}": policy.W[i] for i in range(len(policy.W))} | {f"b{i}": policy.b[i] for i in range(len(policy.b))}
    m = {k: np.zeros_like(ref[k]) for k in keys}
    v = {k: np.zeros_like(ref[k]) for k in keys}
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    losses = []
    for _ in range(int(epochs)):
        perm = rng.permutation(len(X))
        tot = 0.0
        for s in range(0, len(X), batch):
            idx = perm[s: s + batch]
            loss, g = policy.loss_and_grads(X[idx], y[idx])
            tot += loss * len(idx)
            t += 1
            for k in keys:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k]
                step = lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)
                arr = policy.W if k[0] == "W" else policy.b
                arr[int(k[1:])] = arr[int(k[1:])] - step
        losses.append(float(tot / len(X)))
    return losses


# --------------------------------------------------------------------------- experts
LJ = np.asarray(S.LONG_JERKS)
TJ = np.asarray(S.LAT_JERKS)


def scripted_controller(obs: dict, dt: float = 0.3, vcap: float = 20.0, alat_max: float = 3.0) -> np.ndarray:
    """Obs-only controller: pure pursuit to the next goal (lane heading / offset when no goal is
    left), speed capped by curvature, jerks picked to move the accelerations toward the targets."""
    e = np.nan_to_num(np.asarray(obs["ego"], dtype=np.float64).reshape(-1, 8), nan=0.0, posinf=1e6, neginf=-1e6)
    g = np.nan_to_num(np.asarray(obs["goals"], dtype=np.float64).reshape(-1, 3, 3)[:, 0], nan=0.0, posinf=1e6, neginf=-1e6)
    m = np.nan_to_num(np.asarray(obs["goal_mask"], dtype=np.float64).reshape(-1, 3)[:, 0], nan=0.0) > 0.5
    v, al, at, _de, lo, th, on, lim = e.T
    with np.errstate(all="ignore"):
        d2 = np.maximum(g[:, 0] ** 2 + g[:, 1] ** 2, 4.0)
        kg = 2.0 * g[:, 1] / d2
        Ld = np.maximum(1.5 * v, 6.0)
        fwd = (np.abs(th) < np.pi / 2) & (on > 0.5)
        kl = np.where(fwd, 2.0 * (-np.sin(th) * Ld - 0.3 * lo) / (Ld * Ld), 0.0)
        k = np.nan_to_num(np.where(m, kg, kl))
        vv = np.maximum(v, 1.0)
        a_lat = np.clip(vv * vv * k, -4.0, 4.0)
        cand = np.clip(at[:, None] + TJ[None, :] * dt, -4.0, 4.0)
        cand = np.where(at[:, None] * cand < 0.0, 0.0, cand)
        it = np.argmin(np.abs(cand - a_lat[:, None]), axis=1)
        vt = np.minimum(np.minimum(np.clip(lim, 0.0, 1e3), vcap), np.sqrt(alat_max / np.maximum(np.abs(k), 1e-4)))
        a_long = np.nan_to_num(np.clip(0.6 * (vt - v), -4.0, 2.0))
        cl = np.clip(al[:, None] + LJ[None, :] * dt, -5.0, 2.5)
        cl = np.where(al[:, None] * cl < 0.0, 0.0, cl)
        il = np.argmin(np.abs(cl - a_long[:, None]), axis=1)
    return (3 * il + it).astype(np.int64)


_SLOT = ("x", "y", "z", "psi", "v", "al", "at", "de", "goals", "n_goals", "gi", "limit", "odo", "odo_stop",
         "tr_half", "sig_on")


class LookaheadExpert:
    """Plans on a private copy of a BatchSim's state (see module docstring)."""

    def __init__(self, road: S.RoadIndex, params: S.SimParams, horizon: int = 6, chunk: int = 64,
                 event_penalty: float = 10.0, progress_w: float = 0.02, prefer_scripted: float = 0.2):
        if int(horizon) < 1 or int(chunk) < 1:
            raise ValueError("horizon and chunk must be >= 1")
        self.road, self.p, self.H, self.chunk = road, params, int(horizon), int(chunk)
        self.event_penalty, self.progress_w = float(event_penalty), float(progress_w)
        self.prefer_scripted = float(prefer_scripted)
        self.lp = dataclasses.replace(params, max_steps=self.H)
        self.la = S.BatchSim(road, self.chunk * N_ACTIONS, self.lp)

    def __call__(self, env: S.BatchSim) -> np.ndarray:
        out = np.full(env.n, ZERO_ACTION, dtype=np.int64)
        live = np.flatnonzero(~env.done)
        if len(live) == 0:
            return out
        A, H, la = N_ACTIONS, self.H, self.la
        base_all = scripted_controller(env.observe(), dt=self.p.dt)
        for s0 in range(0, len(live), self.chunk):
            idx = live[s0: s0 + self.chunk]
            n = len(idx)
            m = n * A
            src = np.repeat(idx, A)
            for a in _SLOT:
                getattr(la, a)[:m] = getattr(env, a)[src]
            fr = np.minimum(env.k[src][:, None] + np.arange(H + 1)[None, :], env.p.max_steps)
            r_ = src[:, None]
            la.tr_pos[:m] = env.tr_pos[r_, fr]
            la.tr_z[:m] = env.tr_z[r_, fr]
            la.tr_cs[:m] = env.tr_cs[r_, fr]
            la.tr_valid[:m] = env.tr_valid[r_, fr]
            la.sig_pos[:m] = env.sig_pos[src]
            la.sig_head[:m] = env.sig_head[src]
            la.sig_state[:m] = env.sig_state[r_, fr]
            la.k[:] = 0
            la.done[:] = True
            la.done[:m] = False
            la._q = None
            odo0 = la.odo.copy()
            acts = np.full(la.n, ZERO_ACTION, dtype=np.int64)
            acts[:m] = np.tile(np.arange(A), n)
            score = np.zeros(la.n)
            bad = np.zeros(la.n, bool)
            obs, r, te, tr, info = la.step(acts)
            score += r
            bad |= info["events"]["offroad"] | info["events"]["collision"]
            for _ in range(H - 1):
                if la.done.all():
                    break
                obs, r, te, tr, info = la.step(scripted_controller(obs, dt=self.p.dt))
                score += r
                bad |= info["events"]["offroad"] | info["events"]["collision"]
            score += self.progress_w * (la.odo - odo0) - self.event_penalty * bad
            sc = score[:m].reshape(n, A)
            sc[np.arange(n), base_all[idx]] += self.prefer_scripted
            out[idx] = np.argmax(sc, axis=1)
        return out


# --------------------------------------------------------------------------- actors + eval
class _Actor:
    def reset(self) -> None:
        pass


class random_actor(_Actor):
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, env, obs):
        return self.rng.integers(0, N_ACTIONS, env.n).astype(np.int64)


class expert_actor(_Actor):
    def __init__(self, road, params, horizon: int = 6, chunk: int = 64):
        self.ex = LookaheadExpert(road, params, horizon=horizon, chunk=chunk)

    def __call__(self, env, obs):
        return self.ex(env)


class policy_actor(_Actor):
    def __init__(self, policy: MLPPolicy):
        self.policy = policy

    def __call__(self, env, obs):
        return self.policy.act_env(env, obs)


def _run(actor, road, scenarios, params, labeler=None, batch: int = 512):
    """Roll the actor over every scenario; optionally record (features, labeler action) per live step."""
    actor.reset()
    stats = {k: [] for k in ("ret", "off", "coll", "goals", "done", "steps", "odo", *S.TERM_NAMES)}
    Xs, ys = [], []
    for s0 in range(0, len(scenarios), batch):
        scs = scenarios[s0: s0 + batch]
        n = len(scs)
        env = S.BatchSim(road, n, params)
        obs = env.reset_all(scs)
        ret, goals, steps = np.zeros(n), np.zeros(n), np.zeros(n)
        off, coll, done = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        terms = {k: np.zeros(n) for k in S.TERM_NAMES}
        while not env.done.all():
            live = ~env.done
            a = actor(env, obs)
            if labeler is not None:
                lab = a if labeler is actor else labeler(env, obs)
                Xs.append(env_features(env, obs)[live])
                ys.append(np.asarray(lab, np.int64)[live])
            obs, r, te, tr, info = env.step(np.asarray(a, np.int64))
            ret += r
            for k in terms:
                terms[k] += info["terms"][k]
            goals += info["goals_reached"]
            steps += live
            off |= info["events"]["offroad"]
            coll |= info["events"]["collision"]
            done |= info["events"]["route_done"]
        for k, v in (("ret", ret), ("off", off), ("coll", coll), ("goals", goals), ("done", done), ("steps", steps),
                     ("odo", env.odo.copy()), *terms.items()):
            stats[k].append(v)
    st = {k: np.concatenate(v) if v else np.zeros(0) for k, v in stats.items()}
    data = (np.concatenate(Xs), np.concatenate(ys)) if Xs else (np.zeros((0, FEAT_DIM)), np.zeros(0, np.int64))
    return st, data


def evaluate(actor, road, scenarios, params) -> dict:
    """Mean metrics over one episode per scenario (all python floats; ``episodes`` an int)."""
    st, _ = _run(actor, road, scenarios, params)
    f = lambda a: float(np.mean(a)) if len(a) else 0.0  # noqa: E731
    return {"episodes": int(len(st["ret"])), "return": f(st["ret"]), "offroad": f(st["off"]),
            "collision": f(st["coll"]), "goals": f(st["goals"]), "route_done": f(st["done"]),
            "steps": f(st["steps"]), "progress_m": f(st["odo"]),
            **{f"r_{k}": f(st[k]) for k in S.TERM_NAMES}}


def train_bc_dagger(road, scenarios, params, seed: int = 0, dagger_iters: int = 3, epochs: int = 20,
                    horizon: int = 6, hidden: tuple = (64, 64), lr: float = 3e-3, batch: int = 256,
                    chunk: int = 64, policy: MLPPolicy | None = None) -> dict:
    """BC on expert rollouts, then ``dagger_iters`` rounds of: learner drives, expert labels, refit
    on the aggregate. Returns {"policy", "log"} (log: one dict of python numbers per round)."""
    ex = expert_actor(road, params, horizon=horizon, chunk=chunk)
    pol = policy if policy is not None else MLPPolicy(hidden=hidden, seed=seed)
    _, (X, y) = _run(ex, road, scenarios, params, labeler=ex)
    log = []
    for it in range(int(dagger_iters) + 1):
        if it > 0:
            _, (Xn, yn) = _run(policy_actor(pol), road, scenarios, params, labeler=ex)
            X, y = np.concatenate([X, Xn]), np.concatenate([y, yn])
        losses = fit_bc(pol, X, y, epochs=epochs, batch=batch, lr=lr, seed=seed * 1000 + it)
        agree = float(np.mean(pol.act(X) == y))
        log.append({"iter": it, "n_samples": int(len(X)), "loss": losses[-1], "train_agree": agree})
    return {"policy": pol, "log": log}


# --------------------------------------------------------------------------- synthetic world
def _curvy_centerline(rng, length: float, ds: float = 5.0, kmax: float = 1.0 / 45.0):
    n = int(length / ds)
    k = np.repeat(rng.uniform(-kmax, kmax, n // 12 + 1), 12)[:n]
    k[:4] = 0.0
    psi = np.cumsum(k * ds)
    x = np.concatenate([[0.0], np.cumsum(ds * np.cos(psi[:-1]))])
    y = np.concatenate([[0.0], np.cumsum(ds * np.sin(psi[:-1]))])
    return x, y, psi


def synthetic_world(seed: int = 0, n_train: int = 24, n_eval: int = 16, max_steps: int = 60,
                    n_roads_train: int = 6, n_roads_eval: int = 3, hw: float = 4.0):
    """Curvy two-way roads (1+1 lanes, 4 m lanes), each 2 km from the next; spawns in the right lane
    at 5-15 m/s with goals every 25 m along it. Eval spawns are on roads the train set never sees."""
    rng = np.random.default_rng(seed)
    roads, lines = [], []
    for r in range(n_roads_train + n_roads_eval):
        x, y, psi = _curvy_centerline(rng, 700.0)
        x = x + 2000.0 * r
        roads.append(S.road_from_centerline(np.stack([x, y, np.zeros_like(x)], 1), hw))
        lines.append((x, y, psi))
    road = S.RoadIndex(roads)
    params = S.SimParams(max_steps=int(max_steps))
    co = params.center_offset

    def spawn(ri):
        x, y, psi = lines[ri]
        i = int(rng.integers(4, len(x) // 2))
        nx, ny = -np.sin(psi), np.cos(psi)                 # left normal
        lx, ly = x - 0.5 * hw * nx, y - 0.5 * hw * ny      # right-lane centre line
        gi = np.arange(i + 5, len(x) - 1, 5)[:12]
        goals = np.stack([lx[gi], ly[gi], np.zeros(len(gi))], 1)
        cx, cy, h = lx[i], ly[i], psi[i]
        return S.Scenario(ego=(cx - co * math.cos(h), cy - co * math.sin(h), 0.0, float(h), float(rng.uniform(5, 15))),
                          goals=goals)

    train = [spawn(int(rng.integers(0, n_roads_train))) for _ in range(n_train)]
    ev = [spawn(n_roads_train + int(rng.integers(0, n_roads_eval))) for _ in range(n_eval)]
    return road, train, ev, params
