"""Numpy PPO (clipped surrogate) fine-tune of the Argus raster policy, warm-started from BC.

* ``ActorCritic``: the BC ``MLPPolicy`` (actor, all its weights copied at construction) plus a separate
  value MLP 38 -> 64 -> 64 -> 1 (no shared trunk, so value gradients never move the actor directly).
* Rollouts: one ``BatchSim`` with one slot per training scenario, all reset together; when every slot
  is done the batch is reset again. The GAE recursion stops at every episode end; the bootstrap uses
  V(next state) only for truncation (time limit), 0 for termination (off-road / collision / route done).
* Update: ``ppo_loss_and_grads`` = clipped policy surrogate - ``ent_coef`` * entropy + ``vf_coef`` * 0.5
  * (V - return)^2, Adam, global gradient-norm clip. Advantages are normalised per batch.
* Optional BC anchor (``bc_coef``): cross-entropy of the actor toward the frozen BC policy's argmax on
  the rollout states, to limit drift away from the warm start.
* Everything is seeded from ``seed`` (action sampling, minibatch order, value init).
Numpy only, CPU only. Nothing here changes sim semantics.
"""
from __future__ import annotations

import copy
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from python.raster import policy as P
from python.raster import sim as S


def _log_softmax(lg: np.ndarray) -> np.ndarray:
    z = lg - lg.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


# --------------------------------------------------------------------------- actor-critic
class ActorCritic:
    def __init__(self, actor: P.MLPPolicy | None = None, value_hidden: tuple = (64, 64), seed: int = 0):
        src = actor if actor is not None else P.MLPPolicy(seed=seed)
        self.actor = copy.deepcopy(src)
        self.value_net = P.MLPPolicy(obs_dim=self.actor.obs_dim, hidden=tuple(value_hidden), n_actions=1, seed=seed)

    # -- forward
    def logits(self, X) -> np.ndarray:
        return self.actor.logits(X)

    def value(self, X) -> np.ndarray:
        return self.value_net.logits(X)[:, 0]

    def act(self, X) -> np.ndarray:
        return self.actor.act(X)

    def sample(self, X, rng: np.random.Generator):
        lg = self.logits(X)
        logp_all = _log_softmax(lg)
        p = np.exp(logp_all)
        u = rng.random(len(p))[:, None]
        a = np.minimum((np.cumsum(p, axis=1) < u).sum(axis=1), lg.shape[1] - 1).astype(np.int64)
        return a, logp_all[np.arange(len(a)), a], self.value(X)

    def logp_value(self, X, a):
        logp_all = _log_softmax(self.logits(X))
        a = np.asarray(a, np.int64)
        return logp_all, logp_all[np.arange(len(a)), a], self.value(X)

    def policy_view(self) -> P.MLPPolicy:
        return self.actor

    # -- parameters
    def _params(self) -> dict:
        d = {}
        for i, (w, b) in enumerate(zip(self.actor.W, self.actor.b)):
            d[f"pW{i}"], d[f"pb{i}"] = w, b
        for i, (w, b) in enumerate(zip(self.value_net.W, self.value_net.b)):
            d[f"vW{i}"], d[f"vb{i}"] = w, b
        return d

    def _meta(self) -> np.ndarray:
        return np.array([self.actor.obs_dim, self.actor.n_actions, len(self.actor.hidden), *self.actor.hidden,
                         len(self.value_net.hidden), *self.value_net.hidden], dtype=np.int64)

    def state_dict(self) -> dict:
        sd = {"meta": self._meta()}
        for k, v in self._params().items():
            sd[k] = v.copy()
        return sd

    def load_state_dict(self, sd: dict) -> None:
        meta = np.asarray(sd.get("meta"))
        if meta.shape != self._meta().shape or not np.array_equal(meta, self._meta()):
            raise ValueError(f"checkpoint meta {meta.tolist()} != actor-critic {self._meta().tolist()}")
        prm = self._params()
        extra = set(sd) - {"meta"} - set(prm)
        if extra or set(prm) - set(sd):
            raise ValueError(f"checkpoint keys mismatch: extra {sorted(extra)} missing {sorted(set(prm) - set(sd))}")
        new = {}
        for k, v in prm.items():
            nv = np.asarray(sd[k], dtype=np.float64)
            if nv.shape != v.shape:
                raise ValueError(f"{k} shape {nv.shape} != {v.shape}")
            if not np.all(np.isfinite(nv)):
                raise ValueError(f"{k} has non-finite weights")
            new[k] = nv.copy()
        for i in range(len(self.actor.W)):
            self.actor.W[i], self.actor.b[i] = new[f"pW{i}"], new[f"pb{i}"]
        for i in range(len(self.value_net.W)):
            self.value_net.W[i], self.value_net.b[i] = new[f"vW{i}"], new[f"vb{i}"]

    def save(self, path) -> None:
        with open(Path(path), "wb") as fh:
            np.savez(fh, **self.state_dict())

    @classmethod
    def from_state_dict(cls, sd: dict) -> "ActorCritic":
        meta = sd.get("meta")
        if meta is None:
            raise ValueError("checkpoint has no valid meta")
        meta = np.asarray(meta)
        if meta.ndim != 1 or meta.dtype.kind not in "iu" or len(meta) < 4:
            raise ValueError("checkpoint has no valid meta")
        m = [int(x) for x in meta]
        na = m[2]
        if na < 0 or 3 + na >= len(m):
            raise ValueError("checkpoint meta malformed")
        ah = tuple(m[3: 3 + na])
        j = 3 + na
        nv = m[j]
        if nv < 0 or j + 1 + nv != len(m):
            raise ValueError("checkpoint meta malformed")
        vh = tuple(m[j + 1:])
        ac = cls(P.MLPPolicy(obs_dim=m[0], n_actions=m[1], hidden=ah, seed=0), value_hidden=vh, seed=0)
        ac.load_state_dict(sd)
        return ac

    @classmethod
    def load(cls, path) -> "ActorCritic":
        try:
            with np.load(Path(path), allow_pickle=False) as z:
                sd = {k: z[k] for k in z.files}
        except (OSError, ValueError, zipfile.BadZipFile, EOFError) as e:
            raise ValueError(f"unreadable checkpoint {path}: {e}") from None
        return cls.from_state_dict(sd)


# --------------------------------------------------------------------------- GAE
def gae(rewards, values, next_values, terminated, ended, gamma: float, lam: float):
    """Generalised advantage estimation over (T, N) arrays.

    ``next_values[t]`` = V(s_{t+1}), the state reached by step t.
    Bootstrap: ``delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V_t``: a terminal event
    (off-road / collision / route done) drops V(next); a truncation (time limit) keeps it.
    Recursion: ``A_t = delta_t + gamma * lam * (1 - ended_t) * A_{t+1}``: any episode end (terminal or
    truncation) stops the carry, because after an auto-reset step t+1 belongs to a new episode.
    Returns (advantages, returns) with returns = advantages + values.
    """
    r = np.asarray(rewards, np.float64)
    v = np.asarray(values, np.float64)
    vn = np.asarray(next_values, np.float64)
    term = np.asarray(terminated, bool)
    end = np.asarray(ended, bool)
    adv = np.zeros_like(r)
    last = np.zeros(r.shape[1:])
    for t in range(r.shape[0] - 1, -1, -1):
        delta = r[t] + gamma * vn[t] * (~term[t]) - v[t]
        last = delta + gamma * lam * (~end[t]) * last
        adv[t] = last
    return adv, adv + v


# --------------------------------------------------------------------------- loss
def _backprop(net: P.MLPPolicy, hs: list, d: np.ndarray, prefix: str, grads: dict) -> None:
    for i in range(len(net.W) - 1, -1, -1):
        grads[f"{prefix}W{i}"] = hs[i].T @ d
        grads[f"{prefix}b{i}"] = d.sum(axis=0)
        if i > 0:
            d = (d @ net.W[i].T) * (hs[i] > 0.0)


def ppo_loss_and_grads(ac: ActorCritic, X, actions, old_logp, adv, returns, clip: float = 0.2,
                       vf_coef: float = 0.5, ent_coef: float = 0.0, bc_coef: float = 0.0, bc_labels=None):
    """Mean PPO loss over the minibatch and its gradient for every actor / value parameter.

    loss = -mean(min(ratio * A, clip(ratio, 1-clip, 1+clip) * A)) - ent_coef * mean(entropy)
           + vf_coef * 0.5 * mean((V - returns)^2) + bc_coef * mean(CE(actor, bc_labels))
    Non-finite inputs (features are sanitised by the policy; adv/returns/old_logp NaN/inf) are mapped to 0.
    """
    X = ac.actor._check_X(X)
    n = len(X)
    a = np.asarray(actions, np.int64)
    fin = lambda z: np.nan_to_num(np.asarray(z, np.float64), nan=0.0, posinf=0.0, neginf=0.0)  # noqa: E731
    old_logp, adv, returns = fin(old_logp), fin(adv), fin(returns)
    hs = ac.actor._forward(X)
    logp_all = _log_softmax(hs[-1])
    p = np.exp(logp_all)
    rows = np.arange(n)
    logp = logp_all[rows, a]
    ratio = np.exp(np.clip(logp - old_logp, -20.0, 20.0))
    unclipped = ratio * adv
    clipped_ratio = np.clip(ratio, 1.0 - clip, 1.0 + clip)
    clipped = clipped_ratio * adv
    use_unclipped = unclipped <= clipped             # min of the two
    surr = np.where(use_unclipped, unclipped, clipped)
    in_clip = (ratio >= 1.0 - clip) & (ratio <= 1.0 + clip)
    d_surr_d_logp = np.where(use_unclipped, ratio * adv, np.where(in_clip, clipped_ratio * adv, 0.0))
    onehot = np.zeros_like(p)
    onehot[rows, a] = 1.0
    # d(-surr)/d logits
    d_logits = -(d_surr_d_logp / n)[:, None] * (onehot - p)
    ent = -(p * logp_all).sum(axis=1)
    if ent_coef != 0.0:
        # d entropy / d logits = -p * (logp + entropy)
        d_logits += (ent_coef / n) * p * (logp_all + ent[:, None])
    loss = float(-np.mean(surr) - ent_coef * np.mean(ent))
    if bc_coef != 0.0 and bc_labels is not None:
        lab = np.asarray(bc_labels, np.int64)
        ce = -logp_all[rows, lab]
        oh_l = np.zeros_like(p)
        oh_l[rows, lab] = 1.0
        d_logits += (bc_coef / n) * (p - oh_l)
        loss += bc_coef * float(np.mean(ce))
    vh = ac.value_net._forward(X)
    v = vh[-1][:, 0]
    err = v - returns
    loss += vf_coef * 0.5 * float(np.mean(err * err))
    d_v = (vf_coef / n) * err
    grads: dict = {}
    _backprop(ac.actor, hs, d_logits, "p", grads)
    _backprop(ac.value_net, vh, d_v[:, None], "v", grads)
    return loss, grads


class _Adam:
    def __init__(self, params: dict, lr: float, max_grad_norm: float):
        self.lr, self.mgn = float(lr), float(max_grad_norm)
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, g: dict) -> float:
        gn = math.sqrt(sum(float(np.sum(x * x)) for x in g.values()))
        scale = 1.0 if (not np.isfinite(gn) or gn <= self.mgn or self.mgn <= 0) else self.mgn / gn
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in params:
            gk = np.nan_to_num(g[k], nan=0.0, posinf=0.0, neginf=0.0) * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            upd = self.lr * (self.m[k] / (1 - b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - b2 ** self.t)) + eps)
            params[k][...] = params[k] - upd
        return gn


def ppo_update(ac: ActorCritic, X, actions, old_logp, adv, returns, epochs: int = 4, batch: int = 256,
               rng: np.random.Generator | None = None, lr: float = 3e-4, clip: float = 0.2, vf_coef: float = 0.5,
               ent_coef: float = 0.0, max_grad_norm: float = 0.5, opt: _Adam | None = None, bc_coef: float = 0.0,
               bc_labels=None, target_kl: float | None = None) -> dict:
    """``epochs`` passes of shuffled minibatches. Stops early when the approximate KL to the rollout
    policy exceeds ``target_kl``. Returns {"loss", "kl", "opt"}."""
    rng = rng if rng is not None else np.random.default_rng(0)
    params = ac._params()
    opt = opt if opt is not None else _Adam(params, lr, max_grad_norm)
    n = len(X)
    adv = np.nan_to_num(np.asarray(adv, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    losses, kl = [], 0.0
    for _ in range(int(epochs)):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            idx = perm[s: s + batch]
            bl = None if bc_labels is None else np.asarray(bc_labels)[idx]
            loss, g = ppo_loss_and_grads(ac, X[idx], np.asarray(actions)[idx], np.asarray(old_logp)[idx], adv[idx],
                                         np.asarray(returns)[idx], clip=clip, vf_coef=vf_coef, ent_coef=ent_coef,
                                         bc_coef=bc_coef, bc_labels=bl)
            opt.step(params, g)
            losses.append(loss)
        _, lp, _ = ac.logp_value(X, actions)
        kl = float(np.mean(np.asarray(old_logp) - lp))
        if target_kl is not None and kl > target_kl:
            break
    return {"loss": float(np.mean(losses)) if losses else 0.0, "kl": kl, "opt": opt}


# --------------------------------------------------------------------------- rollouts + training
def collect_rollout(ac: ActorCritic, env: S.BatchSim, scenarios: list, horizon: int, rng: np.random.Generator,
                    bc_anchor: P.MLPPolicy | None = None, shape_progress_w: float = 0.0,
                    shape_goal_w: float = 0.0) -> dict:
    """Run ``horizon`` steps on every slot. Slots that are done are reset (to their own scenario) only
    when the whole batch is done. Returns arrays (T, N, ...).

    ``R`` is the sim reward (what evaluation and the logged returns use). ``RS`` is the TRAINING reward:
    ``R + shape_progress_w * metres driven this step + shape_goal_w * goals reached this step`` (equal to
    ``R`` when both weights are 0)."""
    T, N = int(horizon), env.n
    F = ac.actor.obs_dim
    X = np.zeros((T, N, F))
    A = np.zeros((T, N), np.int64)
    LP = np.zeros((T, N))
    V = np.zeros((T, N))
    VN = np.zeros((T, N))
    R = np.zeros((T, N))
    RS = np.zeros((T, N))
    TERM = np.zeros((T, N), bool)
    END = np.zeros((T, N), bool)
    BCL = np.zeros((T, N), np.int64) if bc_anchor is not None else None
    obs = env.observe()
    ep_returns = []
    run_ret = np.zeros(N)
    for t in range(T):
        if env.done.all():
            env.reset_all(scenarios)
            obs = env.observe()
        live = ~env.done
        f = P.env_features(env, obs)
        a, lp, v = ac.sample(f, rng)
        if BCL is not None:
            BCL[t] = bc_anchor.act(f)
        X[t], A[t], LP[t], V[t] = f, a, lp, v
        odo0 = env.odo.copy()
        obs, r, term, trunc, info = env.step(a)
        R[t] = r
        RS[t] = r + shape_progress_w * (env.odo - odo0) + shape_goal_w * info["goals_reached"]
        TERM[t] = term
        END[t] = term | trunc
        VN[t] = ac.value(P.env_features(env, obs))
        run_ret += r
        ended = term | trunc                         # sim sets term/trunc only for slots active before the step
        if ended.any():
            ep_returns.extend(run_ret[ended].tolist())
            run_ret[ended] = 0.0
    return {"X": X, "A": A, "LP": LP, "V": V, "VN": VN, "R": R, "RS": RS, "TERM": TERM, "END": END, "BCL": BCL,
            "ep_returns": ep_returns}


def _fit_value(ac: ActorCritic, X, returns, epochs: int, lr: float, seed: int, batch: int = 256) -> None:
    """Regress the value head on returns (used to warm up the critic before PPO moves the actor)."""
    rng = np.random.default_rng(seed)
    net = ac.value_net
    params = {k: v for k, v in ac._params().items() if k[0] == "v"}
    opt = _Adam(params, lr, 0.5)
    n = len(X)
    for _ in range(int(epochs)):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            idx = perm[s: s + batch]
            vh = net._forward(net._check_X(X[idx]))
            err = vh[-1][:, 0] - returns[idx]
            g: dict = {}
            _backprop(net, vh, (err / len(idx))[:, None], "v", g)
            opt.step(params, g)


_ENV_DYN = ("x", "y", "z", "psi", "v", "al", "at", "de", "k", "done", "gi", "odo", "odo_stop")
_CFG_KEYS = ("lr", "horizon", "epochs", "batch", "gamma", "lam", "clip", "vf_coef", "ent_coef", "max_grad_norm",
             "bc_coef", "target_kl", "n_scenarios", "value_hidden", "shape_progress_w", "shape_goal_w")


def _env_state(env: S.BatchSim) -> dict:
    return {a: np.array(getattr(env, a), copy=True) for a in _ENV_DYN}


def _set_env_state(env: S.BatchSim, st: dict) -> None:
    for a in _ENV_DYN:
        cur = getattr(env, a)
        new = np.asarray(st[a])
        if new.shape != cur.shape:
            raise ValueError(f"env state {a} shape {new.shape} != {cur.shape} (different scenario set?)")
        cur[...] = new.astype(cur.dtype, copy=False)
    env._q = None


def _rng_dump(rng: np.random.Generator) -> str:
    return json.dumps(rng.bit_generator.state)


def _rng_load(txt: str) -> np.random.Generator:
    rng = np.random.default_rng(0)
    try:
        rng.bit_generator.state = json.loads(txt)
    except (ValueError, TypeError, KeyError) as e:
        raise ValueError(f"bad rng state: {e}") from None
    return rng


def save_train_state(path, state: dict) -> None:
    """Write a resumable training state (actor-critic, Adam moments, rng stream, env slots, iteration,
    config) as one npz. Small (about 0.2 MB); keep it outside the repo."""
    out = {}
    for k, v in state["ac"].items():
        out[f"ac.{k}"] = np.asarray(v)
    for k, v in state["opt"]["m"].items():
        out[f"optm.{k}"] = np.asarray(v)
    for k, v in state["opt"]["v"].items():
        out[f"optv.{k}"] = np.asarray(v)
    out["opt_t"] = np.array(int(state["opt"]["t"]), np.int64)
    out["rng"] = np.array(state["rng"])
    out["iter"] = np.array(int(state["iter"]), np.int64)
    out["config"] = np.array(json.dumps(state["config"], sort_keys=True))
    for k, v in state["env"].items():
        out[f"env.{k}"] = np.asarray(v)
    if state.get("anchor") is not None:
        for k, v in state["anchor"].items():
            out[f"anchor.{k}"] = np.asarray(v)
    with open(Path(path), "wb") as fh:
        np.savez(fh, **out)


def load_train_state(path) -> dict:
    """Read and validate a state written by ``save_train_state`` (ValueError on anything off)."""
    try:
        with np.load(Path(path), allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as e:
        raise ValueError(f"unreadable train state {path}: {e}") from None
    groups = {"ac": {}, "optm": {}, "optv": {}, "env": {}, "anchor": {}}
    rest = {}
    for k, v in raw.items():
        pre, _, name = k.partition(".")
        if name and pre in groups:
            groups[pre][name] = v
        else:
            rest[k] = v
    if set(rest) != {"opt_t", "rng", "iter", "config"}:
        raise ValueError(f"train state keys mismatch: {sorted(rest)}")
    try:
        it, ot = int(rest["iter"]), int(rest["opt_t"])
        cfg = json.loads(str(rest["config"]))
        rng_txt = str(rest["rng"])
    except (ValueError, TypeError) as e:
        raise ValueError(f"bad train state scalars: {e}") from None
    if it < 0 or ot < 0:
        raise ValueError("negative iteration / optimizer step in train state")
    if not isinstance(cfg, dict) or set(cfg) != set(_CFG_KEYS):
        raise ValueError("train state config malformed")
    _rng_load(rng_txt)                                   # validates
    ac = ActorCritic.from_state_dict(groups["ac"])       # validates shapes + finiteness
    prm = ac._params()
    for g in ("optm", "optv"):
        if set(groups[g]) != set(prm):
            raise ValueError(f"train state {g} keys mismatch")
        for k, v in groups[g].items():
            if v.shape != prm[k].shape or not np.all(np.isfinite(v)):
                raise ValueError(f"train state {g}.{k} bad shape or non-finite")
    if set(groups["env"]) != set(_ENV_DYN):
        raise ValueError("train state env keys mismatch")
    n = groups["env"]["x"].shape
    for a, v in groups["env"].items():
        if v.shape != n:
            raise ValueError(f"train state env.{a} shape mismatch")
        if a != "odo_stop" and v.dtype.kind == "f" and not np.all(np.isfinite(v)):
            raise ValueError(f"train state env.{a} non-finite")
    anchor = None
    if groups["anchor"]:
        anchor = groups["anchor"]
        P.MLPPolicy(obs_dim=ac.actor.obs_dim, hidden=ac.actor.hidden, n_actions=ac.actor.n_actions).load_state_dict(anchor)
    return {"ac": ac.state_dict(), "opt": {"m": groups["optm"], "v": groups["optv"], "t": ot}, "rng": rng_txt,
            "env": groups["env"], "iter": it, "config": cfg, "anchor": anchor}


def train_ppo(road, scenarios, params, init_policy: P.MLPPolicy | None = None, seed: int = 0, iters: int = 50,
              horizon: int = 32, epochs: int = 4, batch: int = 1024, lr: float = 3e-4, gamma: float = 0.99,
              lam: float = 0.95, clip: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.0,
              max_grad_norm: float = 0.5, value_hidden: tuple = (64, 64), value_warmup: int = 0,
              bc_coef: float = 0.0, target_kl: float | None = None, callback=None, resume: dict | None = None,
              shape_progress_w: float = 0.0, shape_goal_w: float = 0.0) -> dict:
    """PPO fine-tune from ``init_policy`` (BC), for ``iters`` more iterations.

    Returns {"ac", "log", "state"}: ``state`` (see ``save_train_state``) resumes the run exactly where it
    stopped: ``train_ppo(..., resume=state, iters=k)`` after ``n`` iterations is bit-identical to
    ``n + k`` continuous iterations. On resume the actor-critic, Adam moments, rng stream and env slots come
    from ``state`` (``init_policy`` / ``seed`` / ``value_warmup`` are ignored) and every hyper-parameter must
    equal the saved config. ``callback(it, ac, row)`` runs after every iteration (``it`` counts from the
    start of the whole run). ``shape_progress_w`` / ``shape_goal_w`` add a TRAINING-only reward term (per
    metre driven, per goal reached) to the advantages; the logged ``mean_return`` and every evaluation keep
    using the unshaped sim reward."""
    if len(scenarios) == 0:
        raise ValueError("no training scenarios")
    cfg = {"lr": float(lr), "horizon": int(horizon), "epochs": int(epochs), "batch": int(batch),
           "gamma": float(gamma), "lam": float(lam), "clip": float(clip), "vf_coef": float(vf_coef),
           "ent_coef": float(ent_coef), "max_grad_norm": float(max_grad_norm), "bc_coef": float(bc_coef),
           "target_kl": None if target_kl is None else float(target_kl), "n_scenarios": len(scenarios),
           "value_hidden": [int(h) for h in value_hidden], "shape_progress_w": float(shape_progress_w),
           "shape_goal_w": float(shape_goal_w)}
    env = S.BatchSim(road, len(scenarios), params)
    env.reset_all(scenarios)
    opt = None
    it0 = 0
    if resume is None:
        rng = np.random.default_rng(seed)
        ac = ActorCritic(init_policy, value_hidden=value_hidden, seed=seed)
        anchor = copy.deepcopy(init_policy) if (bc_coef != 0.0 and init_policy is not None) else None
    else:
        if resume["config"] != cfg:
            diff = {k: (resume["config"].get(k), cfg[k]) for k in cfg if resume["config"].get(k) != cfg[k]}
            raise ValueError(f"resume config differs from the saved config (saved, now): {diff}")
        rng = _rng_load(resume["rng"])
        ac = ActorCritic.from_state_dict(resume["ac"])
        anchor = None
        if resume.get("anchor") is not None:
            anchor = P.MLPPolicy(obs_dim=ac.actor.obs_dim, hidden=ac.actor.hidden, n_actions=ac.actor.n_actions)
            anchor.load_state_dict(resume["anchor"])
        _set_env_state(env, resume["env"])
        opt = _Adam(ac._params(), lr, max_grad_norm)
        for k in opt.m:
            opt.m[k] = np.array(resume["opt"]["m"][k], dtype=np.float64, copy=True)
            opt.v[k] = np.array(resume["opt"]["v"][k], dtype=np.float64, copy=True)
        opt.t = int(resume["opt"]["t"])
        it0 = int(resume["iter"])
        value_warmup = 0
    log = []
    for it in range(int(iters) + int(value_warmup > 0)):
        warm = it < int(value_warmup > 0)
        ro = collect_rollout(ac, env, scenarios, horizon, rng, bc_anchor=anchor,
                             shape_progress_w=shape_progress_w, shape_goal_w=shape_goal_w)
        adv, ret = gae(ro["RS"], ro["V"], ro["VN"], ro["TERM"], ro["END"], gamma, lam)
        T, N = ro["R"].shape
        Xf = ro["X"].reshape(T * N, -1)
        row = {"iter": it0 + it, "episodes": len(ro["ep_returns"]),
               "mean_return": float(np.mean(ro["ep_returns"])) if ro["ep_returns"] else float("nan")}
        if warm:
            _fit_value(ac, Xf, ret.reshape(-1), value_warmup, lr, seed)
            row["value_warmup"] = True
        else:
            res = ppo_update(ac, Xf, ro["A"].reshape(-1), ro["LP"].reshape(-1), adv.reshape(-1), ret.reshape(-1),
                             epochs=epochs, batch=batch, rng=rng, lr=lr, clip=clip, vf_coef=vf_coef,
                             ent_coef=ent_coef, max_grad_norm=max_grad_norm, opt=opt, bc_coef=bc_coef,
                             bc_labels=None if ro["BCL"] is None else ro["BCL"].reshape(-1), target_kl=target_kl)
            opt = res["opt"]
            row.update({"loss": res["loss"], "kl": res["kl"]})
        log.append(row)
        if callback is not None and not warm:
            callback(it0 + it, ac, row)
    n_done = it0 + int(iters)
    if opt is None:                                      # iters == 0 on a fresh run: nothing learned yet
        opt = _Adam(ac._params(), lr, max_grad_norm)
    state = {"ac": ac.state_dict(), "opt": {"m": {k: v.copy() for k, v in opt.m.items()},
                                            "v": {k: v.copy() for k, v in opt.v.items()}, "t": int(opt.t)},
             "rng": _rng_dump(rng), "env": _env_state(env), "iter": n_done, "config": cfg,
             "anchor": None if anchor is None else anchor.state_dict()}
    return {"ac": ac, "log": log, "state": state}
