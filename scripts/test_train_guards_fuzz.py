#!/usr/bin/env python3
"""Training-guard fuzz + property tests for python/train/scene_net.py and python/train/train_scene.py.

BREAKER method (swarm-4): invariants first, then Hypothesis (when installed), a seeded
deterministic fuzz (always) and extreme-value probes; every fixed bug is pinned.

Fixed bugs pinned here (from /workspace/shared-cache/model_size_and_hparam_sweep.md):
  B2  scene_net._ctl_loss: a valid ctl target that is NaN made the loss and grads NaN;
      +-inf targets made the loss inf. Non-finite valid targets are now masked like _plan_loss.
  B4  train_scene --clip <= 0: negative clip reversed the update, 0 froze it. Now refused,
      together with NaN / +-inf / 10**400 / non-numeric clip.
  B5  scene_net.scene_loss(plan_weight=): negative / NaN / -inf silently dropped the plan
      term, +inf made the total inf, 10**400 raised OverflowError. Now ValueError.
  B6  SceneNet forward / forward_batch / forward_window: NaN dt or NaN/inf pixels gave NaN
      outputs; +-inf and negative dt were accepted. Now ValueError.
  B7  SceneNet(scale=): 1.5 / +inf silently became 1.0; 0 / negative gave a 1xN canvas;
      -inf / 10**400 raised OverflowError. Now ValueError unless 0 < scale <= 1.

Runs without pytest (plain functions + __main__), ASCII-only output.
"""
from __future__ import annotations

import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

try:
    import resource  # POSIX only (absent on Windows)
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]


def _peak_rss_gb() -> float:
    """Peak resident set size of this process in GB (POSIX, macOS, Windows)."""
    if resource is not None:
        ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return ru / float(1024 ** 3) if sys.platform == "darwin" else ru / float(1024 * 1024)
    if sys.platform == "win32":  # pragma: no cover - Windows
        import ctypes

        DWORD = ctypes.c_uint32
        SIZE_T = ctypes.c_size_t

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", DWORD),
                ("PageFaultCount", DWORD),
                ("PeakWorkingSetSize", SIZE_T),
                ("WorkingSetSize", SIZE_T),
                ("QuotaPeakPagedPoolUsage", SIZE_T),
                ("QuotaPagedPoolUsage", SIZE_T),
                ("QuotaPeakNonPagedPoolUsage", SIZE_T),
                ("QuotaNonPagedPoolUsage", SIZE_T),
                ("PagefileUsage", SIZE_T),
                ("PeakPagefileUsage", SIZE_T),
            ]

        assert ctypes.sizeof(_PMC) == 72, ctypes.sizeof(_PMC)
        assert _PMC.PeakWorkingSetSize.offset == 8
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / float(1024 ** 3)
    import psutil  # type: ignore[import-not-found]

    return float(psutil.Process().memory_info().rss) / float(1024 ** 3)


ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    _HAS_HYPOTHESIS = True
except ImportError:  # seeded deterministic fuzz below still runs every property
    _HAS_HYPOTHESIS = False

import torch  # noqa: E402

from python.train import scene_net as SN  # noqa: E402
from python.train import train_scene as TS  # noqa: E402

torch.set_num_threads(2)
warnings.filterwarnings("ignore", category=UserWarning)

RSS_BUDGET_GB = 12.0
TIME_BUDGET_S = 600.0
NAN, INF = float("nan"), float("inf")
BIG = 10 ** 400
SEED = 20261222

PASSED: list[str] = []
_NETS: dict[tuple[Any, ...], Any] = {}


def ok(name: str, detail: str = "") -> None:
    PASSED.append(name)
    print("PASS " + name + ((": " + detail) if detail else ""), flush=True)


def _hyp(fn: Any) -> None:
    if not _HAS_HYPOTHESIS:
        if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
            raise AssertionError("FAIL " + fn.__name__ + ": hypothesis missing under CI (requirements.txt pins it)")
        skip_check(fn.__name__, "hypothesis not installed (seeded deterministic fuzz still ran)")
        return
    fn()


def _net(ctl: bool = True, plan: bool = True) -> Any:
    key = (ctl, plan)
    if key not in _NETS:
        torch.manual_seed(0)
        _NETS[key] = SN.SceneNet(cams=("main",), scale=0.25, ctl=ctl, plan_head=plan).eval()
    return _NETS[key]


def _raises(fn: Any, *args: Any, types: tuple[type, ...] = (ValueError,), **kw: Any) -> BaseException | None:
    try:
        fn(*args, **kw)
    except types as exc:
        return exc
    except BaseException as exc:  # wrong error class
        raise AssertionError("unexpected %s: %s" % (type(exc).__name__, str(exc)[:160]))
    return None


def _img(net: Any, batch: int = 1) -> Any:
    g = torch.Generator().manual_seed(7 + batch)
    return torch.rand(batch, net.canvas_h, net.canvas_w, 3, generator=g)


def _plan_target(net: Any) -> dict[str, Any]:
    k = int(getattr(SN, "PLAN_STEPS", 33))
    g = torch.Generator().manual_seed(3)
    return {
        "plan_traj": torch.rand(k, 4, generator=g) * 5.0,
        "plan_mask": torch.ones(k),
        "plan_action": torch.rand(2, generator=g),
        "plan_action_valid": torch.ones(2),
    }


def _pred(net: Any) -> Any:
    with torch.no_grad():
        p, _ = net.forward_batch(_img(net), 0.1, net.initial_state())
    return p


# ------------------------------------------------------------------ B2 ctl loss
def _ctl_case(goal_vals: Any, valid_vals: Any, kind: str = "huber") -> tuple[Any, Any, Any, Any]:
    pred = torch.linspace(-1.0, 1.0, goal_vals.numel()).reshape(goal_vals.shape).clone().requires_grad_(True)
    loss = SN._ctl_loss(pred, goal_vals, valid_vals, kind)
    loss.backward()
    return pred, loss, pred.grad, goal_vals


def b2_ctl_loss_nonfinite_valid_target() -> None:
    base_goal = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 10.0
    valid = torch.ones(2, 3, 4)
    _, ref, ref_g, _ = _ctl_case(base_goal, valid)
    for bad in (NAN, INF, -INF):
        for kind in ("huber", "l1"):
            goal = base_goal.clone()
            goal[0, 1, 2] = bad
            pred, loss, grad, _ = _ctl_case(goal, valid, kind)
            assert bool(torch.isfinite(loss)), ("B2 loss not finite for valid goal", bad, kind, float(loss))
            assert bool(torch.isfinite(grad).all()), ("B2 grad not finite for valid goal", bad, kind)
            # equals the same input with that slot masked out
            vm = valid.clone()
            vm[0, 1, 2] = 0.0
            gm = base_goal.clone()
            _, loss_m, grad_m, _ = _ctl_case(gm, vm, kind)
            assert torch.equal(loss.detach(), loss_m.detach()), (bad, kind, float(loss), float(loss_m))
            assert torch.equal(grad, grad_m), (bad, kind)
            assert float(grad[0, 1, 2]) == 0.0
    # every valid target non-finite -> 0 with zero grad
    for bad in (NAN, INF, -INF):
        pred, loss, grad, _ = _ctl_case(torch.full((2, 3, 4), bad), valid)
        assert float(loss.detach()) == 0.0 and bool((grad == 0).all()), bad
    # masked non-finite targets stay ignored (unchanged behaviour)
    goal = base_goal.clone()
    goal[1, 0, 0] = NAN
    vm = valid.clone()
    vm[1, 0, 0] = 0.0
    _, loss, grad, _ = _ctl_case(goal, vm)
    _, loss_m, grad_m, _ = _ctl_case(base_goal, vm)
    assert torch.equal(loss.detach(), loss_m.detach()) and torch.equal(grad, grad_m)
    # finite inputs unchanged: masked mean smooth-L1 reference
    pred = torch.zeros(2, 3, 4)
    on = valid > 0.5
    per = torch.nn.functional.smooth_l1_loss(pred, base_goal, reduction="none", beta=SN.CTL_BETA)
    chan = per.sum(dim=(0, 2))
    cnt = on.sum(dim=(0, 2))
    want = (chan / cnt.clamp(min=1)).sum()
    assert torch.equal(SN._ctl_loss(pred, base_goal, valid).detach(), want.detach())
    # 2-D (3, K) layout too
    g2 = base_goal[0].clone()
    g2[0, 0] = NAN
    assert bool(torch.isfinite(SN._ctl_loss(torch.zeros(3, 4), g2, torch.ones(3, 4))))
    # all masked -> 0
    assert float(SN._ctl_loss(torch.zeros(2, 3, 4), base_goal, torch.zeros(2, 3, 4))) == 0.0
    # bad kind still rejected
    assert _raises(SN._ctl_loss, pred, base_goal, valid, "bogus") is not None
    ok("b2_ctl_loss_nonfinite_valid_target")


# ------------------------------------------------------------------ B4 --clip
BAD_CLIP = [0.0, -0.0, -1.0, -1e-12, NAN, INF, -INF, BIG, -BIG, "x", None, [1.0]]
GOOD_CLIP = [1.0, 0.5, 1e-12, 10.0, 1e300]


def _clip_refused_by_train_directory(c: Any) -> bool:
    try:
        TS.train_directory(ROOT / "does-not-exist-train-guards", epochs=1, lr=1e-3, capability=None,
                           export_path=None, clip=c)
    except (ValueError, SystemExit) as exc:
        return "clip" in str(exc)
    except Exception:
        return False
    return False


def b4_clip_must_be_positive_finite() -> None:
    for c in BAD_CLIP:
        assert _clip_refused_by_train_directory(c), ("B4 train_directory accepted clip", repr(c))
        w = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        (w * 1.0).sum().backward()
        before = w.grad.clone()
        exc = _raises(TS._backward_and_maybe_step, torch.nn.Linear(1, 1), None, None,
                      (w * 0.0).sum(), clip=c, do_step=False, types=(ValueError, SystemExit))
        assert exc is not None and "clip" in str(exc), ("B4 backward step accepted clip", repr(c))
        assert torch.equal(w.grad, before)
    for c in GOOD_CLIP:
        assert TS._check_grad_clip(c) == float(c), c
    assert TS._check_grad_clip(1) == 1.0
    # positive clip still clips exactly as torch does (accumulation path keeps the grads)
    w = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    loss = (w * torch.tensor([1.0, 2.0])).sum()
    TS._backward_and_maybe_step(_W(w), None, None, loss, clip=1.0, do_step=False)
    torch.nn.utils.clip_grad_norm_([w], 1.0)
    assert torch.allclose(w.grad, torch.tensor([1.0, 2.0]) / math.sqrt(5.0)), w.grad
    w2 = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    TS._backward_and_maybe_step(_W(w2), torch.optim.SGD([w2], lr=0.1), None,
                                (w2 * torch.tensor([1.0, 2.0])).sum(), clip=1.0, do_step=True)
    step = torch.tensor([3.0, 4.0]) - w2.detach()
    assert torch.allclose(step, 0.1 * torch.tensor([1.0, 2.0]) / math.sqrt(5.0)), step
    # parser still accepts the flag as a float (validation happens before training)
    assert TS.build_parser().parse_args(["--clip", "0.5"]).clip == 0.5
    ok("b4_clip_must_be_positive_finite")


class _W(torch.nn.Module):
    def __init__(self, p: Any) -> None:
        super().__init__()
        self.p = p

    def parameters(self, recurse: bool = True) -> Any:  # type: ignore[override]
        return iter([self.p])


# ------------------------------------------------------------------ B5 plan_weight
BAD_PW = [-1.0, -1e-12, NAN, INF, -INF, BIG, -BIG, None, "x", [1.0]]


def b5_plan_weight_validation() -> None:
    net = _net()
    pred = _pred(net)
    tgt = _plan_target(net)
    base = SN.scene_loss(pred, tgt, ())
    assert float(base["plan"]) > 0.0
    zero = SN.scene_loss(pred, tgt, (), plan_weight=0.0)
    for w in BAD_PW:
        exc = _raises(SN.scene_loss, pred, tgt, (), plan_weight=w)
        assert exc is not None and "plan_weight" in str(exc), ("B5 accepted plan_weight", repr(w))
    # no plan head: still a bad hyperparameter, still refused
    net2 = _net(ctl=False, plan=False)
    pred2 = _pred(net2)
    for w in (-1.0, NAN):
        assert _raises(SN.scene_loss, pred2, {}, (), plan_weight=w) is not None, w
    # good weights unchanged
    assert torch.equal(SN.scene_loss(pred, tgt, (), plan_weight=1.0)["total"], base["total"])
    assert float(zero["plan"]) == 0.0
    assert torch.equal(SN.scene_loss(pred, tgt, (), plan_weight=-0.0)["total"], zero["total"])
    two = SN.scene_loss(pred, tgt, (), plan_weight=2.0)
    assert torch.allclose(two["total"], zero["total"] + 2.0 * base["plan"])
    ok("b5_plan_weight_validation")


# ------------------------------------------------------------------ B6 dt / input
def win_dummy(net: Any) -> Any:
    return _img(net).unsqueeze(1).repeat(1, 2, 1, 1, 1)


def _outputs_finite(p: Any) -> bool:
    for name in ("plan_traj", "plan_action", "ctl_steer", "ctl_throttle", "ctl_brake", "lane_valid"):
        v = getattr(p, name, None)
        if v is not None and not bool(torch.isfinite(v).all()):
            return False
    return True


def _state_finite(s: Any) -> bool:
    return all(bool(torch.isfinite(getattr(s, k)).all()) for k in ("h", "tokens", "mask"))


BAD_DT = [NAN, INF, -INF, -5.0, -1e-12, BIG, -BIG]
GOOD_DT = [0.0, -0.0, 0.1, 2.5, None]


def b6_dt_and_input_guards() -> None:
    net = _net()
    img = _img(net)
    st = net.initial_state()
    with torch.no_grad():
        for dt in BAD_DT:
            for call in (net.forward_batch, net.forward):
                x = img if call is net.forward_batch else img[0]
                s = st if call is net.forward_batch else net.initial_state()
                exc = _raises(call, x, dt, s)
                assert exc is not None and "dt" in str(exc), ("B6 accepted dt", repr(dt), call.__name__)
        for dt in GOOD_DT:
            p, s2 = net.forward_batch(img, dt, st)
            assert _outputs_finite(p) and _state_finite(s2), dt
        # dt=None means 0.0 (unchanged)
        pa, sa = net.forward_batch(img, None, st)
        pb, sb = net.forward_batch(img, 0.0, st)
        assert torch.equal(pa.plan_traj, pb.plan_traj) and torch.equal(sa.h, sb.h)
        pc, _ = net.forward_batch(img, 1.0, st)
        assert not torch.equal(pa.plan_traj, pc.plan_traj), "dt None must not mean 1.0"
        # unconvertible dt -> ValueError (not TypeError / OverflowError)
        for dt in ("x", BIG, -BIG, [BIG], ["x"], [None], object()):
            exc = _raises(net.forward_batch, img, dt, st)
            assert exc is not None, ("B6 unconvertible dt accepted", repr(dt))
            assert "dt must be" in str(exc), ("unconvertible dt must report the dt guard", repr(dt), str(exc))
        # mixed batch: one bad dt among good ones is refused
        img2 = _img(net, 2)
        st2 = net.initial_state(batch=2)
        for dt in ([0.1, -1.0], [NAN, 0.1], torch.tensor([0.1, INF]), [0.1, -0.5]):
            assert _raises(net.forward_batch, img2, dt, st2) is not None, ("B6 mixed dt accepted", dt)
        p, _ = net.forward_batch(img2, [0.1, 0.2], st2)
        assert _outputs_finite(p)
        for dts in ([[BIG, 0.1]], [["x", 0.1]], "abc", object(), {"a": 1}, [1j]):
            exc = _raises(net.forward_window, win_dummy(net), dts, st)
            assert exc is not None and "dt must be" in str(exc), (dts, exc)
        # tensor / list dt
        for dt in (torch.tensor([NAN]), torch.tensor([-1.0]), [INF], torch.tensor([0.1])):
            bad = not (torch.is_tensor(dt) and bool((dt == 0.1).all()))
            if bad:
                assert _raises(net.forward_batch, img, dt, st) is not None, dt
            else:
                net.forward_batch(img, dt, st)
        # length mismatch keeps its own error
        exc = _raises(net.forward_batch, img, [0.1, 0.2], st)
        assert exc is not None and "match" in str(exc)
        # non-finite pixels
        for bad in (NAN, INF, -INF):
            x = img.clone()
            x[0, 3, 4, 1] = bad
            for call in (net.forward_batch, net.forward):
                xx = x if call is net.forward_batch else x[0]
                assert _raises(call, xx, 0.1, st) is not None, ("B6 accepted pixel", bad, call.__name__)
        # uint8 strips are always finite
        u8 = (img * 255).to(torch.uint8)
        p, _ = net.forward_batch(u8, 0.1, st)
        assert _outputs_finite(p)
        # numpy strips
        assert _raises(net.forward_batch, img.numpy() * np.float32(NAN), 0.1, st) is not None
        # windows
        win = img.unsqueeze(1).repeat(1, 3, 1, 1, 1)
        for dts in ([[0.1, NAN, 0.1]], [[0.1, 0.1, -0.5]], [[INF, 0.1, 0.1]], torch.tensor([[0.1, -INF, 0.1]])):
            exc = _raises(net.forward_window, win, dts, st)
            assert exc is not None and "dt" in str(exc), ("B6 window accepted dts", dts)
        x = win.clone()
        x[0, 2, 1, 1, 0] = NAN
        assert _raises(net.forward_window, x, [[0.1, 0.1, 0.1]], st) is not None
        p, e1, e2 = net.forward_window(win, [[0.0, 0.1, 0.2]], st)
        assert _outputs_finite(p) and _state_finite(e1)
        # ONNX wrapper goes through forward
        wrap = SN._OnnxScene(net)
        s = net.initial_state()
        assert _raises(wrap, img, torch.tensor([NAN]), s.h, s.tokens, s.mask) is not None
    ok("b6_dt_and_input_guards")


# ------------------------------------------------------------------ B7 scale
BAD_SCALE = [1.5, 1.0001, 0.0, -0.0, -0.5, NAN, INF, -INF, BIG, -BIG, None, "x"]
GOOD_SCALE = [1.0, 0.999, 0.998, 0.5, 0.25, 1e-3, "0.5", True]


def b7_scale_validation() -> None:
    for s in BAD_SCALE:
        exc = _raises(SN.SceneNet, cams=("main",), scale=s)
        assert exc is not None and "scale" in str(exc), ("B7 accepted scale", repr(s))
    for s in GOOD_SCALE:
        net = SN.SceneNet(cams=("main",), scale=s)
        want = 1.0 if float(s) >= 0.999 else float(s)
        assert net.scale == want, (s, net.scale)
        assert net.canvas_h >= 1 and net.canvas_w >= 1
    n = SN.SceneNet(cams=("main",), scale=0.998)
    assert (n.canvas_h, n.canvas_w) == (192, 255)
    ok("b7_scale_validation")


# ------------------------------------------------------------------ seeded fuzz (always on)
def seeded_fuzz() -> None:
    rng = random.Random(SEED)
    # B2
    for _ in range(60):
        shape = (rng.randint(1, 3), 3, rng.randint(1, 5))
        goal = torch.tensor([rng.uniform(-3, 3) for _ in range(math.prod(shape))]).reshape(shape)
        valid = torch.tensor([float(rng.random() > 0.3) for _ in range(math.prod(shape))]).reshape(shape)
        clean = goal.clone()
        dirty = goal.clone()
        vmask = valid.clone()
        for i in range(goal.numel()):
            if rng.random() < 0.25:
                dirty.view(-1)[i] = rng.choice([NAN, INF, -INF])
                if valid.view(-1)[i] > 0.5:
                    vmask.view(-1)[i] = 0.0
                else:
                    clean.view(-1)[i] = dirty.view(-1)[i]
        kind = rng.choice(["huber", "l1"])
        p1 = torch.randn(shape, requires_grad=True)
        p2 = torch.randn(shape)
        p2 = p1.detach().clone().requires_grad_(True)
        l1 = SN._ctl_loss(p1, dirty, valid, kind)
        l2 = SN._ctl_loss(p2, clean, vmask, kind)
        assert torch.equal(l1.detach(), l2.detach()), (shape, kind)
        if p1.requires_grad:
            l1.backward()
            l2.backward()
            assert bool(torch.isfinite(p1.grad).all()) and torch.equal(p1.grad, p2.grad)
    # B5 / B7 / B4 scalar guards
    net = _net()
    pred = _pred(net)
    tgt = _plan_target(net)
    for _ in range(80):
        w = rng.choice([rng.uniform(-5, 5), rng.uniform(0, 5), NAN, INF, -INF, 0.0])
        good = math.isfinite(w) and w >= 0.0
        if good:
            SN.scene_loss(pred, tgt, (), plan_weight=w)
        else:
            assert _raises(SN.scene_loss, pred, tgt, (), plan_weight=w) is not None, w
        s = rng.choice([rng.uniform(-1, 2), rng.uniform(0.01, 1.0), NAN, INF, 0.0])
        if math.isfinite(s) and 0.0 < s <= 1.0:
            SN.SceneNet(cams=("main",), scale=s)
        else:
            assert _raises(SN.SceneNet, cams=("main",), scale=s) is not None, s
        c = rng.choice([rng.uniform(-2, 2), rng.uniform(0.01, 2), NAN, INF, 0.0])
        if math.isfinite(c) and c > 0.0:
            assert TS._check_grad_clip(c) == c
        else:
            assert _raises(TS._check_grad_clip, c, types=(ValueError, SystemExit)) is not None, c
    # B6 dt
    img = _img(net)
    st = net.initial_state()
    with torch.no_grad():
        for _ in range(40):
            dt = rng.choice([rng.uniform(-2, 2), rng.uniform(0, 2), NAN, INF, -INF])
            if math.isfinite(dt) and dt >= 0.0:
                p, s2 = net.forward_batch(img, dt, st)
                assert _outputs_finite(p) and _state_finite(s2)
            else:
                assert _raises(net.forward_batch, img, dt, st) is not None, dt
    ok("seeded_fuzz", "60 ctl + 80 scalar + 40 dt cases")


# ------------------------------------------------------------------ Hypothesis
def hypothesis_properties() -> None:
    finite = st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False)
    nonfinite = st.sampled_from([NAN, INF, -INF])

    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(vals=st.lists(finite, min_size=12, max_size=12), flags=st.lists(st.booleans(), min_size=12, max_size=12),
           idx=st.integers(min_value=0, max_value=11), bad=nonfinite, kind=st.sampled_from(["huber", "l1"]))
    def ctl(vals: list[float], flags: list[bool], idx: int, bad: float, kind: str) -> None:
        goal = torch.tensor(vals, dtype=torch.float32).reshape(1, 3, 4)
        valid = torch.tensor([1.0 if f else 0.0 for f in flags]).reshape(1, 3, 4)
        dirty = goal.clone()
        dirty.view(-1)[idx] = bad
        masked = valid.clone()
        masked.view(-1)[idx] = 0.0
        pred = torch.zeros(1, 3, 4)
        a = SN._ctl_loss(pred, dirty, valid, kind)
        b = SN._ctl_loss(pred, goal, masked, kind)
        assert bool(torch.isfinite(a)) and torch.equal(a.detach(), b.detach())

    @settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(w=st.one_of(st.floats(), st.integers(min_value=-BIG, max_value=BIG)))
    def plan_weight(w: Any) -> None:
        net = _net()
        pred = _pred(net)
        tgt = _plan_target(net)
        try:
            fw = float(w)
        except OverflowError:
            fw = INF
        if math.isfinite(fw) and fw >= 0.0:
            out = SN.scene_loss(pred, tgt, (), plan_weight=w)
            # a finite weight so large that weight * plan overflows FP32 gives inf, as on main
            assert bool(torch.isfinite(out["total"])) or abs(fw) > 1e30, fw
        else:
            assert _raises(SN.scene_loss, pred, tgt, (), plan_weight=w) is not None, w

    @settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(s=st.one_of(st.floats(), st.integers(min_value=-BIG, max_value=BIG)))
    def scale(s: Any) -> None:
        try:
            fs = float(s)
        except OverflowError:
            fs = INF
        if math.isfinite(fs) and 0.0 < fs <= 1.0:
            SN.SceneNet(cams=("main",), scale=s)
        else:
            assert _raises(SN.SceneNet, cams=("main",), scale=s) is not None, s

    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(dt=st.floats(), px=st.one_of(st.none(), nonfinite))
    def forward(dt: float, px: Any) -> None:
        net = _net()
        img = _img(net)
        if px is not None:
            img[0, 1, 1, 0] = px
        # dt is stored as float32: a finite double above the float32 range becomes inf and is refused
        dt32 = float(np.float32(dt)) if abs(dt) <= 3.4028234663852886e38 else dt
        good = px is None and math.isfinite(dt32) and 0.0 <= dt32 <= 3.4028234663852886e38
        with torch.no_grad():
            if good:
                p, s2 = net.forward_batch(img, dt, net.initial_state())
                assert _outputs_finite(p) and _state_finite(s2)
            else:
                assert _raises(net.forward_batch, img, dt, net.initial_state()) is not None, (dt, px)

    ctl()
    plan_weight()
    scale()
    forward()
    ok("hypothesis_properties", "60+80+80+60 examples")


def budgets_and_imports(started: float) -> None:
    rss = _peak_rss_gb()
    elapsed = time.time() - started
    assert rss < RSS_BUDGET_GB, rss
    assert elapsed < TIME_BUDGET_S, elapsed
    assert "beamngpy" not in sys.modules, "beamngpy imported"
    ok("budgets_and_imports", "peak RSS %.3f GB, %.2fs, beamngpy not imported" % (rss, elapsed))


TESTS = [
    b2_ctl_loss_nonfinite_valid_target,
    b4_clip_must_be_positive_finite,
    b5_plan_weight_validation,
    b6_dt_and_input_guards,
    b7_scale_validation,
    seeded_fuzz,
]


def main() -> None:
    started = time.time()
    for fn in TESTS:
        fn()
    _hyp(hypothesis_properties)
    budgets_and_imports(started)
    print("test_train_guards_fuzz: %d/%d OK (%.2fs)" % (len(PASSED), len(PASSED), time.time() - started))


def test_train_guards_fuzz() -> None:
    main()


if __name__ == "__main__":
    main()
