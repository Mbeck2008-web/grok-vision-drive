"""Tests for scripts/ and python/ data & debug IO/CPU/RAM optimizations.

Runs standalone with stdlib only (no pytest required) or under pytest.
"""
from __future__ import annotations

import ast
import inspect
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.data import occ_shards, raw_frames, rv_support_mask, strip_writer
from python.debug import drive_log_report, gt_summary, remote_status, shadow_summary


def _ref_tail_jsonl(path: Path, n: int = 5) -> list[dict[str, Any]]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: list[dict[str, Any]] = []
    for ln in lines[-max(1, int(n)):]:
        try:
            raw = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict):
            out.append(raw)
    return out


def _ref_valid_depth_mask(depth: Any, *, zero_is_invalid: bool = True) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(depth)
    with np.errstate(invalid="ignore"):
        f = d.astype(np.float64)
        finite = np.isfinite(f)
        valid = finite & ((f > 0.0) if zero_is_invalid else (f >= 0.0))
    return valid, ~finite


def _ref_dilate_mask(mask: Any, r: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if r == 0 or m.size == 0:
        return m.copy()
    h, w = m.shape
    pad = np.pad(m, ((r, r), (0, 0)))
    rows = np.zeros_like(m)
    for k in range(2 * r + 1):
        rows |= pad[k:k + h]
    pad = np.pad(rows, ((0, 0), (r, r)))
    out = np.zeros_like(m)
    for k in range(2 * r + 1):
        out |= pad[:, k:k + w]
    return out


def test_tail_jsonl_parity_and_edge_cases() -> None:
    assert remote_status.tail_jsonl(None) == []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        assert remote_status.tail_jsonl(tmp / "missing.jsonl") == []

        empty = tmp / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        assert remote_status.tail_jsonl(empty, 5) == []

        blank = tmp / "blank.jsonl"
        blank.write_text("   \n\t\n\r\n", encoding="utf-8")
        assert remote_status.tail_jsonl(blank, 5) == []

        # Mixed valid, malformed, non-dict, CRLF, no trailing newline, n <= 0
        mixed = tmp / "mixed.jsonl"
        mixed.write_bytes(
            b'{"step":1}\r\n\r\nnot-json\r\n[1,2,3]\r\n{"step":2}\n{"step":3}'
        )
        for n in (-2, 0, 1, 2, 3, 4, 5, 10):
            got = remote_status.tail_jsonl(mixed, n)
            want = _ref_tail_jsonl(mixed, n)
            assert got == want, f"n={n}: got {got!r} != want {want!r}"

        # Multi-byte UTF-8 across 8192-byte chunk boundary + large file partial-read check
        big = tmp / "big.jsonl"
        rows = [
            json.dumps({"step": i, "tag": f"row-\u00e9-\u2603-{i:06d}", "pad": "x" * 90})
            for i in range(5000)
        ]
        big.write_text("\n".join(rows) + "\n\n", encoding="utf-8")
        total_bytes = big.stat().st_size
        assert total_bytes > 500_000

        for n in (1, 5, 25, 200):
            assert remote_status.tail_jsonl(big, n) == _ref_tail_jsonl(big, n)

        # Verify bounded read: tail_jsonl(big, 5) reads far less than the whole file
        read_bytes = 0
        orig_open = Path.open

        class _CountingReader:
            def __init__(self, fh: Any) -> None:
                self._fh = fh

            def seek(self, off: int, whence: int = 0) -> int:
                return self._fh.seek(off, whence)

            def read(self, size: int = -1) -> bytes:
                nonlocal read_bytes
                data = self._fh.read(size)
                read_bytes += len(data)
                return data

            def __enter__(self) -> "_CountingReader":
                return self

            def __exit__(self, *exc: Any) -> None:
                self._fh.close()

        def spy_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            fh = orig_open(self, mode, *args, **kwargs)
            if self == big and "b" in mode:
                return _CountingReader(fh)
            return fh

        Path.open = spy_open  # type: ignore[assignment]
        try:
            got = remote_status.tail_jsonl(big, 5)
        finally:
            Path.open = orig_open  # type: ignore[assignment]
        assert len(got) == 5 and got[-1]["step"] == 4999
        assert read_bytes <= 32768, f"expected bounded tail read, read {read_bytes}/{total_bytes}"

        # m2: single line > 8 KiB chunk and multi-line file with last line > 8 KiB (n=1)
        huge_single = tmp / "huge_single.jsonl"
        huge_payload = {"step": 1, "blob": "a" * 20_000}
        huge_single.write_text(json.dumps(huge_payload) + "\n", encoding="utf-8")
        assert remote_status.tail_jsonl(huge_single, 1) == [huge_payload]
        assert remote_status.tail_jsonl(huge_single, 1) == _ref_tail_jsonl(huge_single, 1)

        huge_last = tmp / "huge_last.jsonl"
        huge_last.write_text(
            json.dumps({"step": 0}) + "\n" + json.dumps(huge_payload) + "\n",
            encoding="utf-8",
        )
        assert remote_status.tail_jsonl(huge_last, 1) == [huge_payload]
        assert remote_status.tail_jsonl(huge_last, 2) == [{"step": 0}, huge_payload]

        # N1: Unicode-whitespace-only lines are treated as blank (matches str.strip())
        u_ws = tmp / "unicode_ws.jsonl"
        u_ws.write_text(
            '{"step":1}\n\u00a0\n\u3000\n{"step":2}\n\u00a0\u2003\n',
            encoding="utf-8",
        )
        for n in (1, 2, 3):
            assert remote_status.tail_jsonl(u_ws, n) == _ref_tail_jsonl(u_ws, n)

        # N3: bounded tail window ignores invalid UTF-8 earlier in file, raises if in tail
        bad_head = tmp / "bad_head.jsonl"
        bad_head.write_bytes(b"\xff\xfe\n" + (b'{"step":0,"pad":"' + b"x" * 100 + b'"}\n') * 200 + b'{"step":999}\n')
        assert remote_status.tail_jsonl(bad_head, 1) == [{"step": 999}]

        bad_tail = tmp / "bad_tail.jsonl"
        bad_tail.write_bytes(b'{"step":1}\n\xff\xfe\n')
        try:
            remote_status.tail_jsonl(bad_tail, 1)
            raise AssertionError("expected UnicodeDecodeError for invalid UTF-8 in tail")
        except UnicodeDecodeError:
            pass


def test_strip_writer_o1_meta_and_streaming() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "strips_run"
        w = strip_writer.StripWriter(root)
        assert json.loads((root / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 0

        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        orig_read = strip_writer.read_state_jsonl

        def forbid_read(_path: Path) -> list[dict[str, Any]]:
            raise AssertionError("StripWriter.write must not re-read state.jsonl")

        strip_writer.read_state_jsonl = forbid_read  # type: ignore[assignment]
        try:
            for k in range(5):
                rec = w.write({"main": frame}, t=100.0 + k * 0.1)
                assert rec.index == k
                meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
                assert meta["n_strips"] == k + 1
        finally:
            strip_writer.read_state_jsonl = orig_read  # type: ignore[assignment]

        # Failed _append_state must not increment _row_count
        def boom(_line: dict[str, Any]) -> None:
            raise OSError("disk full")

        orig_append = w._append_state
        w._append_state = boom  # type: ignore[assignment]
        try:
            try:
                w.write({"main": frame}, t=101.0)
                raise AssertionError("expected OSError")
            except OSError:
                pass
        finally:
            w._append_state = orig_append  # type: ignore[assignment]
        assert w._row_count == 5

        # Resume in a new StripWriter instance preserves count and skips used indices
        w2 = strip_writer.StripWriter(root)
        assert w2._row_count == 5
        rec2 = w2.write({"main": frame}, t=200.0)
        assert rec2.index >= 6
        assert json.loads((root / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 6
        rows = strip_writer.read_state_jsonl(root / "state.jsonl")
        assert len(rows) == 6

        # m3: reopening state.jsonl with blank lines must not inflate meta.json n_strips
        with (root / "state.jsonl").open("a", encoding="utf-8") as fh:
            fh.write("\n   \n\t\n")
        w3 = strip_writer.StripWriter(root)
        assert w3._row_count == 6
        assert json.loads((root / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 6
        w3.write({"main": frame}, t=210.0)
        assert json.loads((root / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 7

        # m1: torn/corrupt state.jsonl append causes next write() to fail loudly (O(1) tail check)
        with (root / "state.jsonl").open("ab") as fh:
            fh.write(b'{"i": 99, "t":')  # torn partial line, no newline
        try:
            w3.write({"main": frame}, t=220.0)
            raise AssertionError("expected JSONDecodeError after torn state.jsonl append")
        except json.JSONDecodeError:
            pass

        # Corrupt complete line also fails loudly on next write()
        root_corrupt = Path(td) / "strips_corrupt"
        wc = strip_writer.StripWriter(root_corrupt)
        wc.write({"main": frame}, t=1.0)
        with (root_corrupt / "state.jsonl").open("ab") as fh:
            fh.write(b"not-valid-json\n")
        try:
            wc.write({"main": frame}, t=2.0)
            raise AssertionError("expected JSONDecodeError after corrupt state.jsonl line")
        except json.JSONDecodeError:
            pass

        # m4 (C_torn_off) & m1b: complete JSON line WITHOUT trailing newline fails on live write AND on reopen
        root_no_nl = Path(td) / "strips_no_nl"
        wn = strip_writer.StripWriter(root_no_nl)
        wn.write({"main": frame}, t=1.0)
        with (root_no_nl / "state.jsonl").open("ab") as fh:
            fh.write(b'{"i": 99, "t": 2.0}')
        try:
            wn.write({"main": frame}, t=3.0)
            raise AssertionError("expected JSONDecodeError for complete JSON tail without newline")
        except json.JSONDecodeError:
            pass
        try:
            strip_writer.StripWriter(root_no_nl)
            raise AssertionError("expected JSONDecodeError when reopening state.jsonl without trailing newline")
        except json.JSONDecodeError:
            pass

        # m4 (C_no_added, C_blank_added, C_seek0) & N7 (CR line end): external valid + blank + CR append
        root_ext = Path(td) / "strips_ext"
        we = strip_writer.StripWriter(root_ext)
        we.write({"main": frame}, t=1.0)
        we.write({"main": frame}, t=2.0)
        with (root_ext / "state.jsonl").open("ab") as fh:
            fh.write(b'\n   \n{"i": 50, "t": 3.0}\r')
        we.write({"main": frame}, t=4.0)
        assert json.loads((root_ext / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 4

        # m4 (C_shrink_dir, C_shrink_nocount): external truncation recounts cleanly
        first_line = (root_ext / "state.jsonl").read_text(encoding="utf-8").splitlines()[0] + "\n"
        (root_ext / "state.jsonl").write_text(first_line, encoding="utf-8")
        we.write({"main": frame}, t=5.0)
        assert json.loads((root_ext / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 2

        # N5: external deletion resets _row_count so meta.json n_strips matches actual rows
        (root_ext / "state.jsonl").unlink()
        we.write({"main": frame}, t=6.0)
        assert json.loads((root_ext / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 1

        # m5: external shrink/replace to complete JSON WITHOUT trailing newline fails loudly, no glue
        for case, payload in (
            ("drop_final_nl", None),
            ("smaller_unterminated", b'{"i": 9}'),
            ("two_lines_last_unterminated", b'{"i": 9}\n{"i": 8}'),
            ("trailing_spaces", b'{"i": 9}  '),
            ("one_byte_unterminated", b"9"),
        ):
            root_sh = Path(td) / f"strips_shrink_{case}"
            ws = strip_writer.StripWriter(root_sh)
            for k in range(3):
                ws.write({"main": frame}, t=1.0 + k)
            sp = root_sh / "state.jsonl"
            sp.write_bytes(sp.read_bytes()[:-1] if payload is None else payload)
            before = sp.read_bytes()
            try:
                ws.write({"main": frame}, t=9.0)
                raise AssertionError(f"expected JSONDecodeError on shrunk unterminated state.jsonl ({case})")
            except json.JSONDecodeError:
                pass
            assert sp.read_bytes() == before, f"write() must not glue onto unterminated state.jsonl ({case})"

        # m5: shrink to 0 bytes is valid and resets the count
        root_z = Path(td) / "strips_shrink_zero"
        wz = strip_writer.StripWriter(root_z)
        wz.write({"main": frame}, t=1.0)
        wz.write({"main": frame}, t=2.0)
        (root_z / "state.jsonl").write_bytes(b"")
        rec_z = wz.write({"main": frame}, t=3.0)
        assert len(strip_writer.read_state_jsonl(root_z / "state.jsonl")) == 1
        assert json.loads((root_z / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 1
        assert rec_z.index >= 2

        # m5: shrink to a CR-terminated file is valid
        root_cr = Path(td) / "strips_shrink_cr"
        wr = strip_writer.StripWriter(root_cr)
        for k in range(3):
            wr.write({"main": frame}, t=1.0 + k)
        (root_cr / "state.jsonl").write_bytes(b'{"i": 9}\r')
        wr.write({"main": frame}, t=9.0)
        assert [row["i"] for row in strip_writer.read_state_jsonl(root_cr / "state.jsonl")][0] == 9
        assert len(strip_writer.read_state_jsonl(root_cr / "state.jsonl")) == 2
        assert json.loads((root_cr / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 2

        # m6 (P_reopen_no_cr): reopening a CR-terminated state.jsonl succeeds and appends cleanly
        root_rcr = Path(td) / "strips_reopen_cr"
        wq = strip_writer.StripWriter(root_rcr)
        wq.write({"main": frame}, t=1.0)
        wq.write({"main": frame}, t=2.0)
        rp = root_rcr / "state.jsonl"
        rp.write_bytes(rp.read_bytes()[:-1] + b"\r")
        wq2 = strip_writer.StripWriter(root_rcr)
        wq2.write({"main": frame}, t=3.0)
        rows_rcr = strip_writer.read_state_jsonl(rp)
        assert [row["i"] for row in rows_rcr] == [0, 1, 2], rows_rcr
        assert json.loads((root_rcr / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 3

        # m7 (P_reopen_size_gt0): reopening an empty (0-byte) state.jsonl succeeds and starts at index 0
        root_re = Path(td) / "strips_reopen_empty"
        strip_writer.StripWriter(root_re)
        (root_re / "state.jsonl").write_bytes(b"")
        wre = strip_writer.StripWriter(root_re)
        rec_re = wre.write({"main": frame}, t=1.0)
        assert rec_re.index == 0
        assert [row["i"] for row in strip_writer.read_state_jsonl(root_re / "state.jsonl")] == [0]
        assert json.loads((root_re / "meta.json").read_text(encoding="utf-8"))["n_strips"] == 1


def test_occ_shards_selective_cam_read() -> None:
    cams = ("main", "wide", "narrow", "rear", "pillarL", "pillarR", "repeatL", "repeatR")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "shards"
        imgs = {
            c: np.full((32, 48, 3), idx * 20, dtype=np.uint8)
            for idx, c in enumerate(cams)
        }
        labels = {
            "keys": np.array([1, 2, 3], dtype=np.int64),
            "cls": np.array([0, 1, 2], dtype=np.uint8),
            "free": np.zeros((4, 3), dtype=np.float16),
            "vis": np.array([1, 1, 0], dtype=np.uint8),
        }
        with occ_shards.ShardWriter(out) as w:
            w.write("rec_00000000", imgs, labels, {"t": 1.0, "i": 0, "recovery": False})

        ds_all = occ_shards.OccShardDataset(out)
        ds_one = occ_shards.OccShardDataset(out, cams=("main",))
        try:
            full = ds_all[0]
            read_calls: list[tuple[int, int]] = []
            orig_read = ds_one._read

            def spy_read(si: int, off: int, size: int) -> bytes:
                read_calls.append((off, size))
                return orig_read(si, off, size)

            ds_one._read = spy_read  # type: ignore[assignment]
            one = ds_one[0]

            assert list(one["images"].keys()) == ["main"]
            assert np.array_equal(one["images"]["main"], full["images"]["main"])
            assert np.array_equal(one["keys"], full["keys"])
            assert np.array_equal(one["cls"], full["cls"])
            assert np.array_equal(one["free"], full["free"])
            assert np.array_equal(one["vis"], full["vis"])
            assert one["meta"] == full["meta"]
            # Only meta.json + main.png + keys.npy + cls.npy + free.npy + vis.npy = 6 reads (not 13)
            assert len(read_calls) == 6, f"expected 6 member reads, got {len(read_calls)}"
            # raw(0) still returns all 13 members
            assert len(ds_one.raw(0)) == len(cams) + 5
        finally:
            ds_all.close()
            ds_one.close()

        # Missing camera still raises KeyError
        ds_missing = occ_shards.OccShardDataset(out, cams=("nonexistent",))
        try:
            try:
                _ = ds_missing[0]
                raise AssertionError("expected KeyError")
            except KeyError:
                pass
        finally:
            ds_missing.close()

        # N4 / N6: _shard_sample_count reads valid sidecar and falls back to tar scan on corrupt/malformed shapes
        shard_path = next(out.glob("*.tar"))
        assert occ_shards._shard_sample_count(shard_path) == 1
        idx_path = Path(str(shard_path) + occ_shards.INDEX_SUFFIX)
        for bad_sidecar in (
            "{corrupt",
            json.dumps([1, 2, 3]),
            json.dumps({"kind": "wrong_kind", "samples": [1, 2, 3]}),
            json.dumps({"kind": occ_shards.INDEX_KIND, "samples": {"a": 1, "b": 2}}),
        ):
            idx_path.write_text(bad_sidecar, encoding="utf-8")
            assert occ_shards._shard_sample_count(shard_path) == 1


def test_rv_support_mask_valid_depth_and_dilate_parity() -> None:
    rng = np.random.default_rng(42)
    cases = [
        np.array([[0, 1, 65535], [100, 0, 2]], dtype=np.uint16),
        np.array([[0, 1, 255], [10, 0, 5]], dtype=np.uint8),
        np.array([[-5, 0, 5], [-1, 1, 32767]], dtype=np.int16),
        np.array([[False, True], [True, False]], dtype=bool),
        np.array([[0.0, -0.0, 1.5, -2.0], [np.nan, np.inf, -np.inf, 0.25]], dtype=np.float16),
        np.array([[0.0, -0.0, 1.5, -2.0], [np.nan, np.inf, -np.inf, 0.25]], dtype=np.float32),
        np.array([[0.0, -0.0, 1.5, -2.0], [np.nan, np.inf, -np.inf, 0.25]], dtype=np.float64),
        np.empty((0, 0), dtype=np.uint16),
        np.empty((0, 4), dtype=np.float32),
    ]
    for arr in cases:
        for z_inv in (True, False):
            v_got, nf_got = rv_support_mask.valid_depth_mask(arr, zero_is_invalid=z_inv)
            v_ref, nf_ref = _ref_valid_depth_mask(arr, zero_is_invalid=z_inv)
            assert v_got.dtype == bool and nf_got.dtype == bool
            assert np.array_equal(v_got, v_ref), f"valid mismatch for {arr.dtype} z={z_inv}"
            assert np.array_equal(nf_got, nf_ref), f"nonfinite mismatch for {arr.dtype} z={z_inv}"

    # Non-2D still raises ValueError
    try:
        rv_support_mask.valid_depth_mask(np.zeros((4,), dtype=np.float32))
        raise AssertionError("expected ValueError for 1-D depth")
    except ValueError:
        pass

    # dilate_mask parity across small, medium, large, and >shape radii
    masks = [
        rng.random((37, 53)) < 0.03,
        np.zeros((16, 20), dtype=bool),
        np.ones((12, 15), dtype=bool),
        np.empty((0, 0), dtype=bool),
    ]
    corner = np.zeros((19, 23), dtype=bool)
    corner[0, 0] = True
    corner[-1, -1] = True
    masks.append(corner)

    for m in masks:
        for r in (0, 1, 2, 3, 4, 5, 8, 15, 40):
            got = rv_support_mask.dilate_mask(m, r)
            want = _ref_dilate_mask(m, r)
            assert got.dtype == bool
            assert np.array_equal(got, want), f"dilate mismatch shape={m.shape} r={r}"

    try:
        rv_support_mask.dilate_mask(corner, -1)
        raise AssertionError("expected ValueError for negative radius")
    except ValueError:
        pass


def test_streaming_debug_jsonl_loaders() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        p_gt = tmp / "gt.jsonl"
        p_gt.write_text('{"t":0.0}\n\n[1,2]\n{"t":1.0}\n', encoding="utf-8")
        assert gt_summary.load_jsonl(p_gt) == [{"t": 0.0}, {"t": 1.0}]

        p_dl = tmp / "drive.jsonl"
        p_dl.write_text('{"t":0.0}\n\nbad\n42\n{"t":1.0}\n', encoding="utf-8")
        rows, bad = drive_log_report.load_jsonl(p_dl)
        assert rows == [{"t": 0.0}, {"t": 1.0}]
        assert bad == 2

        p_sh = tmp / "shadow.jsonl"
        p_sh.write_bytes(b'{"a":1}\n\nbad\xff\n[1]\n{"a":2}\n\n')
        s_rows, s_bad, s_last = shadow_summary.load_log(p_sh)
        assert s_rows == [{"a": 1}, {"a": 2}]
        assert s_bad == [3, 4]
        assert s_last == 5


def test_dead_code_cleanup_verified() -> None:
    assert not hasattr(raw_frames, "_append_line"), "_append_line should be removed"
    cleaned = [
        "python/data/occ_shards.py",
        "python/data/raw_frames.py",
        "scripts/check_backbone_frame.py",
        "scripts/compare_front_cluster.py",
        "scripts/migrate_ckpt_classes.py",
        "scripts/smoke_spectra_beamng_align.py",
        "scripts/stamp_accept_stopbar.py",
    ]
    for rel in cleaned:
        src = (ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel)


def main() -> int:
    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and inspect.isfunction(fn)
    ]
    for name, fn in tests:
        fn()
    print(f"test_perf_scripts_and_io: {len(tests)}/{len(tests)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
