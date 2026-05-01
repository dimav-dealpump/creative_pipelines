import os
import shutil
from pathlib import Path

import pytest

from smm.source_prep.matte import matte_speaker, MatteError, _matte_is_valid

_REAL_MOV = Path("assets/full_sample_matted.mov")
_FFPROBE_AVAILABLE = shutil.which("ffprobe") is not None


@pytest.mark.skipif(
    os.environ.get("RUN_RVM") != "1",
    reason="set RUN_RVM=1 to run RVM smoke test (downloads torch.hub model)",
)
def test_matte_speaker_smoke(tmp_path):
    src = Path("assets/full_sample.mp4")
    if not src.exists():
        pytest.skip(f"{src} missing — cannot smoke test matter")
    out = tmp_path / "matted.mov"
    matte_speaker(src=src, out=out, force=True)
    assert out.exists()
    assert out.stat().st_size > 1_000_000   # non-trivial output


def test_matte_speaker_skips_when_cached(tmp_path):
    """If out is a valid MOV and force=False, returns immediately without touching torch."""
    if not _REAL_MOV.exists():
        pytest.skip(f"{_REAL_MOV} missing — cannot test cache hit with valid matte")
    out = tmp_path / "matted.mov"
    shutil.copy(_REAL_MOV, out)
    original_size = out.stat().st_size
    # Should not raise even though no source / no torch — cache hit short-circuits.
    result = matte_speaker(src=Path("/nonexistent.mp4"), out=out, force=False)
    assert result == out
    assert out.stat().st_size == original_size


def test_matte_speaker_missing_source_raises(tmp_path):
    out = tmp_path / "missing.mov"
    with pytest.raises(MatteError):
        matte_speaker(src=Path("/nonexistent.mp4"), out=out, force=True)


# ---------------------------------------------------------------------------
# _matte_is_valid unit tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _FFPROBE_AVAILABLE, reason="ffprobe not available")
def test_matte_is_valid_rejects_empty_file(tmp_path):
    f = tmp_path / "empty.mov"
    f.write_bytes(b"")
    assert _matte_is_valid(f) is False


@pytest.mark.skipif(not _FFPROBE_AVAILABLE, reason="ffprobe not available")
def test_matte_is_valid_rejects_garbage(tmp_path):
    f = tmp_path / "garbage.mov"
    f.write_bytes(b"not a video")
    assert _matte_is_valid(f) is False


@pytest.mark.skipif(not _FFPROBE_AVAILABLE, reason="ffprobe not available")
def test_matte_is_valid_accepts_real_mov(tmp_path):
    if not _REAL_MOV.exists():
        pytest.skip(f"{_REAL_MOV} missing — cannot test valid matte acceptance")
    assert _matte_is_valid(_REAL_MOV) is True


# ---------------------------------------------------------------------------
# matte_speaker robustness tests
# ---------------------------------------------------------------------------

def test_matte_speaker_unlinks_corrupt_cache(tmp_path, monkeypatch):
    """Corrupt cached file is unlinked and MatteError raised on rebuild failure."""
    corrupt_out = tmp_path / "corrupt.mov"
    corrupt_out.write_bytes(b"not a video" * 10)

    src = tmp_path / "src.mp4"
    src.write_bytes(b"fake source")

    # Patch _matte_is_valid so the corrupt check fails (returns False)
    # and torch.hub.load to raise immediately so rebuild fails fast
    import smm.source_prep.matte as matte_mod

    def _always_invalid(p: Path) -> bool:
        return False

    monkeypatch.setattr(matte_mod, "_matte_is_valid", _always_invalid)

    import sys
    # Ensure torch is importable but torch.hub.load raises
    torch_mock = type(sys)("torch")
    import types
    hub_mock = types.SimpleNamespace(load=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no model")))
    torch_mock.hub = hub_mock
    torch_mock.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mock.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch_mock)

    with pytest.raises(MatteError):
        matte_speaker(src=src, out=corrupt_out, force=False)

    # The corrupt file must have been unlinked before the rebuild attempt
    assert not corrupt_out.exists()


def test_matte_speaker_atomic_write_no_partial_files(tmp_path, monkeypatch):
    """On subprocess failure, neither out nor tmp_out should exist.

    tmp_out is pre-created to simulate a partial file left by a previous
    crashed ffmpeg run, ensuring the finally block's unlink is actually
    exercised rather than passing vacuously on a file that never existed.
    """
    out = tmp_path / "result.mov"
    tmp_out = out.with_suffix(out.suffix + ".tmp")
    tmp_out.write_bytes(b"partial encoder output left by previous crashed run")

    src = tmp_path / "src.mp4"
    src.write_bytes(b"fake source")

    import smm.source_prep.matte as matte_mod
    import sys, types, subprocess as sp

    # Patch _matte_is_valid to always return False (so no cache hit, and tmp validation fails)
    monkeypatch.setattr(matte_mod, "_matte_is_valid", lambda p: False)

    # Build a mock torch that loads without error but provides no-op model
    torch_mock = type(sys)("torch")
    torch_mock.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mock.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    torch_mock.no_grad = lambda: __import__("contextlib").nullcontext()

    class _FakeModel:
        def to(self, *a, **kw): return self
        def eval(self): return self
        def __call__(self, *a, **kw): return (None, None, None, None, None, None)

    torch_mock.hub = types.SimpleNamespace(load=lambda *a, **kw: _FakeModel())
    monkeypatch.setitem(sys.modules, "torch", torch_mock)

    # Build a mock Popen whose wait() returns non-zero for enc_proc
    class _FakePopen:
        def __init__(self, *a, **kw):
            import io
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"")  # empty → loop exits immediately
            self._poll_val = 0

        def poll(self):
            return self._poll_val

        def wait(self, timeout=None):
            return 1  # non-zero return code signals failure

        def kill(self):
            pass

    monkeypatch.setattr(sp, "Popen", lambda *a, **kw: _FakePopen())

    with pytest.raises(MatteError):
        matte_speaker(src=src, out=out, force=True)

    assert not out.exists(), "out must not be created on failure"
    assert not tmp_out.exists(), "tmp_out must be cleaned up by the finally block"


def test_matte_speaker_wraps_broken_pipe_as_matte_error(tmp_path, monkeypatch):
    """Encoder dying mid-stream raises BrokenPipeError; must surface as MatteError."""
    import smm.source_prep.matte as matte_mod
    import sys, types, subprocess as sp

    out = tmp_path / "matted.mov"
    fake_src = tmp_path / "src.mp4"
    fake_src.write_bytes(b"fake source")

    monkeypatch.setattr(matte_mod, "_matte_is_valid", lambda p: False)

    torch_mock = type(sys)("torch")
    torch_mock.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mock.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    torch_mock.no_grad = lambda: __import__("contextlib").nullcontext()

    class _BrokenPipeModel:
        def to(self, *a, **kw): return self
        def eval(self): return self
        def __call__(self, *a, **kw):
            raise BrokenPipeError("encoder died")

    torch_mock.hub = types.SimpleNamespace(load=lambda *a, **kw: _BrokenPipeModel())
    monkeypatch.setitem(sys.modules, "torch", torch_mock)

    class _FakePopen:
        def __init__(self, *a, **kw):
            import io
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"\x00" * (1080 * 1920 * 3))  # one frame worth of bytes
            self._poll_val = 0

        def poll(self):
            return self._poll_val

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(sp, "Popen", lambda *a, **kw: _FakePopen())

    with pytest.raises(MatteError, match="(I/O error|unexpected error|matting)"):
        matte_speaker(src=fake_src, out=out)


def test_matte_speaker_wraps_runtime_error_as_matte_error(tmp_path, monkeypatch):
    """torch RuntimeError (GPU OOM, shape mismatch) must surface as MatteError."""
    import smm.source_prep.matte as matte_mod
    import sys, types, subprocess as sp

    out = tmp_path / "matted.mov"
    fake_src = tmp_path / "src.mp4"
    fake_src.write_bytes(b"fake source")

    monkeypatch.setattr(matte_mod, "_matte_is_valid", lambda p: False)

    torch_mock = type(sys)("torch")
    torch_mock.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mock.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    torch_mock.no_grad = lambda: __import__("contextlib").nullcontext()

    class _OOMModel:
        def to(self, *a, **kw): return self
        def eval(self): return self
        def __call__(self, *a, **kw):
            raise RuntimeError("CUDA out of memory")

    torch_mock.hub = types.SimpleNamespace(load=lambda *a, **kw: _OOMModel())
    monkeypatch.setitem(sys.modules, "torch", torch_mock)

    class _FakePopen:
        def __init__(self, *a, **kw):
            import io
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"\x00" * (1080 * 1920 * 3))  # one frame worth of bytes
            self._poll_val = 0

        def poll(self):
            return self._poll_val

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(sp, "Popen", lambda *a, **kw: _FakePopen())

    with pytest.raises(MatteError, match="(unexpected error|matting)"):
        matte_speaker(src=fake_src, out=out)


def test_matte_speaker_wraps_os_error_as_matte_error(tmp_path, monkeypatch):
    """OSError (e.g. cross-device rename) must surface as MatteError."""
    import smm.source_prep.matte as matte_mod
    import sys, types, subprocess as sp

    out = tmp_path / "matted.mov"
    fake_src = tmp_path / "src.mp4"
    fake_src.write_bytes(b"fake source")

    # _matte_is_valid returns True so we reach the rename() call
    monkeypatch.setattr(matte_mod, "_matte_is_valid", lambda p: True)

    torch_mock = type(sys)("torch")
    torch_mock.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mock.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    torch_mock.no_grad = lambda: __import__("contextlib").nullcontext()

    class _OkModel:
        def to(self, *a, **kw): return self
        def eval(self): return self
        def __call__(self, *a, **kw): return (None, None, None, None, None, None)

    torch_mock.hub = types.SimpleNamespace(load=lambda *a, **kw: _OkModel())
    monkeypatch.setitem(sys.modules, "torch", torch_mock)

    class _FakePopen:
        def __init__(self, *a, **kw):
            import io
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"")  # empty → loop exits immediately
            self._poll_val = 0

        def poll(self):
            return self._poll_val

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(sp, "Popen", lambda *a, **kw: _FakePopen())

    # Patch Path.rename to raise OSError (simulates cross-device link error)
    original_rename = Path.rename

    def fake_rename(self, target):
        raise OSError("[Errno 18] Invalid cross-device link")

    monkeypatch.setattr(Path, "rename", fake_rename)

    with pytest.raises(MatteError, match="I/O error"):
        matte_speaker(src=fake_src, out=out)
