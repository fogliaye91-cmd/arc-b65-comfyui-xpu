"""Unit tests for scripts/test_sdpa_tiny_kv.py lazy imports and CLI/XPU guards."""

from __future__ import annotations

import builtins
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "test_sdpa_tiny_kv.py"

EXPECTED_SHAPES = [
    (16, 4096, 16, 128),
    (16, 5248, 16, 128),
    (16, 8192, 16, 128),
    (16, 5248, 16, 64),
    (16, 5248, 128, 128),
]


def _load_script_module():
    spec = importlib.util.spec_from_file_location("test_sdpa_tiny_kv_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _block_torch_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real_import(name, globals, locals, fromlist, level)

    for key in list(sys.modules):
        if key == "torch" or key.startswith("torch."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)


class _FakeBoolTensor:
    def __init__(self, all_finite: bool) -> None:
        self._all_finite = all_finite

    def all(self) -> bool:
        return self._all_finite


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], device: str, dtype: str) -> None:
        self.shape = shape
        self.device = device
        self.dtype = dtype


def _install_stub_torch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    has_xpu: bool = True,
    xpu_available: bool = True,
    is_available_exc: Exception | None = None,
    device_count: int = 1,
    device_count_exc: Exception | None = None,
    nan_on_bf16: bool = False,
):
    recorded_randn: list[tuple[tuple[int, ...], str, str]] = []
    recorded_sdpa: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], str, str]] = []
    sync_calls: list[int] = []

    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = "2.15.0+xpu-stub"
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.float32 = "torch.float32"

    def fake_randn(*shape, device=None, dtype=None):
        recorded_randn.append((tuple(shape), device, dtype))
        return _FakeTensor(tuple(shape), device, dtype)

    def fake_isfinite(tensor: _FakeTensor):
        if nan_on_bf16 and tensor.dtype == torch_mod.bfloat16:
            return _FakeBoolTensor(False)
        return _FakeBoolTensor(True)

    torch_mod.randn = fake_randn
    torch_mod.isfinite = fake_isfinite

    if has_xpu:
        xpu_ns = types.SimpleNamespace()

        def is_available():
            if is_available_exc is not None:
                raise is_available_exc
            return xpu_available

        def get_device_count():
            if device_count_exc is not None:
                raise device_count_exc
            return device_count

        def get_device_name(device):
            return f"Stub Intel Arc ({device})"

        def synchronize():
            sync_calls.append(1)

        xpu_ns.is_available = is_available
        xpu_ns.device_count = get_device_count
        xpu_ns.get_device_name = get_device_name
        xpu_ns.synchronize = synchronize
        torch_mod.xpu = xpu_ns

    nn_mod = types.ModuleType("torch.nn")
    f_mod = types.ModuleType("torch.nn.functional")

    def fake_sdpa(q: _FakeTensor, k: _FakeTensor, v: _FakeTensor):
        recorded_sdpa.append((q.shape, k.shape, v.shape, q.device, q.dtype))
        return _FakeTensor(q.shape, q.device, q.dtype)

    f_mod.scaled_dot_product_attention = fake_sdpa
    nn_mod.functional = f_mod
    torch_mod.nn = nn_mod

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", nn_mod)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", f_mod)

    return {
        "torch": torch_mod,
        "randn": recorded_randn,
        "sdpa": recorded_sdpa,
        "sync_calls": sync_calls,
    }


def test_help_without_torch_subprocess() -> None:
    """Running --help must succeed even when torch cannot be imported."""
    code = (
        "import builtins, runpy, sys\n"
        "real_import = builtins.__import__\n"
        "def blocked(name, *a, **kw):\n"
        "    if name == 'torch' or name.startswith('torch.'):\n"
        "        raise ModuleNotFoundError(\"No module named 'torch'\", name='torch')\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = blocked\n"
        f"sys.argv = [{str(SCRIPT_PATH)!r}, '--help']\n"
        f"runpy.run_path({str(SCRIPT_PATH)!r}, run_name='__main__')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--device" in proc.stdout
    assert "--trials" in proc.stdout
    assert proc.stderr == ""


def test_import_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_torch_imports(monkeypatch)
    mod = _load_script_module()
    assert callable(mod.main)
    assert callable(mod.test_shape)


def test_missing_torch_returns_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _block_torch_imports(monkeypatch)
    mod = _load_script_module()
    rc = mod.main(["--device", "xpu:0", "--trials", "5"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "torch" in captured.err.lower()


@pytest.mark.parametrize("trials", ["0", "-1", "-50"])
def test_non_positive_trials_rejected(
    trials: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _block_torch_imports(monkeypatch)
    mod = _load_script_module()
    rc = mod.main(["--trials", trials])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "--trials" in captured.err


@pytest.mark.parametrize(
    "device",
    ["", "cpu", "cuda:0", "xpu:", "xpu:-1", "xpu:+0", "xpu:abc", "xpu:0:1", "xpu: 0"],
)
def test_malformed_device_rejected(
    device: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _block_torch_imports(monkeypatch)
    mod = _load_script_module()
    rc = mod.main(["--device", device, "--trials", "1"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "--device" in captured.err


def test_missing_torch_xpu_attribute(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_torch(monkeypatch, has_xpu=False)
    mod = _load_script_module()
    rc = mod.main(["--device", "xpu:0", "--trials", "1"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "torch.xpu" in captured.err


def test_xpu_unavailable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_torch(monkeypatch, xpu_available=False)
    mod = _load_script_module()
    rc = mod.main(["--device", "xpu:0", "--trials", "1"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "unavailable" in captured.err.lower()


def test_xpu_is_available_exception(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_torch(monkeypatch, is_available_exc=RuntimeError("driver init failed"))
    mod = _load_script_module()
    rc = mod.main(["--device", "xpu:0", "--trials", "1"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "driver init failed" in captured.err


def test_xpu_device_count_exception(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_torch(monkeypatch, device_count_exc=RuntimeError("level-zero error"))
    mod = _load_script_module()
    rc = mod.main(["--device", "xpu:0", "--trials", "1"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "level-zero error" in captured.err


def test_device_index_out_of_range(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_torch(monkeypatch, device_count=1)
    mod = _load_script_module()
    rc = mod.main(["--device", "xpu:1", "--trials", "1"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "out of range" in captured.err


def test_zero_devices_rejected_for_bare_xpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_torch(monkeypatch, device_count=0)
    mod = _load_script_module()
    rc = mod.main(["--device", "xpu", "--trials", "1"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "device_count" in captured.err


@pytest.mark.parametrize("device,trials", [("xpu:0", 12), ("xpu", 3)])
def test_stubbed_run_verifies_exact_shapes_and_dtypes(
    device: str,
    trials: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stub = _install_stub_torch(monkeypatch, device_count=2)
    mod = _load_script_module()

    rc = mod.main(["--device", device, "--trials", str(trials)])
    captured = capsys.readouterr()

    assert rc == 0
    assert captured.err == ""
    assert "No NaN observed" in captured.out

    expected_sdpa = []
    fp32_trials = min(trials, 10)
    for heads, q_len, kv_len, dim in EXPECTED_SHAPES:
        q_shape = (1, heads, q_len, dim)
        kv_shape = (1, heads, kv_len, dim)
        for _ in range(trials):
            expected_sdpa.append((q_shape, kv_shape, kv_shape, device, "torch.bfloat16"))
        for _ in range(fp32_trials):
            expected_sdpa.append((q_shape, kv_shape, kv_shape, device, "torch.float32"))

    assert stub["sdpa"] == expected_sdpa
    assert len(stub["randn"]) == 3 * len(expected_sdpa)
    assert len(stub["sync_calls"]) == 2 * len(EXPECTED_SHAPES)


def test_stubbed_run_reports_bug_reproduced_on_bf16_nan(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_torch(monkeypatch, device_count=1, nan_on_bf16=True)
    mod = _load_script_module()

    rc = mod.main(["--device", "xpu:0", "--trials", "2"])
    captured = capsys.readouterr()

    assert rc == 0
    assert captured.err == ""
    assert "BUG REPRODUCED" in captured.out
    assert "bf16 NaN:   2/2 | fp32 NaN: 0/2" in captured.out
