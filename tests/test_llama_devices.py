import io
from types import SimpleNamespace

import pytest

from voice_to_speech import guard, summary


@pytest.fixture
def llama(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    model = tmp_path / "model.gguf"
    log = tmp_path / "llama.log"
    state = SimpleNamespace(
        server=summary.LlamaServer(binary, model, log), log=log, probes=[], launches=[],
        help_text="  --fit [on|off]\n  --no-webui\n", devices="Available devices:\n  CUDA0: NVIDIA GPU\n",
        device_timeout=False, free_mb=100, launch_results=[], chat_results=[],
    )

    def run(args, **kwargs):
        state.probes.append((args, kwargs))
        if args == [str(binary), "--help"]:
            return SimpleNamespace(stdout=state.help_text, stderr="", returncode=0)
        assert args == [str(binary), "--list-devices"]
        if state.device_timeout:
            raise summary.subprocess.TimeoutExpired(args, kwargs["timeout"])
        return SimpleNamespace(stdout="", stderr=state.devices, returncode=0)

    def popen(args, **kwargs):
        state.launches.append((args, kwargs))
        log_entry, returncode = state.launch_results.pop(0) if state.launch_results else (b"", None)
        kwargs["stdout"].write(log_entry)
        kwargs["stdout"].flush()
        return SimpleNamespace(poll=lambda: returncode, terminate=lambda: None, wait=lambda timeout: 0)

    def urlopen(target, timeout):
        if isinstance(target, str):
            assert target.endswith("/health") and timeout == 2
            response = io.BytesIO()
            response.status = 200
            return response
        assert target.full_url.endswith("/v1/chat/completions") and timeout == 900
        if state.chat_results:
            raise state.chat_results.pop(0)
        return io.BytesIO(b'{"choices":[{"message":{"content":"done"}}]}')

    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def bind(self, address):
            assert address == ("127.0.0.1", 0)

        def getsockname(self):
            return "127.0.0.1", 8766

    monkeypatch.delenv("VTS_VRAM_RESERVE_MB", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path / "nvidia" / "cuda_runtime" / "lib"))
    monkeypatch.setattr(guard, "gpu_memory", lambda: {"total_mb": 4096, "free_mb": state.free_mb})
    monkeypatch.setattr(summary.subprocess, "run", run)
    monkeypatch.setattr(summary.subprocess, "Popen", popen)
    monkeypatch.setattr(summary.socket, "socket", FakeSocket)
    monkeypatch.setattr(summary.request, "urlopen", urlopen)
    return state


def _option(args, name):
    return args[args.index(name) + 1]


def test_fit_launch_uses_cached_probes_and_same_environment(llama):
    with llama.server:
        assert llama.server.model_used == "model · GPU (fit)"
    other = summary.LlamaServer(llama.server.server_path, llama.server.model_path, llama.log)
    with other:
        assert other.model_used == "model · GPU (fit)"

    assert [args[-1] for args, _ in llama.probes] == ["--help", "--list-devices"]
    args, launch_options = llama.launches[0]
    for _, probe_options in llama.probes:
        assert probe_options["timeout"] == 15
        assert probe_options["env"] == launch_options["env"]
    assert launch_options["env"]["LD_LIBRARY_PATH"].endswith("nvidia/cuda_runtime/lib")
    assert all(options["env"] == launch_options["env"] for _, options in llama.launches)
    assert _option(args, "-fit") == "on"
    assert _option(args, "-fitt") == "820"
    assert _option(args, "-c") == "8192"
    assert "-ngl" not in args
    assert "--no-webui" in args


@pytest.mark.parametrize("devices", ["Available devices:\n  (none)\n", "could not load CUDA runtime\n  CPU: x86_64\n"])
def test_no_gpu_uses_cpu_despite_cuda_diagnostics(llama, caplog, devices):
    llama.devices = devices
    llama.free_mb = 4096
    with llama.server:
        assert llama.server.model_used == "model · CPU"
        assert "CUDA" in llama.server.hint
        assert llama.server.hint in caplog.text
    args, _ = llama.launches[0]
    assert _option(args, "-ngl") == "0"
    assert "-fit" not in args


def test_device_probe_timeout_uses_cpu(llama, caplog):
    llama.device_timeout = True
    with llama.server:
        assert llama.server.model_used == "model · CPU"
        assert "--list-devices" in llama.server.hint
        assert llama.server.hint in caplog.text
    assert _option(llama.launches[0][0], "-ngl") == "0"


def test_unknown_vram_capacity_does_not_launch_fit_with_zero_margin(llama, monkeypatch):
    monkeypatch.setattr(guard, "gpu_memory", lambda: None)
    with llama.server:
        assert llama.server.model_used == "model · CPU"
        assert "VRAM" in llama.server.hint
    args, _ = llama.launches[0]
    assert _option(args, "-ngl") == "0"
    assert "-fitt" not in args


def test_fit_respects_larger_explicit_vram_reserve(llama, monkeypatch):
    monkeypatch.setenv("VTS_VRAM_RESERVE_MB", "1024")
    with llama.server:
        assert _option(llama.launches[0][0], "-fitt") == "1024"


@pytest.mark.parametrize("free_mb,expected_layers", [(2019, 0), (2020, 20), (3819, 20), (3820, 99)])
def test_older_llama_uses_twenty_percent_offload_thresholds(llama, free_mb, expected_layers):
    llama.help_text = "  --no-webui\n"
    llama.free_mb = free_mb
    with llama.server:
        args, _ = llama.launches[0]
        assert _option(args, "-ngl") == str(expected_layers)
        assert "-fit" not in args


@pytest.mark.parametrize("entry,label", [
    (b"offloaded 29/29 layers to GPU\n", "GPU"),
    (b"offloaded 7/29 layers to GPU\n", "частково GPU (7/29)"),
    (b"offloaded 0/29 layers to GPU\n", "CPU"),
    (b"", "GPU (fit)"),
])
def test_device_label_uses_current_launch_log_beyond_tail(llama, entry, label):
    llama.log.write_bytes(b"offloaded 19/29 layers to GPU\n")
    llama.launch_results = [(entry + b"unrelated buffer diagnostics\n" * 200, None)]
    with llama.server:
        assert llama.server.model_used == f"model · {label}"


@pytest.mark.parametrize("phase", ["startup", "chat"])
def test_fit_oom_restarts_on_cpu(llama, phase):
    if phase == "startup":
        llama.launch_results = [(b"CUDA out of memory\n", 1)]
    else:
        llama.chat_results = [summary.error.HTTPError(
            "http://127.0.0.1:8766", 500, "server error", {}, io.BytesIO(b"CUDA out of memory"),
        )]
    with llama.server:
        if phase == "chat":
            assert llama.server.model_used == "model · GPU (fit)"
            assert llama.server.chat([{"role": "user", "content": "test"}], 32) == "done"
        assert llama.server.model_used == "model · CPU"
        assert "Недостатньо відеопам’яті" in llama.server.hint
    assert len(llama.launches) == 2
    first, second = [args for args, _ in llama.launches]
    assert _option(first, "-fit") == "on"
    assert _option(second, "-ngl") == "0"
    assert "-fit" not in second
    assert _option(first, "-c") == _option(second, "-c") == "8192"
