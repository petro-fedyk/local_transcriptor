import pytest

from voice_to_speech import server


@pytest.fixture(autouse=True)
def balanced_power_status(monkeypatch):
    """Keep server tests independent of the host's battery and power profile."""
    monkeypatch.setattr(server, "power_status", lambda: {
        "on_ac": True,
        "battery_percent": 80,
        "profile": "balanced",
        "discharging": False,
        "low_power": False,
    })


class QuietHost:
    """Fake host for the resource governor: idle CPU, no pressure, plenty of RAM, no GPU probe."""

    ncpu = 12

    def __init__(self):
        self.ticks = 0

    def proc_stat(self):
        self.ticks += 100
        return self.ticks // 10, self.ticks

    def cgroup_usage_usec(self):
        return None

    def psi(self):
        return {}

    def meminfo(self):
        return {"total_mb": 16000, "available_mb": 12000}

    def swap_used_mb(self):
        return 0

    def gpu(self):
        return None

    def write_cpu_max(self, value):
        return False


@pytest.fixture(autouse=True)
def quiet_resource_host(monkeypatch):
    """Server tests must not read the real host load, PSI, or call nvidia-smi."""
    from voice_to_speech import resources
    monkeypatch.setattr(resources, "default_readers", QuietHost)
    monkeypatch.setattr(resources, "CPU_SAMPLE_GAP_S", 0)


@pytest.fixture(autouse=True)
def roomy_gpu_memory(request, monkeypatch):
    """Model placement tests must not depend on what else is using the real GPU."""
    from voice_to_speech import guard
    if request.module.__name__.endswith("test_guard"):
        return  # these tests exercise gpu_memory() itself with a fake nvidia-smi
    monkeypatch.setattr(guard, "gpu_memory", lambda: {"total_mb": 4096, "free_mb": 3800})
