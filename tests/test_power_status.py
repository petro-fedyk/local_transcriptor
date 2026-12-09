"""Power policy detection with fake sysfs and subprocess results."""
from pathlib import Path
import subprocess

import pytest

from voice_to_speech.server import power_status


def _supply(root: Path, name: str, **attributes: str) -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    for attribute, value in attributes.items():
        (directory / attribute).write_text(value)


def _profile_runner(profile: str, returncode: int = 0, gdbus=True):
    def run(command, *, capture_output, text, timeout):
        assert capture_output and text
        assert 0 < timeout <= 1
        if command[0] == "gdbus":
            if not gdbus:
                raise FileNotFoundError("gdbus")
            return subprocess.CompletedProcess(command, returncode, f"(<'{profile}'>,)\n")
        assert command == ["powerprofilesctl", "get"]
        return subprocess.CompletedProcess(command, returncode, f"{profile}\n")
    return run


def test_profile_falls_back_to_powerprofilesctl_without_gdbus(tmp_path):
    root = tmp_path / "supplies"
    _supply(root, "AC", type="Mains", online="1")
    status = power_status(root, profile_path=tmp_path / "missing",
                          runner=_profile_runner("power-saver", gdbus=False), clock=lambda: 0)
    assert status["profile"] == "power-saver" and status["low_power"]


def test_power_saver_profile_takes_precedence_on_ac(tmp_path):
    root = tmp_path / "supplies"
    _supply(root, "AC", type="Mains", online="1")
    _supply(root, "BAT0", type="Battery", status="Charging", capacity="87")
    profile_path = tmp_path / "profile"
    profile_path.write_text("performance")
    assert power_status(root, profile_path=profile_path, runner=_profile_runner("power-saver"),
                        clock=lambda: 0) == {
        "on_ac": True,
        "battery_percent": 87,
        "profile": "power-saver",
        "discharging": False,
        "low_power": True,
    }


def test_any_discharging_battery_triggers_low_power_despite_online_mains(tmp_path):
    root = tmp_path / "supplies"
    _supply(root, "A-incomplete-device", online="1")
    _supply(root, "AC0", type="Mains", online="1")
    _supply(root, "AC1", type="Mains", online="0")
    _supply(root, "BAT0", type="Battery", status="Discharging", capacity="unknown")
    _supply(root, "BAT1", type="Battery", capacity="54")
    _supply(root, "BAT2", type="Battery", status="Charging", capacity="75")
    assert power_status(root, profile_path=tmp_path / "missing-profile",
                        runner=_profile_runner("balanced"), clock=lambda: 0) == {
        "on_ac": True,
        "battery_percent": 54,
        "profile": "balanced",
        "discharging": True,
        "low_power": True,
    }


@pytest.mark.parametrize(("platform", "profile", "low_power"), [
    ("low-power", "power-saver", True),
    ("quiet", "power-saver", True),
    ("balanced", "balanced", False),
    ("performance", "performance", False),
    ("unrecognized", None, False),
    (None, None, False),
])
def test_power_profile_falls_back_to_platform_file(tmp_path, platform, profile, low_power):
    profile_path = tmp_path / "profile"
    if platform is not None:
        profile_path.write_text(platform)

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    assert power_status(tmp_path / "missing-supplies", profile_path=profile_path,
                        runner=timeout, clock=lambda: 0) == {
        "on_ac": None,
        "battery_percent": None,
        "profile": profile,
        "discharging": False,
        "low_power": low_power,
    }


def test_power_status_cache_uses_input_keys_and_returns_a_copy(tmp_path):
    root = tmp_path / "supplies"
    _supply(root, "AC", type="Mains", online="1")
    time = 0
    calls = 0

    def clock():
        return time

    def runner(command, **kwargs):
        nonlocal calls
        calls += command[0] == "gdbus"  # one refresh = one gdbus try (+ its fallback)
        return subprocess.CompletedProcess(command, 1, "")

    profile_path = tmp_path / "profile"
    profile_path.write_text("performance")
    second_profile_path = tmp_path / "second-profile"
    second_profile_path.write_text("quiet")

    status = power_status(root, profile_path=profile_path, runner=runner, clock=clock)
    status["on_ac"] = False
    _supply(root, "AC", online="0")
    time = 9
    assert power_status(root, profile_path=profile_path, runner=runner, clock=clock)["on_ac"] is True
    assert calls == 1

    assert power_status(root, profile_path=second_profile_path, runner=runner, clock=clock)["low_power"]
    assert calls == 2

    time = 11
    assert power_status(root, profile_path=profile_path, runner=runner, clock=clock)["on_ac"] is False
    assert calls == 3
