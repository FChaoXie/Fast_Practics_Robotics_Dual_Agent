"""Stable role assignment for tests with hard-coded left-arm trajectories."""
from harness import read_cell


def read_test_cell(platform="piper"):
    config, calibration = read_cell(platform)
    if platform == "piper":
        config["aliases"].update(operator="left", observer="rear")
    return config, calibration
