from pathlib import Path

from drone.mission_control.common.config import MissionConfig


def test_default_config_loads():
    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    cfg = MissionConfig.from_file(config_path)

    assert cfg.default_mode == "hover"
    assert cfg.links["msp"]["baud"] == 115200
    assert cfg.controllers["attitude"]["kp"] == 0.08
    assert cfg.optical_flow["fov_deg"] == 160.0
