import copy
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from pfp.config import (
    QUICK_FPS,
    QUICK_RESOLUTION,
    QUICK_SPP,
    ConfigError,
    apply_quick,
    load_config,
    parse_config,
    parse_config_yaml,
)

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"


@pytest.fixture
def raw() -> dict[str, Any]:
    """Default config as plain YAML data, safe to mutate."""
    with DEFAULT_CONFIG.open() as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return copy.deepcopy(data)


def set_path(data: dict[str, Any], path: str, value: object) -> None:
    """Set a nested value given a dotted path; numeric parts index lists."""
    *parents, last = path.split(".")
    node: Any = data
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    if last.isdigit():
        node[int(last)] = value
    else:
        node[last] = value


def test_default_config_loads() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.name == "toss_basic"
    assert cfg.seed == 42
    assert cfg.ball.color_rgb == (0.95, 0.45, 0.05)
    assert cfg.cameras.resolution == (640, 480)
    assert [c.name for c in cfg.cameras.cameras] == ["cam_a", "cam_b"]
    assert cfg.cameras.cameras[1].position == (6.0, 0.3, 1.6)
    assert cfg.render.variants == ("llvm_ad_rgb", "scalar_rgb")
    assert isinstance(cfg.cameras.cameras[0].up[0], float)


def test_apply_quick_overrides_only_speed_settings() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    quick = apply_quick(cfg)
    assert quick.cameras.resolution == QUICK_RESOLUTION
    assert quick.cameras.fps == QUICK_FPS
    assert quick.render.spp == QUICK_SPP
    assert quick.cameras.cameras == cfg.cameras.cameras
    assert quick.ball == cfg.ball
    assert cfg.render.spp == 16  # original untouched


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("ball.radius", 0.0, "ball.radius: must be > 0"),
        ("ball.mass", -1.0, "ball.mass: must be > 0"),
        ("ball.color_rgb", [1.2, 0.0, 0.0], "ball.color_rgb: components must be in [0, 1]"),
        ("ball.color_rgb", [1.0, 0.0], "ball.color_rgb: expected a list of 3 numbers"),
        ("launch.velocity", [1.0, "x", 0.0], "launch.velocity[1]: expected a number"),
        ("launch.position", [0.0, float("nan"), 0.0], "launch.position[1]: must be finite"),
        ("sim.timestep", 0.0, "sim.timestep: must be > 0"),
        ("sim.duration", 0.0001, "sim.duration: must exceed sim.timestep"),
        ("cameras.fps", 0, "cameras.fps: must be > 0"),
        ("cameras.resolution", [640, 0], "cameras.resolution: expected [W, H]"),
        ("cameras.resolution", [640.0, 480], "cameras.resolution: expected [W, H]"),
        ("cameras.list.0.fov_deg", 180, "cameras.list[0].fov_deg: must be in (0, 180)"),
        ("cameras.list.0.look_at", [1.0, -5.0, 1.6], "cameras.list[0].look_at: must differ"),
        ("cameras.list.1.up", [-5.0, -0.3, -0.1], "cameras.list[1].up: must be non-zero and not"),
        ("cameras.list.1.up", [0, 0, 0], "cameras.list[1].up: must be non-zero"),
        ("cameras.list.1.up", [-5.0, -0.3, -0.1 + 1e-8], "cameras.list[1].up: must be non-zero"),
        ("cameras.list.1.name", "cam_a", "cameras.list: camera names must be unique"),
        ("cameras.list.1.name", "../x", "cameras.list[1].name: start with a letter"),
        ("cameras.list.1.name", "..", "cameras.list[1].name: start with a letter"),
        ("name", ".", "name: start with a letter"),
        ("render.integrator", "dirrect", "render.integrator: must be one of direct, path"),
        ("ball.mass", 10**400, "ball.mass: too large"),
        ("sim.duration", 0.02, "sim.duration: gives 2 frame(s) at cameras.fps=60"),
        ("sim.timestep", 0.02, "sim.timestep: must not exceed the camera frame period"),
        ("render.variants", [], "render.variants: expected a non-empty list"),
        ("render.integrator", "", "render.integrator: expected a non-empty string"),
        ("render.spp", 0, "render.spp: must be >= 1"),
        ("render.spp", 4.0, "render.spp: expected an integer"),
        ("render.light_intensity", -1.0, "render.light_intensity: must be >= 0"),
        ("render.ambient", -0.1, "render.ambient: must be >= 0"),
        ("sensor.noise_sigma", -1.0, "sensor.noise_sigma: must be >= 0"),
        ("detect.min_area_px", 0, "detect.min_area_px: must be >= 1"),
        ("detect.min_area_px", True, "detect.min_area_px: expected an integer"),
        ("seed", -1, "seed: must be >= 0"),
        ("name", "", "name: expected a non-empty string"),
        ("ball", [1, 2], "ball: expected a mapping"),
    ],
)
def test_invalid_values_are_rejected(
    raw: dict[str, Any], path: str, value: object, message: str
) -> None:
    set_path(raw, path, value)
    with pytest.raises(ConfigError, match=re.escape(message)):
        parse_config(raw)


def test_missing_field_is_named(raw: dict[str, Any]) -> None:
    del raw["sim"]["duration"]
    with pytest.raises(ConfigError, match=r"sim\.duration: missing required field"):
        parse_config(raw)


@pytest.mark.parametrize("section", ["", "render"])
def test_unknown_field_is_rejected(raw: dict[str, Any], section: str) -> None:
    (raw[section] if section else raw)["sppp"] = 4
    with pytest.raises(ConfigError, match="unknown field"):
        parse_config(raw)


def test_fewer_than_two_cameras_rejected(raw: dict[str, Any]) -> None:
    raw["cameras"]["list"] = raw["cameras"]["list"][:1]
    with pytest.raises(ConfigError, match="at least 2 cameras"):
        parse_config(raw)


def test_yaml_exponent_string_gets_a_hint(tmp_path: Path) -> None:
    text = DEFAULT_CONFIG.read_text().replace("timestep: 0.0005", "timestep: 5e-4")
    path = tmp_path / "cfg.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match="with a dot and a sign"):
        load_config(path)


def test_apply_quick_rejects_too_few_frames(raw: dict[str, Any]) -> None:
    raw["sim"]["duration"] = 0.04  # 3 frames at 60 fps, 2 at 30 fps
    cfg = parse_config(raw)
    with pytest.raises(ConfigError, match="gives 2 frame"):
        apply_quick(cfg)


def test_non_string_unknown_key_rejected(raw: dict[str, Any]) -> None:
    raw["ball"][True] = 1
    with pytest.raises(ConfigError, match=r"ball: unknown field\(s\) True"):
        parse_config(raw)


def test_duplicate_yaml_key_rejected(tmp_path: Path) -> None:
    text = DEFAULT_CONFIG.read_text().replace("  spp: 16\n", "  spp: 16\n  spp: 2\n")
    path = tmp_path / "cfg.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match="duplicate key 'spp'"):
        load_config(path)


def test_invalid_yaml_rejected(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("name: [unclosed\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)


def test_yaml_text_parses_like_the_file() -> None:
    assert parse_config_yaml(DEFAULT_CONFIG.read_text()) == load_config(DEFAULT_CONFIG)


def test_invalid_yaml_text_names_its_source() -> None:
    with pytest.raises(ConfigError, match=r"^exp\.yaml: invalid YAML"):
        parse_config_yaml("name: [unclosed\n", "exp.yaml")


def test_exponent_hint_only_for_exponent_strings(raw: dict[str, Any]) -> None:
    raw["render"]["light_intensity"] = "inf"
    with pytest.raises(ConfigError) as info:
        parse_config(raw)
    assert "exponent" not in str(info.value)


def test_non_mapping_document_rejected() -> None:
    with pytest.raises(ConfigError, match="config: expected a mapping"):
        parse_config([1, 2, 3])
