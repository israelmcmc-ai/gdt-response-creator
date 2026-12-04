import subprocess
import sysconfig
from pathlib import Path
from unittest.mock import Mock, sentinel

from astropy.coordinates import UnitSphericalRepresentation
import astropy.units as u
import pytest

from gdt_response_creator import cli


@pytest.fixture
def backend(monkeypatch):
    load = Mock(return_value=sentinel.config)
    direction = Mock(return_value=Path("products/direction"))
    sky = Mock(return_value=Path("products/catalog"))
    monkeypatch.setattr(cli, "load_config", load)
    monkeypatch.setattr(cli, "generate_direction", direction)
    monkeypatch.setattr(cli, "generate_sky", sky)
    return load, direction, sky


@pytest.mark.parametrize("options, overrides, seed, keep", [
    ([], [], 1, False),
    (["--seed", "37", "--keep-events", "--override", "triggers=10",
      "--override", "triggers=20"], ["triggers=10", "triggers=20"], 37, True),
])
def test_direction(backend, capsys, options, overrides, seed, keep):
    load, direction, sky = backend
    cli.main(["input.yaml", "products", "--direction", "123.25", "-45.5", *options])

    load.assert_called_once_with("input.yaml", overrides)
    direction.assert_called_once()
    config, output, position = direction.call_args.args
    assert config is sentinel.config
    assert output == "products"
    assert isinstance(position, UnitSphericalRepresentation)
    assert position.lon.to_value(u.deg) == pytest.approx(123.25)
    assert position.lat.to_value(u.deg) == pytest.approx(-45.5)
    assert direction.call_args.kwargs == {"seed": seed, "keep_events": keep}
    sky.assert_not_called()
    assert capsys.readouterr().out.strip() == str(direction.return_value)


@pytest.mark.parametrize("options, overrides, pixels, workers, seed, ordering", [
    ([], [], None, 1, 1, "ring"),
    (["--pixels", "5", "2", "--workers", "3", "--ordering", "nested", "--seed", "42",
      "--override", "triggers=50"], ["triggers=50"], [5, 2], 3, 42, "nested"),
])
def test_sky(backend, capsys, options, overrides, pixels, workers, seed, ordering):
    load, direction, sky = backend
    cli.main(["input.yaml", "products", "--nside", "4", *options])

    load.assert_called_once_with("input.yaml", overrides)
    sky.assert_called_once_with(sentinel.config, "products", nside=4, pixels=pixels,
                                workers=workers, seed=seed, ordering=ordering)
    direction.assert_not_called()
    assert capsys.readouterr().out.strip() == str(sky.return_value)


@pytest.mark.parametrize("mode, message", [
    ([], "required"),
    (["--nside", "1", "--direction", "20", "30"], "not allowed"),
    (["--direction", "20", "30", "--pixels", "0"], "require --nside"),
    (["--direction", "20", "30", "--workers", "2"], "require --nside"),
    (["--direction", "20", "30", "--ordering", "nested"], "require --nside"),
    (["--nside", "1", "--keep-events"], "requires --direction"),
])
def test_incompatible_modes(backend, capsys, mode, message):
    _, direction, sky = backend
    with pytest.raises(SystemExit) as exc:
        cli.main(["input.yaml", "products", *mode])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    direction.assert_not_called()
    sky.assert_not_called()


def test_installed_command_help(monkeypatch):
    monkeypatch.delenv("MEGALIB", raising=False)
    command = Path(sysconfig.get_path("scripts")) / "gdt-response-creator"
    result = subprocess.run([command, "--help"], check=True,
                            capture_output=True, text=True)
    assert "--direction" in result.stdout
    assert "--nside" in result.stdout
