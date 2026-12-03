from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
from shutil import which

from astropy.coordinates import UnitSphericalRepresentation
import astropy.units as u
import numpy as np
import pytest
from histpy import Histogram
from numpy.testing import assert_allclose

from gdt_response_creator import generate_direction, generate_sky, load_config
from gdt_response_creator.events import Event, Hit, accumulate, open_simulation
from gdt_response_creator.source import source_spectrum

EXAMPLE = Path(__file__).resolve().parents[1] / "docs/examples"
ZENITH = UnitSphericalRepresentation(0 * u.deg, 90 * u.deg)


@pytest.mark.parametrize("model,parameters,expected", [
    ("PowerLaw", [0.3, -1.5, 100], ["PowerLaw", 20, 400, 1.5]),
    ("Band", [0.2, 180, -0.5, -2.4, 100], ["BandFunction", 20, 400, -0.5, -2.4, 120]),
    ("Comptonized", [0.5, 180, -0.6, 80], ["Comptonized", 20, 400, -0.6, 180]),
])
def test_continuum_shape_and_bin_integrals(model, parameters, expected):
    # Independent quadrature of the Cosima spectral shapes, normalized at pivot
    # by the full differential GDT formula, avoids comparing two GDT outputs.
    from scipy.integrate import quad

    edges = [20, 50, 200, 400] * u.keV
    source, flux = source_spectrum({"model": model, "parameters": parameters}, edges)
    name, *args = source.split()
    assert name == expected[0]
    assert_allclose(np.array(args, float), expected[1:])

    def density(x):
        amp, pivot = parameters[0], parameters[-1]
        if model == "PowerLaw":
            return amp * (x / pivot)**parameters[1]
        alpha = parameters[2]
        e0 = parameters[1] / (2 + alpha)
        if model == "Band":
            beta = parameters[3]
            transition = (alpha - beta) * e0
            if x > transition:
                return amp * (transition / pivot)**alpha * np.exp(-transition / e0) * (x / transition)**beta
        return amp * (x / pivot)**alpha * np.exp(-x / e0)

    expected_flux = [quad(density, lo, hi)[0] for lo, hi in zip(edges.value[:-1], edges.value[1:])]
    assert_allclose(flux.to_value(1 / (u.cm**2 * u.s)), expected_flux, rtol=3e-6)


@pytest.mark.parametrize("line,expected", [(20, [7, 0]), (35, [7, 0]), (50, [0, 7])])
def test_mono_source_preserves_energy_first_yaml(line, expected):
    text, flux = source_spectrum({"model": "Mono", "parameters": [line, 7]},
                                 [0.02, 0.05, 0.10] * u.MeV)
    assert text == f"Mono {float(line)}"
    assert_allclose(flux.to_value(1 / (u.cm**2 * u.s)), expected)


@pytest.mark.parametrize("params", [[19, 7], [100, 7], [80, 0]])
def test_mono_source_requires_illuminated_bin(params):
    with pytest.raises(ValueError, match="positive flux and energy inside"):
        source_spectrum({"model": "Mono", "parameters": params}, [20, 50, 100] * u.keV)


def test_weighting_overflow_photopeak_and_variance():
    detectors = {"A": {"channels_kev": [20, 50, 90]}, "B": {"channels_kev": [2, 70]}}
    events = [Event(40, (Hit("A", 40, 40), Hit("other", 3, 3))),
              Event(80, (Hit("B", 30, 30), Hit("A", 140, 140))),
              Event(80, (Hit("A", 12, 12),)), Event(80, ())]
    full, peak = accumulate(events, [20, 60, 120] * u.keV, detectors,
                            [2, 1] / (u.s * u.cm**2), 2 * u.s, np.random.default_rng(1))
    assert_allclose(full["A"].contents.to_value(u.cm**2), [[1/8, 0], [0, 1/4]])
    assert_allclose(full["B"].contents.to_value(u.cm**2), [[0], [1/4]])
    assert_allclose(peak["A"].sumw2.contents.to_value(u.cm**4), [[1/64, 0], [0, 0]])
    assert_allclose(full["A"].sumw2.contents.value, [[1/64, 0], [0, 1/16]])


def test_calibration_and_reproducibility():
    detectors = {
        "A": {"channels_kev": [1, 40, 80, 100], "effects": [
            {"type": "resolution", "coefficients": [.5]}]},
        "B": {"channels_kev": [1, 40, 100], "effects": [
            {"type": "efficiency", "energy_kev": [1, 100], "probability": [0, 0]}]},
    }
    def run():
        events = [Event(80, (Hit("A", 80, 80), Hit("B", 80, 80)))] * 100
        return accumulate(events, [10, 100] * u.keV, detectors,
                          [1] / (u.s * u.cm**2), 1 * u.s, np.random.default_rng(18))
    full, peak = run()
    assert_allclose(full["A"].contents, run()[0]["A"].contents)
    assert_allclose(peak["A"].contents, full["A"].contents)
    assert full["B"].contents.sum().value == 0
    assert np.count_nonzero(full["A"].contents) >= 2


def test_restart_and_source_identity(tmp_path, monkeypatch):
    import gdt_response_creator.generator as generator

    @contextmanager
    def sample(filename, geometry, **kwargs):
        yield 1 * u.s, [Event(60, (Hit("SQD0", 60, 60),))]

    source_files = []
    def run(args, cwd, **kwargs):
        source_files.append((cwd / "simulation.source").read_text())
        (cwd / "events.inc1.id1.sim.gz").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(generator, "open_simulation", sample)
    monkeypatch.setattr(generator, "subprocess", SimpleNamespace(run=run, STDOUT=subprocess.STDOUT))
    config = load_config(EXAMPLE / "example.yaml", ["triggers=1"])
    generate_direction(config, tmp_path / "zenith", ZENITH, seed=42)
    generate_direction(config, tmp_path / "zenith", ZENITH, seed=42)
    assert len(source_files) == 1
    assert "Photons.Beam FarFieldPointSource 0 0" in source_files[0]
    with pytest.raises(FileExistsError):
        generate_direction(config, tmp_path / "zenith", ZENITH, seed=43)
    assert Histogram.open(tmp_path / "zenith/drm.h5", name="SQD0").contents.sum().value > 0

    generate_sky(config, tmp_path / "grid", nside=1, pixels=[3, 5])
    catalog = generate_sky(config, tmp_path / "grid", nside=1)
    assert len(source_files) == 13
    from gdt.core.response import InstrumentResponse
    with InstrumentResponse.open(catalog / "irf.h5") as response:
        assert response.npix == 12
        assert_allclose(response.get_drm("SQD0", pix=3).matrix,
                        Histogram.open(tmp_path / "grid/pixel-3/drm.h5", name="SQD0").contents.value)

    # A changed bin integral invalidates old products even with the same YAML.
    def revised_integral(specification, energy):
        tokens, flux = source_spectrum(specification, energy)
        return tokens, 1.001 * flux

    monkeypatch.setattr(generator, "source_spectrum", revised_integral)
    with pytest.raises(FileExistsError):
        generate_sky(config, tmp_path / "grid", nside=1)
    assert len(source_files) == 13


def test_partial_run_never_marked_complete(tmp_path, monkeypatch):
    import gdt_response_creator.generator as generator
    monkeypatch.setattr(generator.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    with pytest.raises(RuntimeError, match="Cosima failed"):
        generate_direction(load_config(EXAMPLE / "example.yaml"), tmp_path / "zenith", ZENITH)
    assert not (tmp_path / "zenith").exists()


@pytest.mark.skipif(not os.environ.get("MEGALIB"), reason="requires activated MEGAlib")
def test_recorded_cosima_stream():
    pytest.importorskip("ROOT")
    with open_simulation(Path(__file__).parent / "data/recorded.sim.gz",
                         EXAMPLE / "geometry/BurstCube.geo.setup") as (duration, iterator):
        events = list(iterator)
    assert len(events) == 30
    assert duration.to_value(u.s) == pytest.approx(.041783815)
    assert events[0].incident_kev == pytest.approx(292.177)
    assert events[0].hits[0][0] == "SQD3"
    assert events[0].hits[0][1] == pytest.approx(292.17727)


@pytest.mark.skipif(not os.environ.get("MEGALIB") or not which("cosima"), reason="requires activated Cosima")
def test_live_simulation(tmp_path):
    pytest.importorskip("ROOT")
    config = load_config(EXAMPLE / "example.yaml", ["triggers=30"])
    path = generate_direction(config, tmp_path / "direction", ZENITH, seed=42)
    areas = [Histogram.open(path / "drm.h5", name=det).contents.value for det in config["detectors"]]
    assert sum(np.sum(matrix) for matrix in areas) > 0
    for det, full in zip(config["detectors"], areas):
        peak = Histogram.open(path / "drm_peak.h5", name=det).contents.value
        assert np.all(peak <= full)
