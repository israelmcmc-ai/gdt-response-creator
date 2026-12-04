from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
from shutil import which
from unittest.mock import Mock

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


def test_detector_weights_overflow_and_fluence_normalization():
    detectors = {"A": {"channels_kev": [20, 50, 90]}, "B": {"channels_kev": [2, 70]}}
    events = [Event(40, (Hit("A", 40, 40),)),
              Event(80, (Hit("B", 30, 30), Hit("A", 50, 140))),
              Event(80, (Hit("A", 12, 12),)), Event(80, ())]
    full, peak = accumulate(events, [20, 60, 120] * u.keV, detectors,
                            [2, 1] / (u.s * u.cm**2), 2 * u.s, np.random.default_rng(1))
    # Both detectors get one count in the 80 keV incident row.
    assert_allclose(full["A"].contents.to_value(u.cm**2), [[1/4, 0], [0, 1/2]])
    assert_allclose(full["B"].contents.to_value(u.cm**2), [[0], [1/2]])
    assert_allclose(peak["A"].sumw2.contents.to_value(u.cm**4), [[1/16, 0], [0, 0]])
    assert_allclose(full["A"].sumw2.contents.value, [[1/16, 0], [0, 1/4]])
    assert_allclose(peak["B"].contents.value, 0)


def test_sum_hits_by_detector_before_threshold_and_channel_assignment():
    detectors = {name: {"channels_kev": [20, 40, 80, 150]} for name in ("A", "B")}
    events = [
        # Two subthreshold readouts reach the inclusive threshold together.
        # Their summed truth is a full-energy deposit in A.
        Event(100, (Hit("A", 45, 8), Hit("A", 55, 12))),
        # A measures 100 keV, but 40 keV of the truth went to B.
        Event(100, (Hit("A", 40, 70), Hit("B", 40, 40), Hit("A", 20, 30))),
        # Counts below threshold in separate detectors cannot be combined.
        Event(100, (Hit("A", 75, 10), Hit("B", 25, 15))),
    ]
    full, peak = accumulate(events, [90, 110] * u.keV, detectors,
                            [1] / (u.s * u.cm**2), 1 * u.s, np.random.default_rng(1))
    assert_allclose(full["A"].contents.value, [[1, 0, 1]])
    assert_allclose(peak["A"].contents.value, [[1, 0, 0]])
    assert_allclose(full["B"].contents.value, [[0, 1, 0]])
    assert_allclose(peak["B"].contents.value, 0)


@pytest.mark.parametrize("edges, expected", [([1, 2], [1]), ([0, 1, 2], [0, 1])])
def test_decimal_readouts_on_threshold_or_channel_boundary(edges, expected):
    # Ten serialized 0.1 keV hits form a single measured 1 keV pulse.
    event = Event(1, (Hit("A", 0.1, 0.1),) * 10)
    full, peak = accumulate([event], [0.5, 2] * u.keV, {"A": {"channels_kev": edges}},
                            [1] / (u.s * u.cm**2), 1 * u.s, np.random.default_rng(1))
    assert_allclose(full["A"].contents.value, [expected])
    assert_allclose(peak["A"].contents.value, [expected])


def test_efficiency_accepts_or_rejects_one_detector_pulse():
    efficiency = {"type": "efficiency", "energy_kev": [20, 40], "probability": [0, 1]}
    detector = {"channels_kev": [5, 25, 50, 100], "effects": [efficiency]}
    detectors = {"A": detector, "B": detector}
    events = [
        Event(100, (Hit("A", 60, 20), Hit("A", 40, 20))),
        Event(100, (Hit("A", 60, 40), Hit("A", 40, 12))),
        Event(100, (Hit("A", 60, 8), Hit("A", 40, 12))),
        # Reject A's 20 keV pulse and accept B's 40 keV pulse in the same event.
        Event(100, (Hit("A", 60, 20), Hit("B", 20, 20), Hit("B", 20, 20))),
    ]
    full, peak = accumulate(events, [90, 110] * u.keV, detectors,
                            [1] / (u.s * u.cm**2), 1 * u.s, np.random.default_rng(1))
    # Full absorption in A for the first three photons. The measured 40
    # and 52 keV pulses are accepted, and the complete 20 keV pulse is rejected.
    assert_allclose(full["A"].contents.value, [[0, 1, 1]])
    assert_allclose(peak["A"].contents.value, [[0, 1, 1]])
    assert_allclose(full["B"].contents.value, [[0, 1, 0]])
    assert_allclose(peak["B"].contents.value, 0)


def test_resolution_then_efficiency_use_the_summed_readout_before_threshold():
    detectors = {"A": {"channels_kev": [60, 75, 100], "effects": [
        {"type": "resolution", "coefficients": [0.5]},
        {"type": "efficiency", "energy_kev": [50, 70], "probability": [0, 1]},
    ]}}
    event = Event(100, (Hit("A", 40, 20), Hit("A", 60, 30)))
    rng = Mock()
    rng.normal.return_value = 70
    rng.random.return_value = 0.5

    full, peak = accumulate([event], [90, 110] * u.keV, detectors,
                            [1] / (u.s * u.cm**2), 1 * u.s, rng)
    # Smear the 50 keV detector readout once. Its resulting 70 keV pulse
    # passes efficiency and the channel threshold. Truth still totals 100 keV.
    sigma = 50 * 0.5 / np.sqrt(8 * np.log(2))
    rng.normal.assert_called_once_with(50, pytest.approx(sigma))
    rng.random.assert_called_once_with()
    assert_allclose(full["A"].contents.value, [[1, 0]])
    assert_allclose(peak["A"].contents.value, [[1, 0]])


def test_truth_includes_deposits_missing_from_geometry_readout():
    detectors = {"A": {"channels_kev": [10, 50, 90]}, "B": {"channels_kev": [10, 50, 90]}}
    readout = (Hit("A", 40, 35),)
    events = [
        # The geometry removed one A hit from readout, but all of its truth
        # was deposited in A. The pulse belongs in the 35 keV channel.
        Event(100, readout, deposits_kev={"A": (40, 60)}),
        # Energy lost in an unconfigured detector precludes a photopeak in A.
        Event(100, readout, deposits_kev={"A": (40,), "other": (60,)}),
        # A fully absorbed photon without an accepted readout yields no pulse.
        Event(100, (), deposits_kev={"B": (100,)}),
    ]
    full, peak = accumulate(events, [90, 110] * u.keV, detectors,
                            [1] / (u.s * u.cm**2), 1 * u.s, np.random.default_rng(1))
    assert_allclose(full["A"].contents.value, [[2, 0]])
    assert_allclose(peak["A"].contents.value, [[1, 0]])
    assert_allclose(full["B"].contents.value, 0)
    assert_allclose(peak["B"].contents.value, 0)


@pytest.mark.parametrize("deposits,other,expected_peak", [
    ((50., 49.999491), 0., 1),  # within 0.0005 + 2 * 0.000005 keV
    ((50., 49.999487), 0., 0),  # falls outside even with two rounded hits
    ((99.999491,), 0., 0),      # same total but only one hit was rounded
    ((100.,), 0.000004, 1),     # indistinguishable from zero at hit precision
    ((100.,), 0.000006, 0),     # a resolved deposit in an unconfigured detector
    ((99.5,), 0., 0),           # incomplete absorption within 1% of 100 keV
])
def test_photopeak_tolerance_tracks_native_energy_precision(deposits, other, expected_peak):
    hits = tuple(Hit("A", energy, energy) for energy in deposits) + (Hit("other", other, other),)
    event = Event(100, hits)
    full, peak = accumulate([event], [90, 110] * u.keV, {"A": {"channels_kev": [10, 120]}},
                            [1] / (u.s * u.cm**2), 1 * u.s, np.random.default_rng(1))
    assert full["A"].contents.value.item() == 1
    assert peak["A"].contents.value.item() == expected_peak


def test_recorded_energy_loss_vetoes_photopeak_despite_rounding():
    # At the file precision this pulse is consistent with full absorption,
    # but the simulation independently recorded energy going elsewhere.
    pulse = (Hit("A", 99.9998, 80),)
    events = [Event(100, pulse), Event(100, pulse, has_energy_loss=True)]
    full, peak = accumulate(events, [90, 110] * u.keV, {"A": {"channels_kev": [10, 120]}},
                            [1] / (u.s * u.cm**2), 1 * u.s, np.random.default_rng(1))
    assert full["A"].contents.value.item() == 2
    assert peak["A"].contents.value.item() == 1


def test_calibration_and_reproducibility():
    detectors = {
        "A": {"channels_kev": [1, 40, 80, 100], "effects": [
            {"type": "resolution", "coefficients": [.5]}]},
        "B": {"channels_kev": [1, 40, 100], "effects": [
            {"type": "efficiency", "energy_kev": [1, 100], "probability": [0, 0]}]},
    }
    def run():
        events = [Event(80, (Hit("A", 80, 80),)), Event(80, (Hit("B", 80, 80),))] * 100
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


@pytest.mark.parametrize("catalog", [False, True], ids=["direction", "catalog"])
@pytest.mark.parametrize("version", [2, 3], ids=["weighted-hits", "per-hit-calibration"])
def test_legacy_response_is_not_reused(tmp_path, monkeypatch, catalog, version):
    import gdt_response_creator.generator as generator

    config = load_config(EXAMPLE / "example.yaml", ["triggers=1"])
    energy = u.Quantity(config["photon_edges_kev"], u.keV)
    _, flux = source_spectrum(config["spectrum"], energy)
    # Match all inputs except the response algorithm used to make the files.
    legacy = {"config": config.dump(sort_keys=True), "version": version,
              "geometry_sha256": generator._geometry_digest(config.absolute_path(config["geometry"])),
              "flux_per_bin": flux.to_value(1 / (u.cm**2 * u.s)).tolist(), "seed": 1}
    if catalog:
        legacy.update(nside=1, ordering="ring")
        # Pixel generation has its own cache check; isolate the assembled catalog.
        monkeypatch.setattr(generator, "generate_direction", lambda config, path, direction, *, seed: path)
        directory = tmp_path / "catalog"
        products = ["irf.h5", "irf_peak.h5"]
    else:
        legacy.update(longitude=ZENITH.lon.rad, latitude=ZENITH.lat.rad, keep_events=False)
        directory = tmp_path / "direction"
        products = ["drm.h5", "drm_peak.h5"]
    directory.mkdir()
    for name in products:
        (directory / name).touch()
    signature = sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    (directory / "complete.json").write_text(json.dumps({"signature": signature}))

    with pytest.raises(FileExistsError):
        if catalog:
            generate_sky(config, tmp_path, nside=1)
        else:
            generate_direction(config, directory, ZENITH)


def test_partial_run_never_marked_complete(tmp_path, monkeypatch):
    import gdt_response_creator.generator as generator
    monkeypatch.setattr(generator.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    with pytest.raises(RuntimeError, match="Cosima failed"):
        generate_direction(load_config(EXAMPLE / "example.yaml"), tmp_path / "zenith", ZENITH)
    assert not (tmp_path / "zenith").exists()


@pytest.mark.skipif(not os.environ.get("MEGALIB"), reason="requires activated MEGAlib")
def test_recorded_cosima_stream():
    pytest.importorskip("ROOT")
    filename = Path(__file__).parent / "data/recorded.sim.gz"
    geometry = EXAMPLE / "geometry/BurstCube.geo.setup"

    def read(*, geometry_noise, seed):
        with open_simulation(filename, geometry, geometry_noise=geometry_noise,
                             seed=seed) as (duration, iterator):
            assert duration.to_value(u.s) == pytest.approx(.041783815)
            return list(iterator)

    reference = read(geometry_noise=False, seed=1)
    assert len(reference) == 30
    assert reference[0].incident_kev == pytest.approx(292.177)
    assert reference[0].hits[0].deposited_kev == pytest.approx(292.17727)
    # The four hit positions in the fixture map to the four scintillators.
    for event_id, detector in [(1, "SQD3"), (2, "SQD1"), (3, "SQD2"), (10, "SQD0")]:
        event = reference[event_id - 1]
        assert event.hits[0].detector == detector
        assert event.deposits_kev[detector] == (event.hits[0].deposited_kev,)
    for event in reference:
        assert sum(len(energies) for energies in event.deposits_kev.values()) == 1
    # These raw SQD0 deposits are below the geometry's 10 keV trigger threshold.
    for event_id, deposit in [(14, 2.36059), (15, 3.46912)]:
        event = reference[event_id - 1]
        assert event.hits == ()
        assert event.deposits_kev["SQD0"] == pytest.approx((deposit,))
    # Positive ESCP mother-particle energies appear in the recorded file at
    # these one-based event IDs (161.842, 32.294 and 347.651 keV).
    assert not reference[0].has_energy_loss
    assert all(reference[i - 1].has_energy_loss for i in (11, 14, 15))

    for seed in (1, 42, 137):
        noisy = read(geometry_noise=True, seed=seed)
        for actual, expected in zip(noisy, reference, strict=True):
            assert actual.incident_kev == expected.incident_kev
            assert actual.deposits_kev == expected.deposits_kev
            assert actual.has_energy_loss == expected.has_energy_loss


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
