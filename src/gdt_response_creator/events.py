"""Streaming MEGAlib input and detector response accumulation."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import os
from typing import NamedTuple

import astropy.units as u
import numpy as np
from histpy import Histogram

__all__ = ["Hit", "Event", "open_simulation", "accumulate"]


class Hit(NamedTuple):
    """One sensitive-volume readout from Geomega.

    Attributes:
        detector (str): Geomega detector name at the original hit position.
        deposited_kev (float): Original energy deposit in keV.
        measured_kev (float): Readout energy in keV, including geometry noise
            when enabled.
    """

    detector: str
    deposited_kev: float
    measured_kev: float


@dataclass(frozen=True)
class Event:
    """One triggered Cosima event.

    Attributes:
        incident_kev (float): Incident photon energy in keV.
        hits (tuple of Hit): All readout hits, including hits in detectors
            outside the configured response.
    """

    incident_kev: float
    hits: tuple[Hit, ...]


@contextmanager
def open_simulation(filename, geometry, *, seed=1, geometry_noise=True):
    """Open a native Cosima simulation as a context manager.

    Args:
        filename (str or pathlib.Path): Cosima event file, optionally compressed.
        geometry (str or pathlib.Path): Geomega setup used by the simulation.
        seed (int, optional): ROOT random seed for geometry noise. Default is 1.
        geometry_noise (bool, optional): Apply the detector noise defined in the
            geometry while reading hits. Default is True.

    Yields:
        tuple: Observation duration as an Astropy quantity in seconds and an
        iterator of :class:`Event` objects. Consume the stream inside the
        ``with`` block while the native file is open.

    Raises:
        ValueError: The geometry cannot be loaded or a hit cannot be assigned
            to a detector.
        OSError: The event file cannot be opened.
    """
    import ROOT

    if "MEGALIB" not in os.environ:
        raise RuntimeError("Activate MEGAlib before reading a Cosima simulation")
    lib = Path(os.environ["MEGALIB"]) / "lib/libMEGAlib.so"
    if ROOT.gSystem.Load(str(lib)) < 0:
        raise RuntimeError(f"Could not load MEGAlib from {lib}")
    ROOT.MGlobal().Initialize()
    detector_geometry = ROOT.MDGeometryQuest()
    if not detector_geometry.ScanSetupFile(str(geometry)):
        raise ValueError(f"Unable to load geometry {geometry}")
    detector_geometry.ActivateNoising(geometry_noise)
    ROOT.gRandom.SetSeed(int(seed))
    simulation = ROOT.MFileEventsSim(detector_geometry)
    if not simulation.Open(str(filename)):
        raise OSError(f"Unable to open {filename}")
    try:
        clock = simulation.GetObservationTime()
        duration = clock.GetInternalSeconds() * u.s + clock.GetInternalNanoSeconds() * u.ns

        def events():
            while event := simulation.GetNextEvent():
                # MFileEventsSim transfers ownership of each new MSimEvent to its caller.
                ROOT.SetOwnership(event, True)
                hits = []
                for index in range(event.GetNHTs()):
                    hit = event.GetHTAt(index)
                    detector = detector_geometry.GetDetector(hit.GetOriginalPosition())
                    if not detector:
                        raise ValueError(f"Unmapped detector at hit {index} in {filename}")
                    hits.append(Hit(str(detector.GetName()), hit.GetOriginalEnergy(), hit.GetEnergy()))
                yield Event(event.GetICEnergy(), tuple(hits))

        yield duration.to(u.s), events()
    finally:
        simulation.Close()


def _calibrations(effects):
    """Compile ordered, optional detector calibrations to simple callables."""
    sequence = []
    for effect in effects:
        if effect["type"] == "efficiency":
            x = np.asarray(effect["energy_kev"], dtype=float)
            y = np.asarray(effect["probability"], dtype=float)
            if (x.ndim != 1 or len(x) < 1 or x.shape != y.shape or
                    not np.all(np.isfinite(x)) or not np.all(np.diff(x) > 0) or
                    not np.all((0 <= y) & (y <= 1))):
                raise ValueError("Efficiency requires increasing energy points and matching probabilities in [0,1]")

            def efficiency(energy, rng, x=x, y=y):
                return energy if rng.random() < np.interp(energy, x, y) else None

            sequence.append(efficiency)
        elif effect["type"] == "resolution":
            coeff = np.asarray(effect["coefficients"], dtype=float)
            if coeff.ndim != 1 or len(coeff) == 0 or not np.all(np.isfinite(coeff)):
                raise ValueError("Resolution coefficients must be a finite vector")

            def resolution(energy, rng, coeff=coeff):
                if energy <= 0:
                    return None
                relative_fwhm = np.sqrt(np.polynomial.polynomial.polyval(1 / energy, coeff**2))
                return rng.normal(energy, energy * relative_fwhm / np.sqrt(8 * np.log(2)))

            sequence.append(resolution)
        else:
            raise ValueError(f"Unknown detector effect {effect['type']}")
    return sequence


def accumulate(events, energy, detectors, flux, duration, rng, *, expected_events=None):
    """Accumulate triggered hits into full and photopeak response matrices.

    Hits receive a weight of 1 divided by the total number of readout hits
    in the event. Photopeak selection uses the original deposit. The channel
    is set by the calibrated readout energy, with overflow in the final channel.
    Each incident-energy row is normalized by the simulated fluence in that bin.

    Args:
        events (iterable of Event): Triggered events from :func:`open_simulation`.
        energy (astropy.units.Quantity): Incident photon bin edges in keV.
        detectors (dict): Detector names mapped to ``channels_kev`` edges and
            an optional ordered ``effects`` list, as in the configuration.
        flux (astropy.units.Quantity): Integrated incident flux in each photon
            bin in photons cm⁻² s⁻¹, with photon counts represented by unity.
        duration (astropy.units.Quantity): Simulated observation time.
        rng (numpy.random.Generator): Random stream for the configured effects.
        expected_events (int, optional): If supplied, verify this many
            triggered events were read, including events with no readout hits.

    Returns:
        tuple of dict: Full and photopeak responses, respectively. Each maps
        detector names to histpy histograms with axes ``energy`` and ``channels``
        in keV, effective areas in cm² and sums of squared weights in cm⁴.
    """
    fluence = (duration * flux).to_value(1 / u.cm**2)
    if not (np.isfinite(duration.to_value(u.s)) and duration > 0 * u.s):
        raise ValueError("Simulation duration must be finite and positive")
    effects, limits, full, peak = {}, {}, {}, {}
    for name, detector in detectors.items():
        channels = u.Quantity(detector["channels_kev"], u.keV)
        effects[name] = _calibrations(detector.get("effects", []))
        limits[name] = (channels[0].value, np.nextafter(channels[-1].value, -np.inf))
        for output in (full, peak):
            output[name] = Histogram([energy, channels], labels=["energy", "channels"], sumw2=True)
    # Fill histpy in batches to amortize named-axis and unit dispatch for long simulations.
    pending = {name: [] for name in detectors}
    def flush(name):
        incident, measured, weights, photopeak = np.asarray(pending[name]).T
        full[name].fill(incident * u.keV, measured * u.keV, weight=weights)
        mask = photopeak.astype(bool)
        if mask.any():
            peak[name].fill(incident[mask] * u.keV, measured[mask] * u.keV, weight=weights[mask])
        pending[name].clear()

    count = 0
    for count, event in enumerate(events, start=1):
        for name, deposited, measured in event.hits:
            if name not in full:
                continue
            for effect in effects[name]:
                measured = effect(measured, rng)
                if measured is None:
                    break
            lo, hi = limits[name]
            if measured is None or measured < lo:
                continue
            photopeak = abs(deposited - event.incident_kev) <= 0.01 + 0.01 * abs(event.incident_kev)
            pending[name].append((event.incident_kev, min(measured, hi), 1 / len(event.hits), photopeak))
            if len(pending[name]) >= 4096:
                flush(name)
    if expected_events is not None and count != expected_events:
        raise ValueError(f"Expected {expected_events} triggered events, read {count}")
    scale = np.divide(1.0, fluence, out=np.zeros_like(fluence), where=fluence > 0)[:, None]
    for name in detectors:
        if pending[name]:
            flush(name)
        for output in (full, peak):
            counts = output[name]
            output[name] = Histogram(counts.axes, contents=counts.contents * scale,
                                     sumw2=counts.sumw2.contents * scale**2, unit=u.cm**2)
    return full, peak
