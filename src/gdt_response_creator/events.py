"""Streaming MEGAlib input and detector response accumulation."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import fsum, ulp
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
            outside the configured response. These hits have passed native
            geometry noise, threshold, and event-trigger selection.
        deposits_kev (dict, optional): Original deposits in keV, grouped by
            detector before native readout selection. For constructed events,
            omitting this field uses the original energies in ``hits``.
        has_energy_loss (bool): The simulation records positive energy in a
            guard ring, passive material, or an escaping particle. An
            instrumented guard ring is an optional readout around the main
            sensitive region and can serve as a veto. Default is False.
    """

    incident_kev: float
    hits: tuple[Hit, ...]
    deposits_kev: dict[str, tuple[float, ...]] | None = None
    has_energy_loss: bool = False


def _has_energy_loss(event):
    # Cosima reports guard-ring readout and energy left in passive material
    # separately. Both account for energy outside the main detector pulse.
    if event.GetGuardRingEnergy() > 0 or event.GetEnergyDepositNotSensitiveMaterial() > 0:
        return True
    for index in range(event.GetNIAs()):
        interaction = event.GetIAAt(index)
        if str(interaction.GetProcess()) == "ESCP" and interaction.GetMotherEnergy() > 0:
            return True
    return False


@contextmanager
def open_simulation(filename, geometry, *, seed=1, geometry_noise=True):
    """Open a native Cosima simulation as a context manager.

    Args:
        filename (str or pathlib.Path): Cosima ASCII event file, optionally
            compressed. The photopeak rounding allowance in :func:`accumulate`
            uses Cosima's default fixed-decimal text format.
        geometry (str or pathlib.Path): Geomega setup used by the simulation.
        seed (int, optional): ROOT random seed for geometry noise. Default is 1.
        geometry_noise (bool, optional): Apply the detector noise defined in the
            geometry while reading hits. Default is True.

    Yields:
        tuple: Observation duration as an Astropy quantity in seconds and an
        iterator of :class:`Event` objects. Consume the stream inside the
        ``with`` block while the native file is open.

    Raises:
        ValueError: The file is binary, the geometry cannot be loaded, a hit
            cannot be assigned to a detector, or the native event IDs do not
            match between truth and readout.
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

    def hits_from(event):
        for index in range(event.GetNHTs()):
            hit = event.GetHTAt(index)
            detector = detector_geometry.GetDetector(hit.GetOriginalPosition())
            if not detector:
                raise ValueError(f"Unmapped detector at hit {index} in {filename}")
            yield str(detector.GetName()), hit

    def next_event(reader, noise, analyze):
        detector_geometry.ActivateNoising(noise)
        event = reader.GetNextEvent(analyze)
        if event:
            # MFileEventsSim transfers ownership of each new event to its caller.
            ROOT.SetOwnership(event, True)
        return event

    # Noise can remove an HT during parsing, and native trigger analysis can
    # clear all readout hits. Read the same event before and after these steps.
    with ExitStack() as files:
        truth_reader = ROOT.MFileEventsSim(detector_geometry)
        readout_reader = ROOT.MFileEventsSim(detector_geometry)
        for reader in (truth_reader, readout_reader):
            if not reader.Open(str(filename)):
                raise OSError(f"Unable to open {filename}")
            files.callback(reader.Close)
        if truth_reader.IsBinary():
            raise ValueError("Expected a Cosima ASCII event file with original hit energies")
        clock = readout_reader.GetObservationTime()
        duration = clock.GetInternalSeconds() * u.s + clock.GetInternalNanoSeconds() * u.ns
        ROOT.gRandom.SetSeed(int(seed))

        def events():
            while True:
                truth = next_event(truth_reader, noise=False, analyze=False)
                readout = next_event(readout_reader, noise=geometry_noise, analyze=True)
                if not truth and not readout:
                    return
                if not truth or not readout or truth.GetID() != readout.GetID():
                    raise ValueError(f"Cosima truth and readout event IDs differ in {filename}")
                deposits = defaultdict(list)
                for name, hit in hits_from(truth):
                    deposits[name].append(hit.GetOriginalEnergy())
                hits = tuple(Hit(name, hit.GetOriginalEnergy(), hit.GetEnergy())
                             for name, hit in hits_from(readout))
                yield Event(truth.GetICEnergy(), hits,
                            {name: tuple(values) for name, values in deposits.items()},
                            has_energy_loss=_has_energy_loss(truth))

        yield duration.to(u.s), events()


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


# Cosima's default ASCII output rounds IA incident energy to 3 decimal
# places and HT deposited energy to 5 decimal places, in keV.
_HALF_INCIDENT_STEP = 0.0005
_HALF_DEPOSIT_STEP = 0.000005


def _photopeak_detector(event):
    if event.has_energy_loss:
        return None
    deposits = event.deposits_kev
    if deposits is None:
        deposits = defaultdict(list)
        for name, deposited, _ in event.hits:
            deposits[name].append(deposited)

    # A positive deposit in another detector proves the photon shared its
    # energy, even if the incident-energy rounding interval covers the loss.
    occupied = [name for name, values in deposits.items()
                if any(value > _HALF_DEPOSIT_STEP for value in values)]
    if len(occupied) != 1:
        return None
    name = occupied[0]
    values = deposits[name]
    total = fsum(values)
    # Half of the last stored digit for each operand, plus floating-point
    # roundoff for the sum and its comparison at a rounding boundary.
    allowance = (_HALF_INCIDENT_STEP + len(values) * _HALF_DEPOSIT_STEP
                 + ulp(total) + ulp(event.incident_kev))
    return name if abs(total - event.incident_kev) <= allowance else None


def accumulate(events, energy, detectors, flux, duration, rng, *, expected_events=None):
    """Accumulate triggered hits into full and photopeak response matrices.

    Each detector contributes at most one count per event. Sum its hit
    readout energies after native geometry processing. Apply the configured
    effects in order to this pulse, then apply the channel threshold and
    bin its calibrated energy. A rejected pulse contributes no count.
    Photopeak selection requires full deposition in a single detector before
    readout. Positive energy recorded in another detector, in a guard ring,
    in passive material, or escaping the geometry excludes the event from
    the photopeak. The energy comparison allows for rounding in Cosima's
    default ASCII output (0.0005 keV for the incident photon and 0.000005 keV
    per deposit) and floating-point roundoff. Each incident-energy row is
    normalized by the simulated fluence in that bin.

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
        incident, measured, photopeak = np.asarray(pending[name]).T
        full[name].fill(incident * u.keV, measured * u.keV)
        mask = photopeak.astype(bool)
        if mask.any():
            peak[name].fill(incident[mask] * u.keV, measured[mask] * u.keV)
        pending[name].clear()

    count = 0
    for count, event in enumerate(events, start=1):
        readouts = defaultdict(list)
        for name, _, measured in event.hits:
            if name in full:
                readouts[name].append(measured)

        peak_detector = _photopeak_detector(event)
        for name, values in readouts.items():
            measured = fsum(values)
            for effect in effects[name]:
                measured = effect(measured, rng)
                if measured is None:
                    break
            lo, hi = limits[name]
            if measured is None or measured < lo:
                continue
            pending[name].append((event.incident_kev, min(measured, hi), name == peak_detector))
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
