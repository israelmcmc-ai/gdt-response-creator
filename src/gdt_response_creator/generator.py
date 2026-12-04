"""Far-field simulations for individual directions and HEALPix catalogs."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import fcntl
import json
import os
import re
import subprocess

from astropy.coordinates import SkyCoord, UnitSphericalRepresentation
import astropy.units as u
import healpy as hp
import numpy as np
from yayc import Configurator

from .events import accumulate, open_simulation
from .source import source_spectrum, write_source

__all__ = ["generate_direction", "generate_sky", "load_config"]

# Bump when response generation changes the scientific meaning of saved products.
_RESPONSE_ALGORITHM_VERSION = 4


def load_config(filename, overrides=()):
    """Read a Cosima response configuration and apply overrides in order.

    Args:
        filename (str or pathlib.Path): YAML configuration file. Relative
            geometry paths are resolved against its parent directory.
        overrides (iterable of str, optional): yayc assignments such as
            ``'triggers=300'`` or ``'spectrum:parameters=[0.01, -1, 100]'``.

    Returns:
        yayc.Configurator: Configuration accepted by :func:`generate_direction`
        and :func:`generate_sky`.
    """
    config = Configurator.open(filename)
    for value in overrides:
        config.override(value)
    return config


def _setup(config):
    geometry = config.absolute_path(config["geometry"]).resolve(strict=True)
    energy = u.Quantity(config["photon_edges_kev"], u.keV)
    detectors = config["detectors"]
    if not detectors:
        raise ValueError("Configure at least one detector")
    grids = [energy.value]
    for name, detector in detectors.items():
        if not isinstance(name, str) or not name or "/" in name:
            raise ValueError("Detector names must be nonempty HDF5 group names")
        grids.append(np.asarray(detector["channels_kev"]))
    for edges in grids:
        if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges))
                or not np.all(np.diff(edges) > 0)):
            raise ValueError("All energy edges must be finite and strictly increasing")
    if energy[0].value <= 0:
        raise ValueError("Incident energies must be positive")
    triggers = config["triggers"]
    if not isinstance(triggers, int) or triggers < 1:
        raise ValueError("triggers must be a positive integer")
    return geometry, energy, detectors


def _geometry_digest(geometry):
    """Fingerprint the setup and its nested Geomega Include files."""
    seen = set()
    digest = sha256()
    def visit(path):
        path = path.resolve()
        if path in seen:
            return
        seen.add(path)
        content = path.read_bytes()
        digest.update(content)
        for line in content.decode().splitlines():
            match = re.match(r"^\s*Include\s+(.+?)\s*(?://.*|#.*)?$", line, re.IGNORECASE)
            if match:
                include = re.sub(r"\$\((\w+)\)", r"${\1}", match[1])
                visit(path.parent / os.path.expandvars(include))
    visit(geometry)
    return digest.hexdigest()


def _signature(config, geometry, flux, **parameters):
    """Identify compatible saved responses for a direction or sky catalog.

    The digest in complete.json lets a repeated job reuse finished products
    only when its inputs and response algorithm match. Version 3 applied the
    configured effects to each hit. Version 4 applies them to one summed
    pulse per detector per event.
    """
    # Include the actual bin fluxes so a change in spectral integration also
    # invalidates both individual directions and assembled catalogs.
    data = {"config": config.dump(sort_keys=True), "geometry_sha256": _geometry_digest(geometry),
            "flux_per_bin": flux.to_value(1 / (u.cm**2 * u.s)).tolist(),
            "version": _RESPONSE_ALGORITHM_VERSION, **parameters}
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@contextmanager
def _destination(path, signature, products):
    """Publish a whole set of files together. Serialize retries of the same job."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / f".{path.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            marker = path / "complete.json"
            if (marker.is_file() and json.loads(marker.read_text())["signature"] == signature
                    and all((path / item).is_file() for item in products)):
                yield None
                return
            raise FileExistsError(
                f"{path} contains incomplete or incompatible response products. "
                "Use a new output directory for this generation."
            )
        with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as staging:
            work = Path(staging)
            yield work
            (work / "complete.json").write_text(json.dumps({"signature": signature}) + "\n")
            work.rename(path)


def generate_direction(config, output, direction, *, seed=1, keep_events=False):
    """Simulate a far-field source and write response matrices for one direction.

    Args:
        config (yayc.Configurator): Simulation settings from :func:`load_config`.
        output (str or pathlib.Path): Directory for this direction. A completed
            simulation with matching inputs can be reused.
        direction (UnitSphericalRepresentation or SkyCoord): Scalar Astropy
            source direction in spacecraft axes. Longitude is azimuth and
            latitude is elevation. A SkyCoord must use GDT's SpacecraftFrame
            and have no physical distance.
        seed (int, optional): Random seed for Cosima and detector effects,
            from 1 through 2³¹ − 1. Default is 1.
        keep_events (bool, optional): Retain the native Cosima event file
            alongside the products. Default is False.

    Returns:
        pathlib.Path: Directory containing ``drm.h5`` (full response) and
        ``drm_peak.h5`` (photopeak response). Each file stores a histpy
        histogram per detector, with area in cm² and both energy axes in keV.

    Raises:
        FileExistsError: The output directory contains incomplete products
            or products generated with different inputs.
        RuntimeError: Cosima failed or did not produce one simulation file.
    """
    if not isinstance(direction, UnitSphericalRepresentation):
        from gdt.core.coords import SpacecraftFrame
        if not isinstance(direction, SkyCoord) or not isinstance(direction.frame, SpacecraftFrame):
            raise TypeError("Use an Astropy far-field direction in the spacecraft frame")
        if direction.distance.unit != u.one:
            raise ValueError("Expected an angular far-field direction")
        direction = direction.data.represent_as(UnitSphericalRepresentation)
    if not direction.isscalar or not np.isfinite([direction.lat.rad, direction.lon.rad]).all():
        raise ValueError("Specify one finite direction")
    if not isinstance(seed, (int, np.integer)) or not 0 < seed < 2**31:
        raise ValueError("seed must be an integer from 1 to 2**31 - 1")
    geometry, energy, detectors = _setup(config)
    spectrum, flux = source_spectrum(config["spectrum"], energy)
    products = ["drm.h5", "drm_peak.h5"]
    signature = _signature(config, geometry, flux, seed=int(seed), longitude=direction.lon.rad,
                           latitude=direction.lat.rad, keep_events=keep_events)
    with _destination(output, signature, products) as work:
        if work is None:
            return Path(output)
        write_source(work / "simulation.source", geometry, config["triggers"], direction, spectrum, flux)
        with (work / "cosima.log").open("w") as log:
            run = subprocess.run(["cosima", "-s", str(seed), "simulation.source"],
                                 cwd=work, stdout=log, stderr=subprocess.STDOUT)
        if run.returncode:
            tail = (work / "cosima.log").read_text(errors="replace").splitlines()[-30:]
            raise RuntimeError("Cosima failed:\n" + "\n".join(tail))
        files = sorted(work.glob("events.inc1.id1.sim*"))
        if len(files) != 1:
            raise RuntimeError(f"Expected one Cosima run file, found {files}")
        # Use a distinct stream for detector effects. The simulation seed is a
        # reproducible part of the identity of each independently runnable pixel.
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        with open_simulation(files[0], geometry, seed=seed,
                             geometry_noise=config.get("geometry_noise", True)) as (duration, events):
            outputs = accumulate(events, energy, detectors, flux, duration, rng,
                                 expected_events=config["triggers"])
        for matrices, filename in zip(outputs, products):
            for name, histogram in matrices.items():
                histogram.write(work / filename, name=name)
        if not keep_events:
            for path in work.glob("events*.sim*"):
                path.unlink()
    return Path(output)


def _pixel_job(pixel, *, config, output, nside, seed, ordering):
    lon, lat = hp.pix2ang(nside, pixel, nest=ordering == "nested", lonlat=True)
    direction = UnitSphericalRepresentation(lon * u.deg, lat * u.deg)
    stream = np.random.default_rng(np.random.SeedSequence([seed, pixel]))
    pixel_seed = int(stream.integers(1, 2**31))
    return generate_direction(config, output / f"pixel-{pixel}", direction, seed=pixel_seed)


def generate_sky(config, output, *, nside, pixels=None, workers=1, seed=1, ordering="ring"):
    """Simulate HEALPix pixel centers in the spacecraft frame.

    Args:
        config (yayc.Configurator): Simulation settings from :func:`load_config`.
        output (str or pathlib.Path): Parent directory for pixel simulations
            and the assembled catalog.
        nside (int): HEALPix resolution. There are ``12 * nside**2`` directions.
        pixels (iterable of int, optional): Zero-based pixel indices in the
            selected ordering. Omit to simulate all pixels, reuse completed
            partitions, and assemble the two catalogs.
        workers (int, optional): Number of parallel simulation processes.
            Default is 1.
        seed (int, optional): Positive master seed. Each pixel gets a
            reproducible stream independent of partitioning and worker count.
        ordering (str, optional): HEALPix pixel ordering, ``'ring'`` (default)
            or ``'nested'``.

    Returns:
        pathlib.Path: With ``pixels`` supplied, the parent output directory.
        For a full sky, the ``catalog`` subdirectory containing ``irf.h5``
        (full response) and ``irf_peak.h5`` (photopeak response). Read either
        file with :meth:`gdt.core.response.InstrumentResponse.open`.

    Raises:
        FileExistsError: An existing pixel or catalog has incomplete products
            or was generated with different inputs.
    """
    if ordering not in ("ring", "nested") or not hp.isnsideok(nside, nest=ordering == "nested"):
        raise ValueError("Specify a valid nside and ring or nested ordering")
    if workers < 1 or seed < 1:
        raise ValueError("workers and seed must be positive")
    npix = hp.nside2npix(nside)
    ids = range(npix) if pixels is None else list(pixels)
    if any(not isinstance(p, (int, np.integer)) or p < 0 or p >= npix for p in ids):
        raise ValueError("Pixel indices must be integers inside the selected grid")
    output = Path(output)
    job = partial(_pixel_job, config=config, output=output, nside=nside,
                  ordering=ordering, seed=seed)
    if workers == 1:
        directories = [job(p) for p in ids]
    else:
        # Spawn isolates ROOT/Geant4 process state from the parent.
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            directories = list(pool.map(job, ids))
    if pixels is not None:
        return output
    from gdt.core.response import InstrumentResponse
    geometry, energy, _ = _setup(config)
    _, flux = source_spectrum(config["spectrum"], energy)
    signature = _signature(config, geometry, flux, nside=nside, seed=seed, ordering=ordering)
    catalog = output / "catalog"
    with _destination(catalog, signature, ("irf.h5", "irf_peak.h5")) as work:
        if work:
            for suffix in ("", "_peak"):
                files = [directory / f"drm{suffix}.h5" for directory in directories]
                with InstrumentResponse.from_drm_files(files, work / f"irf{suffix}.h5", ordering=ordering):
                    pass
    return catalog
