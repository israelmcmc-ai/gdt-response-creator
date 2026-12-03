"""Translate GDT photon spectra to Cosima's far-field source convention."""
from pathlib import Path

import astropy.units as u
import numpy as np
from gdt.core.spectra.functions import Band, Comptonized, Mono, PowerLaw


def source_spectrum(specification, energy):
    """Return Cosima spectrum tokens and integrated photon flux per incident bin.

    The continuum parameters are full GDT parameter vectors (including pivot).
    Mono specifies the line energy in keV and its integrated flux in ph/cm²/s.
    """
    model_name = specification["model"]
    params = np.asarray(specification["parameters"], dtype=float)
    edges = energy.to_value(u.keV)
    low, high = edges[[0, -1]]
    if not np.all(np.isfinite(params)):
        raise ValueError("Spectrum parameters must be finite")
    if model_name == "Mono":
        line, total_flux = params
        if not low <= line < high or total_flux <= 0:
            raise ValueError("Mono needs a positive flux and energy inside the photon bins")
        # YAML and Cosima identify the energy first. GDT line models take
        # integrated photon flux first, followed by line energy.
        model = Mono()
        params = [total_flux, line]
        tokens = ("Mono", line)
    else:
        models = {"PowerLaw": PowerLaw, "Band": Band, "Comptonized": Comptonized}
        if model_name not in models:
            raise ValueError(f"Supported source models are Mono, {', '.join(models)}")
        model = models[model_name]()
        if params.shape != (model.nparams,) or params[0] <= 0 or params[-1] <= 0:
            raise ValueError(f"{model_name} requires {model.nparams} GDT parameters, positive amplitude and pivot")
        if model_name == "PowerLaw":
            tokens = ("PowerLaw", low, high, -params[1])
        else:
            peak, alpha = params[1:3]
            if peak <= 0 or alpha <= -2:
                raise ValueError("Epeak must be positive and the low-energy index above -2")
            if model_name == "Band":
                beta = params[3]
                e0 = peak / (2 + alpha)
                if not beta < alpha < 0 or not low < e0 <= high:
                    raise ValueError("Cosima BandFunction requires beta < alpha < 0 and Emin < E0 <= Emax")
                tokens = ("BandFunction", low, high, alpha, beta, e0)
            else:
                tokens = ("Comptonized", low, high, alpha, peak)
    flux = np.array([model.integrate(params, (a, b)) for a, b in zip(edges[:-1], edges[1:])])
    if not np.all(np.isfinite(flux)) or not np.any(flux > 0):
        raise ValueError("The incident spectrum must have finite positive integrated flux")
    return " ".join(map(str, tokens)), flux / (u.cm**2 * u.s)


def write_source(path, geometry, triggers, direction, spectrum, flux):
    """Write a Cosima input using a spacecraft-frame unit-spherical direction."""
    zenith = 90.0 - direction.lat.to_value(u.deg)
    azimuth = direction.lon.wrap_at(360 * u.deg).to_value(u.deg)
    total_flux = flux.sum().to_value(1 / (u.cm**2 * u.s))
    Path(path).write_text(
        f"Version 1\nGeometry {geometry}\nPhysicsListEM Livermore\n"
        f"StoreSimulationInfo all\nRun Simulation\nSimulation.FileName events\n"
        f"Simulation.Triggers {triggers}\nSimulation.Source Photons\n"
        f"Photons.ParticleType 1\nPhotons.Beam FarFieldPointSource {zenith:.16g} {azimuth:.16g}\n"
        f"Photons.Spectrum {spectrum}\nPhotons.Flux {total_flux:.17g}\n"
    )
