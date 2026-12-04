# gdt-response-creator

Create far-field gamma-ray detector response matrices from Geomega instrument geometry and Cosima Monte Carlo events. The generator accepts a spacecraft direction or a HEALPix grid and writes effective area in cm². Instrument geometry, detector IDs, calibration, and energy edges come from the configuration.

## Install and run

Use Python 3.11 or later on Linux or macOS. Build and activate MEGAlib with Cosima, Geant4 data, ROOT, and PyROOT available to the same Python interpreter. Check that `cosima --help` and `python -c 'import ROOT'` succeed. Installing this checkout selects the coordinated GDT response branch until a released version includes the new InstrumentResponse API.

```sh
python -m pip install -e '.[examples,test]'
gdt-response-creator docs/examples/example.yaml zenith --direction 0 90 --seed 42
gdt-response-creator docs/examples/example.yaml sky-nside-2 --nside 2 --workers 2 --seed 42
```

The angles are spacecraft azimuth and elevation in degrees. Use `--pixels 0 1 2` for a partition and repeat the full-grid command to assemble completed partitions. The seed identifies independent streams per pixel. File locks and atomic directory publication allow concurrent partitions and restarts. A completed direction can be reused with identical inputs. Use a new output directory after changing configuration, geometry, or the underlying simulator/calibration version. Use `--keep-events` for single-direction simulations to retain the raw Cosima output. Each completed direction retains the source file and simulator log.

Open [the creator notebook](docs/examples/create_response.ipynb) from its directory for a complete example using the four-scintillator bc-tools **test geometry**. It runs the simulation, plots full and peak-absorption effective area, then opens and folds an all-sky catalog through GDT.

## Use the Python API

From the checkout root, load the same YAML used by the CLI. One call simulates photons arriving along spacecraft +Z. The other simulates all 48 directions of a spacecraft-frame HEALPix grid at `nside=2`.

```python
import astropy.units as u
from astropy.coordinates import UnitSphericalRepresentation
from gdt_response_creator import generate_direction, generate_sky, load_config

config = load_config("docs/examples/example.yaml")
zenith = UnitSphericalRepresentation(lon=0 * u.deg, lat=90 * u.deg)
direction_dir = generate_direction(config, "zenith", zenith, seed=42)
catalog_dir = generate_sky(config, "sky-nside-2", nside=2, seed=42)
```

### Read a direction and predict counts

After generation, GDT reads these files in an analysis environment with the response branch installed. Open the zenith simulation as a `ResponseMatrix` and fold a power law with photon index −1.5 and amplitude 0.01 photons cm⁻² s⁻¹ keV⁻¹ at 100 keV. The output is a count rate for each measured-energy channel.

```python
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
from gdt.core.response import InstrumentResponse
from gdt.core.spectra.functions import PowerLaw

detector = "SQD0"  # Sensitive detector in the example geometry
model, params = PowerLaw(), [0.01, -1.5, 100.0]
drm = InstrumentResponse.read_drm(Path("zenith") / "drm.h5", detector)
zenith_rates = drm.fold_spectrum(model, params, method="integral")

# Open the full sky, then select a native pixel for the same detector.
with InstrumentResponse.open(Path("sky-nside-2") / "catalog" / "irf.h5") as response:
    table = response.fold_spectrum(model, params, method="integral")
    _, channel_edges = response.energy_edges(detector)
    pixel_rates = table.rates[detector][0]

fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
edges = channel_edges.to_value(u.keV)
ax.stairs(zenith_rates, edges, label="Spacecraft zenith")
ax.stairs(pixel_rates, edges, label="HEALPix pixel 0")
ax.set(xscale="log", xlabel="Measured energy (keV)",
       ylabel="Count rate per channel (counts/s)")
ax.legend()
plt.show()
```

![Predicted SQD0 count rates for a zenith source and a source in pixel 0 of the example HEALPix grid](docs/examples/reader_counts.png)

In the 30–60 keV readout channel the example predicts 82.7 counts/s at zenith and 47.8 counts/s in pixel 0. Multiply a channel rate by the detector's live exposure in seconds to predict its source counts at that direction. To study Monte Carlo uncertainties, open the per-direction histpy histogram as shown in the [worked notebook](docs/examples/create_response.ipynb).

## Simulation inputs and calibration

[yayc](https://pypi.org/project/yayc/) reads the YAML and resolves the geometry relative to its location. Each `--override 'path:key=value'` updates an existing entry. See [the example configuration](docs/examples/example.yaml) for a starting point. Both incident energy edges and detector-specific channel edges are in keV. The YAML continuum parameters are full GDT model vectors, in their standard units, including the pivot. The creator uses the GDT photon integral of each source model to normalize each incident-energy bin. The per-bin flux values are part of the restart signature. Use a fresh output directory for products generated with the previous numerical integrals.

| Source | Parameters, in order |
| --- | --- |
| PowerLaw | Amplitude, photon index, pivot energy |
| Band | Amplitude, peak energy, low index, high index, pivot energy |
| Comptonized | Amplitude, peak energy, index, pivot energy |
| Mono | Line energy, integrated photon flux in ph cm⁻² s⁻¹ |

For Band, Cosima expects the exponential scale E₀ = Epeak / (2 + alpha), negative indices with beta below alpha, and Emin < E₀ ≤ Emax. The generator converts the GDT parameters before writing the source file. A monoenergetic source illuminates one incident-energy row. The creator uses GDT’s `Mono` model to put the full photon flux in the bin that includes the line energy at its lower edge and excludes it at its upper edge. Unilluminated response rows are zero.

For example, these overrides simulate a 120 keV line at 7 photons cm⁻² s⁻¹ in the example geometry. With the supplied energy edges, the populated row covers 120 to 240 keV.

```sh
gdt-response-creator docs/examples/example.yaml line-120 --direction 0 90 --seed 42 \
  --override 'spectrum:model=Mono' --override 'spectrum:parameters=[120, 7]'
```

The creator keeps the YAML order `[energy, flux]`. When calling GDT directly, pass `[flux, energy]`, for example `Mono().integrate([7, 120], (120, 240))`.

By default the MEGAlib reader applies detector noise defined in the geometry. Set `geometry_noise: false` to use original hit energies. Geometry trigger conditions still apply. Each detector may also define an ordered `effects` list. An efficiency curve accepts or rejects individual readout hits by linear interpolation with constant endpoint extrapolation. Resolution draws a Gaussian deviate with relative FWHM equal to the square root of the sum of cᵢ² / Eᶦ, with E in keV. These effects run on each surviving hit before the creator sums the readouts for a detector.

```yaml
effects:
  - {type: efficiency, energy_kev: [10, 100], probability: [0.6, 0.9]}
  - {type: resolution, coefficients: [0.03, 0.8]}
```

## Products and normalization

A direction contains histpy HDF5 files `drm.h5` and `drm_peak.h5`, with one named histogram per configured detector and axes `energy` and `channels`.

- **Full response.** For each triggered event, sum the accepted readout energies separately in each detector. Each detector whose sum reaches its first channel contributes one count in the channel containing that sum. Energies at or above the final channel edge go in the highest channel. A photon that scatters between two detectors can contribute one count to each.
- **Photopeak response.** A detector contributes one count when it passes the same readout selection and absorbs the full incident energy. Its original deposits are summed before readout losses or smearing. A resolvable positive deposit in any other detector, including one outside the configured response, excludes the event from the photopeak. Recorded energy in passive material or a guard ring, or carried away by an escaping particle, also excludes it. For the default Cosima ASCII precision, the incident energy and a sum of *n* deposits can differ by up to 0.0005 + *n* × 0.000005 keV from rounding, plus floating-point roundoff. An energy loss below that allowance can be indistinguishable from full absorption if it also rounds to zero in the detailed loss records. The measured-energy sum determines the output channel.

Each incident-energy row is divided by the simulated fluence in that bin, the incident flux times the simulation duration. Histpy stores the effective area in cm² and the sum of squared event weights after normalization in cm⁴. Regenerate both products in a fresh directory when migrating from the hit-weighted responses.

In the seeded zenith example, 288 of the 300 triggered events produce accepted readouts. Two of those photons register in two detectors, giving 290 detector counts in total. SQD0 records 81 counts, including 69 photopeak counts.

The full-sky products under `catalog/` are `irf.h5` and `irf_peak.h5`. GDT's `InstrumentResponse` writer assembles them in HEALPix order from the completed directions. Open them in a core-only environment with `InstrumentResponse.open(path)`.

## Verification and provenance

Run `python -m pytest` for the scientific and restart tests. The native stream test activates when MEGAlib and PyROOT are available. Its 30 recorded triggers were generated in the example geometry with seed 42, the supplied power law, and a spacecraft-zenith beam. The notebook exercises the complete live simulation.

The method and example geometry originate in [bc-tools](https://gitlab.com/burstcube/bc-tools/-/tree/c849285aca3dbc3788879d4c03a2d9852fca82b2). See [LICENSE](LICENSE).
