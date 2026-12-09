# gdt-response-creator

This package uses [MEGAlib](https://megalibtoolkit.com/) to simulate photons passing through a model of your instrument and build its response. A detector response encodes the effective area and the distribution of measured energies. You can use it to predict the expected counts for a given source position and spectrum. These predictions are used for both localization and spectral fitting.

## What you can do

- Generate a response for one source direction or map the whole sky on an equal-area HEALPix grid.
- Compare the **full response**, which includes all accepted detector signals, with the **photopeak response**, which selects events that deposit the photon’s full energy in one detector.
- Use the saved response with Gamma-ray Data Tools (GDT) to predict count rates in each measured-energy channel for different source spectra. MEGAlib is only needed to generate the response.

## Installation

Use Python 3.11 or later on Linux or macOS. Install and activate MEGAlib with Cosima, Geant4 data, and Python bindings for ROOT. In that environment, check that `cosima --help` runs and `python -c 'import ROOT'` succeeds. [MEGAlib installation guide](https://github.com/zoglauer/megalib#installation)

Install the creator and its tutorial dependencies. The package automatically installs the GDT core revision used to write and read its response catalogs.

```sh
git clone https://github.com/israelmcmc-ai/gdt-response-creator.git
cd gdt-response-creator
python -m pip install -e '.[examples]'
```

Read an all-sky catalog with `InstrumentResponse.open()` from `gdt.core.response.instrument`. Its `grid` provides the response matrix at each simulated direction.

## Tutorial

Simulate a four-detector instrument, plot its effective collecting area across the sky at 100 keV, and predict count rates for a power-law spectrum. [Create and inspect a detector response](docs/examples/create_response.ipynb)

## Provenance

The response-generation method and the tutorial’s test geometry come from the BurstCube project’s bc-tools package. You can supply your own instrument geometry and calibration. [bc-tools source](https://gitlab.com/burstcube/bc-tools/-/tree/c849285aca3dbc3788879d4c03a2d9852fca82b2)
