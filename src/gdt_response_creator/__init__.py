"""Generate far-field detector responses with Cosima and read them with GDT.

Load the simulation settings with :func:`load_config`. Use
:func:`generate_direction` for one spacecraft direction and
:func:`generate_sky` for a HEALPix grid.
"""
from .generator import generate_direction, generate_sky, load_config

__all__ = ["generate_direction", "generate_sky", "load_config"]
