"""Far-field detector-response generation using MEGAlib."""
from .generator import generate_direction, generate_sky, load_config

__all__ = ["generate_direction", "generate_sky", "load_config"]
