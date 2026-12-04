"""Command line interface."""
import argparse

import astropy.units as u
from astropy.coordinates import UnitSphericalRepresentation

from .generator import generate_direction, generate_sky, load_config

__all__ = ["main"]


def main(argv=None):
    """Generate a direction or catalog and print its output directory.

    Args:
        argv (list of str, optional): Command-line arguments, excluding the
            executable name. Omit to read the current process arguments.
    """
    parser = argparse.ArgumentParser(description="Generate a far-field detector response with Cosima")
    parser.add_argument("config", help="yayc YAML configuration")
    parser.add_argument("output", help="Output directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--direction", type=float, nargs=2, metavar=("AZIMUTH_DEG", "ELEVATION_DEG"))
    mode.add_argument("--nside", type=int, help="HEALPix resolution")
    parser.add_argument("--ordering", choices=("ring", "nested"), default="ring")
    parser.add_argument("--pixels", type=int, nargs="+", help="Process a partition of a HEALPix sky")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--keep-events", action="store_true", help="Retain single-direction simulation events")
    parser.add_argument("--override", action="append", default=[], help="yayc override, e.g. triggers=200")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.override)
    if args.direction:
        if args.pixels or args.workers != 1 or args.ordering != "ring":
            parser.error("Grid options require --nside")
        lon, lat = args.direction
        direction = UnitSphericalRepresentation(lon * u.deg, lat * u.deg)
        result = generate_direction(config, args.output, direction, seed=args.seed, keep_events=args.keep_events)
    else:
        if args.keep_events:
            parser.error("--keep-events requires --direction")
        result = generate_sky(config, args.output, nside=args.nside, pixels=args.pixels,
                              workers=args.workers, seed=args.seed, ordering=args.ordering)
    print(result)


if __name__ == "__main__":
    main()
