"""SMM CLI. Currently exposes only the `render` subcommand;
others land with their respective sub-spec implementations."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="smm", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_render = sub.add_parser("render", help="Render a reel from a brief.yaml")
    p_render.add_argument("brief", help="Path to brief.yaml")
    p_render.add_argument("-o", "--out", required=True, help="Output mp4 path")
    p_render.add_argument("--rebuild-matte", action="store_true",
                          help="Force re-running RVM (ignore cached MOV)")
    p_render.add_argument("--rebuild-overlays", action="store_true",
                          help="Force re-rendering overlay PNGs")
    p_render.add_argument("--legacy-rng", action="store_true",
                          help="Use the legacy shared Random(42) cutout RNG "
                               "(reproduces the original POC byte-equivalent output)")

    args = parser.parse_args(argv)

    if args.cmd == "render":
        from smm.cli_render import render_cmd
        return render_cmd(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
