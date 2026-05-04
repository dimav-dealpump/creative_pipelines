"""`smm prebake` subcommand stub. Lands with sub-spec 05."""
from __future__ import annotations

import argparse
import sys


def prebake_cmd(args: argparse.Namespace) -> int:
    print(
        f"error: `smm prebake` is not implemented in v1; "
        f"the recolor cache it would fill lands with sub-spec 05. "
        f"(received colors file: {args.colors})",
        file=sys.stderr,
    )
    return 2
