"""`smm prebake` subcommand stub.

The recolor cache itself shipped with sub-spec 05; the offline batch-fill
CLI is deferred to a future sub-spec. In the meantime, bumping
`_PROMPT_VERSION` in `src/smm/recolor/pipeline.py` and re-running
`smm reel` warms the cache by side-effect.
"""
from __future__ import annotations

import argparse
import sys


def prebake_cmd(args: argparse.Namespace) -> int:
    print(
        f"error: `smm prebake` is not implemented in v1; "
        f"full implementation deferred to a future sub-spec. "
        f"In the meantime, run `smm reel <script>` and the recolor "
        f"cache fills lazily on first use. "
        f"(received colors file: {args.colors})",
        file=sys.stderr,
    )
    return 2
