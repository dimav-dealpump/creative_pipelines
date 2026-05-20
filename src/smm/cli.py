"""SMM CLI. Subcommands: render, extract, render-source, reel, prebake."""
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
    p_render.add_argument(
        "--speedup", type=float, default=1.0,
        help="Global reel speedup multiplier (1.0=off, max 2.0). "
             "Overrides compositor.speedup in the brief for this render.",
    )

    p_extract = sub.add_parser(
        "extract",
        help="LLM-extract segments+outro from a script + SRT",
    )
    p_extract.add_argument("script", help="Path to script.txt")
    p_extract.add_argument("srt", help="Path to source.srt (SRT cues)")
    p_extract.add_argument("-o", "--out", default=None,
                           help="Output YAML path (default: stdout)")

    p_render_source = sub.add_parser(
        "render-source",
        help="HeyGen render + optional silence trim",
    )
    p_render_source.add_argument("script", help="Path to script.txt")
    p_render_source.add_argument("-o", "--out", required=True,
                                 help="Output run directory")
    p_render_source.add_argument("--avatar", default=None,
                                 help="HeyGen avatar_id (else defaults)")
    p_render_source.add_argument("--voice", default=None,
                                 help="HeyGen voice_id (else defaults)")
    p_render_source.add_argument("--skip-silence-trim", action="store_true",
                                 help="Skip the silence-trim stage")

    p_reel = sub.add_parser("reel",
                            help="End-to-end: text → reel.mp4")
    p_reel.add_argument("script", help="Path to script.txt")
    p_reel.add_argument("-o", "--out", required=True, help="Output mp4 path")
    p_reel.add_argument("--avatar", default=None, help="HeyGen avatar_id")
    p_reel.add_argument("--voice", default=None, help="HeyGen voice_id")
    p_reel.add_argument("--run-dir", default=None,
                        help="Per-run artifact dir (default: derived from script + date)")
    p_reel.add_argument("--skip-silence-trim", action="store_true",
                        help="Bypass the silence-trim stage")
    p_reel.add_argument("--no-cache", action="store_true",
                        help="Re-run every stage even if artifacts exist")
    p_reel.add_argument("--speed", type=float, default=1.0,
                        help="HeyGen speech-rate multiplier (1.0 = no change). "
                             "Honored on TTS-driven avatars; ignored on avatar_iv. "
                             "Stacks multiplicatively with --audio-speedup. "
                             "Changing this against an existing --run-dir needs "
                             "--no-cache to take effect.")
    p_reel.add_argument("--audio-speedup", type=float, default=1.0,
                        help="Post-trim atempo multiplier (1.0 = no change). "
                             "Range [1.0, 2.0]. Deterministic fallback when "
                             "HeyGen --speed is ignored. Stacks multiplicatively "
                             "with --speed. Changing this against an existing "
                             "--run-dir needs --no-cache to take effect.")
    p_reel.add_argument("--clothes-clip", default=None,
                        help="Outro Phase A clothes-flatlay clip "
                             "(default: assets/smm/endcard_clothes.mp4).")
    p_reel.add_argument("--quiz-clip", default=None,
                        help="Outro Phase B chroma'd quiz-card clip "
                             "(default: assets/smm/endcard_quiz.mp4).")
    p_reel.add_argument("--transition-style", default="slides",
                        choices=("slides", "fade"),
                        help="Per-element transition pattern. 'slides' (default, "
                             "matches the FB6 demo): left_card slides left, "
                             "right_card slides right, model_row slides down, "
                             "caption cross-fades. 'fade': all elements cross-fade.")
    p_reel.add_argument("--no-sfx", action="store_true",
                        help="Disable boundary SFX (whoosh) overlay. "
                             "By default SFX is ON and cycles through assets/smm/sfx/whoosh_*.mp3.")
    p_reel.add_argument(
        "--speedup", type=float, default=1.0,
        help="Global reel speedup multiplier (1.0=off, max 2.0). "
             "Persisted into the generated brief.yaml.",
    )

    p_prebake = sub.add_parser("prebake",
                               help="Pre-fill the recolor cache (sub-spec 05; not implemented in v1)")
    p_prebake.add_argument("colors", help="Path to colors.txt (one 'base contrast' per line)")

    # Format-2 (seasonal-portrait reel) — workstream 1 onwards.
    from smm.format2.cli import add_subparser as _format2_add_subparser
    _format2_add_subparser(sub)

    args = parser.parse_args(argv)

    if args.cmd == "render":
        from smm.cli_render import render_cmd
        return render_cmd(args)
    if args.cmd == "extract":
        from smm.cli_extract import extract_cmd
        return extract_cmd(args)
    if args.cmd == "render-source":
        from smm.cli_render_source import render_source_cmd
        return render_source_cmd(args)
    if args.cmd == "reel":
        from smm.cli_reel import reel_cmd
        return reel_cmd(args)
    if args.cmd == "prebake":
        from smm.cli_prebake import prebake_cmd
        return prebake_cmd(args)
    if args.cmd == "format2":
        from smm.format2.cli import format2_cmd
        return format2_cmd(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
