"""CLI --verbatim flag wiring into CreativeBrief."""
from __future__ import annotations

from src.cli import build_parser


def test_parser_accepts_verbatim_flag():
    parser = build_parser()
    args = parser.parse_args([
        "generate",
        "--hook", "Hey",
        "--body", "Body text",
        "--cta", "Act now",
        "--verbatim",
    ])
    assert args.verbatim is True


def test_parser_verbatim_defaults_false():
    parser = build_parser()
    args = parser.parse_args([
        "generate",
        "--brief", "test",
    ])
    assert args.verbatim is False
