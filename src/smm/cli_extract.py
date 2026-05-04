"""`smm extract` subcommand: script + SRT → segments+outro YAML fragment.

Emits ONLY `segments:` and `outro:` (when present). The orchestrator (sub-spec 07)
combines this with Source/Heygen/Compositor config to write a full Brief.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from smm.extraction import ExtractionError, LLMClient, extract
from smm.heygen.srt import parse_srt
from smm.pantone import load_palette


def _build_default_llm_client() -> LLMClient:
    """Lazy import — keeps the LLM SDK optional for non-extract subcommands.

    Tests monkeypatch this seam to inject a FakeLLMClient.
    """
    from smm.extraction.gemini_client import GeminiClient
    return GeminiClient()


def extract_cmd(args: argparse.Namespace) -> int:
    script_path = Path(args.script)
    if not script_path.exists():
        print(f"error: script file not found: {script_path}", file=sys.stderr)
        return 2

    srt_path = Path(args.srt)
    if not srt_path.exists():
        print(f"error: srt file not found: {srt_path}", file=sys.stderr)
        return 2

    script = script_path.read_text(encoding="utf-8")
    cues = parse_srt(srt_path)
    palette = load_palette()
    llm = _build_default_llm_client()

    try:
        result = extract(script, cues, palette, llm=llm)
    except ExtractionError as e:
        print(f"error: extraction failed: {e}", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        # Last-resort guard: should be unreachable since GeminiClient wraps SDK
        # errors as RuntimeError. Kept so a future LLMClient implementation that
        # forgets the wrap doesn't blow up the user with a traceback.
        print(f"error: unexpected: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    payload: dict = {"segments": [asdict(s) for s in result.segments]}
    if result.outro is not None:
        payload["outro"] = asdict(result.outro)
    out_str = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_str, encoding="utf-8")
    else:
        sys.stdout.write(out_str)
    return 0
