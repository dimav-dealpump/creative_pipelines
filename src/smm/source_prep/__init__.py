"""Source-video pre-processing: matting and silence trimming."""
from smm.source_prep.matte import MatteError, matte_image, matte_speaker
from smm.source_prep.silence_trim import (
    TrimError,
    TrimResult,
    trim_silence,
)

__all__ = [
    "MatteError", "matte_image", "matte_speaker",
    "TrimError", "TrimResult", "trim_silence",
]
