"""kiri-asr: real-time Khmer speech recognition (Kiri ASR, community version)."""
from .recognizer import (DEFAULT_REPO, KiriASR, ModelFiles, Result, Segment, Stream, download_model,
                         find_model_files)
from .text import cer, normalize_text
from .words import Word

__version__ = "0.1.0"
__all__ = ["KiriASR", "Stream", "Result", "Segment", "Word", "ModelFiles", "find_model_files",
           "download_model", "DEFAULT_REPO",
           "normalize_text", "cer", "__version__"]
