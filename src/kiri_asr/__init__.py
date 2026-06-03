"""kiri-asr: real-time Khmer speech recognition (Kiri ASR, community version)."""
from .text import cer, normalize_text

__version__ = "0.1.0"
__all__ = ["cer", "normalize_text", "__version__"]
