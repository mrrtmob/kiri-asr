"""Model tests run only when KIRI_ASR_MODEL (export folder) and
KIRI_ASR_WAV (a test clip) are set."""
import os

import pytest

from kiri_asr import KiriASR, find_model_files

MODEL = os.environ.get("KIRI_ASR_MODEL")
WAV = os.environ.get("KIRI_ASR_WAV")
needs_model = pytest.mark.skipif(not (MODEL and WAV), reason="set KIRI_ASR_MODEL and KIRI_ASR_WAV")


def test_missing_dir():
    with pytest.raises(FileNotFoundError):
        find_model_files("/no/such/dir")


def test_find_model_files(tmp_path):
    for n in ("encoder-epoch-9-avg-1.onnx", "encoder-epoch-9-avg-1.int8.onnx", "decoder.onnx",
              "decoder.int8.onnx", "joiner.onnx", "joiner.int8.onnx", "tokens.txt"):
        (tmp_path / n).write_text("x")
    assert find_model_files(tmp_path, "int8").encoder.name == "encoder-epoch-9-avg-1.int8.onnx"
    assert find_model_files(tmp_path, "fp32").encoder.name == "encoder-epoch-9-avg-1.onnx"
    assert find_model_files(tmp_path).encoder.name == "encoder-epoch-9-avg-1.onnx"      # fp32 is the default
    (tmp_path / "tokens.txt").unlink()
    with pytest.raises(FileNotFoundError):
        find_model_files(tmp_path)


@needs_model
@pytest.mark.parametrize("precision", ["int8", "fp32"])
def test_transcribe_file_and_array(precision):
    import soundfile as sf

    asr = KiriASR(MODEL, precision=precision)
    r = asr.transcribe(WAV)
    assert r.duration > 0 and r.rtf > 0 and isinstance(r.text, str)
    samples, sr = sf.read(WAV, dtype="int16")
    assert asr.transcribe(samples, sample_rate=sr).text == r.text       # integer PCM input
    assert list(asr.stream_file(WAV))[-1:] in ([r.text], [])            # same final text when streamed
