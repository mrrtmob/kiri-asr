import pytest

from kiri_asr import cer, normalize_text


def test_normalize():
    assert normalize_text("café") == "café"
    assert normalize_text("សួ​ស្តី") == "សួស្តី"
    assert normalize_text("សួស្តី។  អ្នក , សុខសប្បាយ ទេ?") == "សួស្តី អ្នក សុខសប្បាយ ទេ"
    assert normalize_text("ផ្សេងៗ ១២៣ 45") == "ផ្សេងៗ ១២៣ 45"
    assert normalize_text("Hello, World!") == "hello world"
    assert normalize_text(None) == "" and normalize_text("។ !") == ""


def test_cer():
    assert cer("ក ខ គ", "កខគ។") == 0.0
    assert cer("កខគឃ", "កខគ") == 25.0
    with pytest.raises(ValueError):
        cer("។", "ក")


def test_features():
    """The built-in audio front end: sizes are right and feeding in pieces changes nothing."""
    import numpy as np

    from kiri_asr.model.features import OnlineFbank, fbank

    rng = np.random.default_rng(0)
    x = (rng.standard_normal(16000) * 0.1).astype(np.float32)
    whole = fbank(x)
    assert whole.shape == (100, 80) and np.isfinite(whole).all()          # 1 s -> 100 frames of 80 bands
    f = OnlineFbank()
    pieces = np.concatenate([f.feed(x[i:i + 777]) for i in range(0, len(x), 777)] + [f.flush()])
    assert np.allclose(pieces, whole, atol=1e-5)
