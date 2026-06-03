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


def test_features_and_resampling():
    """The built-in audio front end: sizes are right and feeding in pieces changes nothing."""
    import numpy as np

    from kiri_asr.model.features import OnlineFbank, fbank
    from kiri_asr.model.resample import Resampler

    rng = np.random.default_rng(0)
    x = (rng.standard_normal(16000) * 0.1).astype(np.float32)
    whole = fbank(x)
    assert whole.shape == (100, 80) and np.isfinite(whole).all()          # 1 s -> 100 frames of 80 bands
    f = OnlineFbank()
    pieces = np.concatenate([f.feed(x[i:i + 777]) for i in range(0, len(x), 777)] + [f.flush()])
    assert np.allclose(pieces, whole, atol=1e-5)

    t = np.arange(48000) / 48000
    tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32)                  # 1 kHz at 48 kHz
    r = Resampler(48000, 16000)
    y = np.concatenate([r.feed(tone[i:i + 1000]) for i in range(0, len(tone), 1000)] + [r.flush()])
    assert len(y) == 16000
    expected = np.sin(2 * np.pi * 1000 * np.arange(16000) / 16000)
    assert np.abs(y[200:-200] - expected[200:-200]).max() < 1e-2           # still a clean 1 kHz tone
