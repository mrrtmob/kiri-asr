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
