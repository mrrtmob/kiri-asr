from kiri_asr import normalize_text


def test_normalize():
    assert normalize_text("café") == "café"
    assert normalize_text("សួ​ស្តី") == "សួស្តី"
    assert normalize_text("សួស្តី។  អ្នក , សុខសប្បាយ ទេ?") == "សួស្តី អ្នក សុខសប្បាយ ទេ"
    assert normalize_text("ផ្សេងៗ ១២៣ 45") == "ផ្សេងៗ ១២៣ 45"
    assert normalize_text("Hello, World!") == "hello world"
    assert normalize_text(None) == "" and normalize_text("។ !") == ""
