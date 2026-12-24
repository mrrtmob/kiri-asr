"""Language folders, and the search for models with durations and a decoder with a memory."""
import json

import numpy as np
import pytest

import kiri_asr.recognizer as rec
from kiri_asr.languages import language_code, language_folders
from kiri_asr.model.engine import Recognizer
from kiri_asr.words import build_words


def make(root, name, **config):
    (root / name).mkdir()
    (root / name / "tokens.txt").write_text("<blk> 0\n")
    if config:
        (root / name / "config.json").write_text(json.dumps(config))
    return root / name


def test_language_names():
    assert [language_code(x) for x in ("vn", "Vietnamese", "cn", "EN", "km")] == ["vi", "vi", "zh", "en", "km"]
    with pytest.raises(ValueError, match="Unknown language"):
        language_code("xx")


def test_choose_a_language_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("KIRI_ASR_MODELS", raising=False)
    en, vn = make(tmp_path, "en", languages=["en"]), make(tmp_path, "vn")
    assert language_folders(tmp_path) == {"en": en, "vi": vn}
    assert rec.resolve_language(tmp_path, "vi") == (vn, "vi") == rec.resolve_language(tmp_path, "vn")
    assert rec.resolve_language(tmp_path) == (en, "en")                 # no Khmer here: the first one found
    km = make(tmp_path, "km")
    assert rec.resolve_language(tmp_path) == (km, "km")                 # Khmer is the default
    assert rec.resolve_language(en) == (en, None)                       # one model folder still works as before
    with pytest.raises(FileNotFoundError, match="No Chinese model"):
        rec.resolve_language(tmp_path, "zh")
    with pytest.raises(ValueError, match="No Khmer model in"):
        rec.resolve_language(en, "km")
    monkeypatch.setenv("KIRI_ASR_MODELS", str(tmp_path))
    assert rec.resolve_language(None, "en") == (en, "en")


def test_a_model_with_language_folders_beside_it(tmp_path):
    top = make(tmp_path, "medium", languages=["km", "en"])
    assert rec.resolve_language(top, "en") == (top, "en")               # no folder: the model itself knows English
    en, km = make(top, "en"), make(top, "km")
    assert rec.resolve_language(top, "en") == (en, "en") and rec.resolve_language(top, "km") == (km, "km")
    assert rec.resolve_language(top) == (top, "km")
    assert rec.available_languages(top) == ["km", "en"]
    with pytest.raises(ValueError, match="No Chinese model"):
        rec.resolve_language(top, "zh")


FILES = ["encoder.onnx", "encoder.int8.onnx", "tokens.txt", "config.json", "bpe.model", "README.md", "model.safetensors"]


def test_only_the_chosen_language_is_downloaded(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.utils import filter_repo_objects

    repo, got = FILES + [f"{d}/{f}" for d in ("km", "en", "vn") for f in FILES], []

    def snapshot(repo_id, revision, allow_patterns, ignore_patterns):
        got[:] = sorted(filter_repo_objects(repo, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns))
        for f in got:
            (tmp_path / f).parent.mkdir(exist_ok=True)
            (tmp_path / f).write_text('{"languages": ["km", "en"]}' if f == "config.json" else "{}")
        return str(tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: repo)
    monkeypatch.delenv("KIRI_ASR_MODELS", raising=False)
    monkeypatch.delenv("KIRI_ASR_REPO", raising=False)
    assert rec.resolve_language() == (tmp_path, None)
    assert got == ["bpe.model", "config.json", "encoder.onnx", "tokens.txt"]
    assert rec.resolve_language(None, "vi", "int8") == (tmp_path / "vn", "vi")
    assert got == ["config.json", "vn/bpe.model", "vn/config.json", "vn/encoder.int8.onnx", "vn/tokens.txt"]
    with pytest.raises(ValueError, match="No Chinese model in kiritts/kiri-asr-medium"):
        rec.resolve_language(None, "zh")
    assert got == ["config.json"]                                       # nothing large is fetched first
    assert rec.available_languages() == ["km", "en", "vi"]


def fake(script, frames, method):
    """A recogniser whose joiner answers from script[(frame, tokens so far)] = (token, frames to move on)."""
    r = Recognizer.__new__(Recognizer)
    r.max_active_paths, r.blank_penalty, r.has_durations, r._dec_memory, r.context_size = 4, 0.0, True, 0, 2
    r._decoder_out = lambda toks: np.array([len(toks) - 2], np.float32)

    class S:
        pass
    s = S()
    s.decoding_method, s.context_graph, s.frames_total = method, None, 0
    s.hyps = {(-1, 0): (0.0, 0, None, (), 0)}
    visited = []

    def join(frame, dec):
        logits, dur = np.zeros((len(dec), 4), np.float32), np.zeros((len(dec), 5), np.float32)
        for i, d in enumerate(dec):
            y, n = script.get((s.frames_total, int(d[0])), (0, 1))
            logits[i, y], dur[i, n] = 20, 20
        visited.append(s.frames_total)
        return [logits, dur]
    r._join = join
    for s.frames_total in range(frames):
        r._duration_step(s, np.zeros(1, np.float32))
    best = max(s.hyps.items(), key=lambda kv: kv[1][0])
    return best[0][2:], best[1], visited


@pytest.mark.parametrize("method", ["greedy_search", "modified_beam_search"])
def test_durations(method):
    # frame 0: token 1 and stay; then token 2 and jump to frame 3; there token 3, on to frame 4
    toks, value, visited = fake({(0, 0): (1, 0), (0, 1): (2, 3), (3, 2): (3, 1)}, 6, method)
    assert toks == (1, 2, 3) and value[3] == (0, 0, 3)
    if method == "greedy_search":
        assert visited == [0, 0, 3, 4, 5]                               # frames 1 and 2 are jumped over


def test_a_frame_cannot_write_tokens_for_ever():
    toks, value, _ = fake({(0, n): (1, 0) for n in range(50)}, 1, "greedy_search")
    assert len(toks) == 5 and value[4] == 1


def test_chinese_words_are_characters():
    words = build_words([("用", 0.4), ("i", 0.6), ("Phone", 0.8), ("拍", 1.0), ("，", 1.0), ("好", 1.4)], 0.0, 2.0)
    assert [w.text for w in words] == ["用", "iPhone", "拍，", "好"]
