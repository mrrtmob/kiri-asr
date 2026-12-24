# Kiri ASR

**Real-time Khmer speech recognition that runs on your own machine.**

Kiri ASR turns Khmer speech into text as it is spoken. It works on a laptop CPU, needs no
GPU, and keeps working offline once the model is downloaded.

This is the **community version**, shared freely for everyone to use and build on. For
production use, the **Pro version** lives at [kiritts.com](https://www.kiritts.com).

- **Model:** [kiritts/kiri-asr-medium](https://huggingface.co/kiritts/kiri-asr-medium) on Hugging Face
- **JavaScript version:** `kiri-asr-js`, the same model in the browser and on Node

```python
from kiri_asr import KiriASR

asr = KiriASR()
print(asr.transcribe("hello.wav").text)
```

## Why Kiri ASR

- **Live transcripts.** Text appears while the person is still speaking, not after the file ends.
- **Runs anywhere.** CPU only. No GPU, no cloud account, no audio leaving your machine.
- **Small and inspectable.** The whole recogniser is a few hundred lines of Python in this
  package, on top of `numpy` and `onnxruntime`. No other speech library underneath.
- **Zero setup.** The model downloads itself the first time and is cached after that.
- **Files or microphone.** One API for recordings, in-memory audio and live streams.
- **Batteries included.** A Python library, a command line tool and a browser test page.
- **Open.** Apache-2.0.

## Install

```bash
pip install .
```

Python 3.9 or newer. To get the browser test page as well:

```bash
pip install '.[ui]'
```

## Quick start

### Transcribe a file

```python
from kiri_asr import KiriASR

asr = KiriASR()                          # downloads the model once, then loads from cache

result = asr.transcribe("meeting.wav")   # wav, flac, ogg or mp3, any sample rate
print(result.text)
print(f"{result.duration:.1f} s of audio, {result.rtf:.2f}x real time")
```

### Watch the transcript grow

```python
for partial in asr.stream_file("meeting.wav"):
    print(partial)
```

### Live audio

Feed audio chunks as they arrive from a microphone, a phone call or a websocket.

```python
stream = asr.create_stream()

for chunk in audio_chunks:               # float32 in [-1, 1] or int16 PCM
    text_so_far = stream.feed(chunk, sample_rate=16000)
    print(text_so_far)

final_text = stream.finish()
```

### Long recordings

Turn on `endpointing` to split the transcript at pauses and get a timestamp for each part.

```python
asr = KiriASR(endpointing=True)

for seg in asr.transcribe("lecture.mp3").segments:
    print(f"[{seg.start:6.1f} - {seg.end:6.1f}]  {seg.text}")
```

### Languages

Khmer is the default. Choose another language with `language`:

```python
asr = KiriASR(language="en")               # "km", "en", "zh" or "vi" ("vn" works too)
```

```bash
kiri-asr transcribe --language zh clip.wav
```

A model repo or folder can hold one folder per language, `km`, `en`, `zh` and `vn`, each laid
out like any model folder. Only the language you ask for is downloaded. `kiri-asr ui` shows a
language picker when it finds these folders. To use a folder on disk, pass it as `model`, or set
`KIRI_ASR_MODELS` to it. The model card states the license of each language.

### Word timestamps

Every result has `words`: each word with the second it starts and ends.

```python
for w in asr.transcribe("clip.wav").words:
    print(f"{w.start:6.2f} {w.end:6.2f}  {w.text}")
```

```text
  0.76   1.32  សំណើម
  1.32   1.60  នៅលើ
  1.60   1.80  ដៃ
```

A live stream has them too: read `stream.words` at any time.

- Khmer is written without spaces between words, so a word splitter decides where each word ends. One is
  built in and needs no other package; you can also call it yourself:
  `kiri_asr.split_words("សួស្តីខ្ញុំឈ្មោះគីរី")` gives `['សួស្តី', 'ខ្ញុំ', 'ឈ្មោះ', 'គីរី']`. To use another
  splitter, pass `KiriASR(word_segmenter=my_function)`, a function from a string to a list of words.
- Times are estimates in 40 ms steps, good for subtitles and for highlighting words as they are spoken.
  Checked with `kiri-asr-medium` on 60 FLEURS Khmer clips against where the sound itself starts and stops: the first word began
  within 0.2 s of the speech in 85 % of clips, and the last word ended within 0.2 s of it in 72 %.
- `segment.tokens` has the raw data: every piece of text with the time the model wrote it.

## Command line

```bash
kiri-asr transcribe clip.wav
```

```bash
kiri-asr transcribe --live clip.wav
```

```bash
kiri-asr transcribe --json --segments lecture.mp3
```

| Flag | What it does |
|---|---|
| `--live` | print the transcript as it grows |
| `--segments` | split at pauses, one line per segment |
| `--words` | one line per word with its start and end time (with `--json`: a `words` list) |
| `--json` | one JSON object per file |
| `--threads N` | CPU threads to use |
| `--model DIR` | use a model folder on disk, or a folder with one model folder per language |
| `--language L` | `km`, `en`, `zh` or `vn`: which language folder to use |
| `--hub user/repo` | download the model from another Hugging Face repo |

## Try it in the browser

```bash
kiri-asr ui
```

This opens `http://localhost:8790` with two tabs: **upload a file**, or **speak into the
microphone** and watch the words appear.

`--port` changes the port and `--no-browser` stops it opening a window. `--host 0.0.0.0`
makes the page reachable from other devices, but browsers only allow the microphone on
`localhost` or over HTTPS.

## Getting the best accuracy

Two settings make the model drop fewer characters. They cost almost no speed.

```python
asr = KiriASR(decoding_method="modified_beam_search", blank_penalty=1.5)
```

```bash
kiri-asr transcribe --decoding-method modified_beam_search --blank-penalty 1.5 clip.wav
```

In our test this lowered the character error rate from 22.2 % to 18.2 %. Your audio may
prefer a slightly different `blank_penalty`; values between 1.0 and 2.0 are worth trying.

## Hotwords

A model has never seen most names, brands and technical terms, so it writes the closest
thing it knows. Give it a list and it will lean towards those words when the audio is close.

```python
asr = KiriASR(
    decoding_method="modified_beam_search",
    hotwords=["គីរី", "KiriTTS", "សៀមរាប"],
)
```

```bash
kiri-asr transcribe --decoding-method modified_beam_search --hotwords-file names.txt clip.wav
```

Hotwords help the model choose between things that sound alike. They cannot make it hear
a word it has no sounds for, and a very long list or a very high score will start writing
listed words that nobody said. Keep the list to the terms you actually expect.

## Options

`KiriASR(model=None, **options)`

| Option | Default | Meaning |
|---|---|---|
| `model` | `None` | nothing: the Kiri ASR model from Hugging Face. Or a local model folder, or a Hugging Face repo id |
| `language` | `None` | `"km"`, `"en"`, `"zh"` or `"vi"`: which folder to use when `model` holds one per language |
| `precision` | `"fp32"` | `"fp32"` for full precision, `"int8"` for a smaller and faster quantised model |
| `num_threads` | `1` | CPU threads |
| `decoding_method` | `"greedy_search"` | `"modified_beam_search"` is more accurate |
| `blank_penalty` | `0.0` | higher values drop fewer characters; see above |
| `hotwords` | `None` | list of words and phrases to lean towards (needs `modified_beam_search`) |
| `hotwords_file` | `""` | the same, as a text file with one entry per line |
| `hotwords_score` | `3.0` | bonus for a complete hotword: `3` gentle, `6` firm |
| `endpointing` | `False` | split the transcript into timed segments at pauses |
| `endpoint_silence` | `1.2` | seconds of silence that end a segment |
| `word_segmenter` | `None` | function that splits Khmer text into words, for word timestamps. Default: the built-in splitter; `False` for none |
| `provider` | `"cpu"` | `"cpu"`, `"cuda"` or `"coreml"` |
| `revision` | `None` | pin a branch, tag or commit of the Hugging Face repo |

## Where the model comes from

With no arguments, Kiri ASR downloads its model from the Hugging Face repo
`kiritts/kiri-asr-medium` (about 265 MB, or 71 MB with `precision="int8"`) and caches it, so later runs start instantly and work offline.

```python
KiriASR()                          # the default model
KiriASR("path/to/model")           # a folder on disk
KiriASR("kiritts/kiri-asr-small")  # the smaller, faster model, or any other Hugging Face repo
```

Set the `KIRI_ASR_REPO` environment variable to change the default repo.

A model folder holds `encoder.onnx`, `decoder.onnx`, `joiner.onnx` and `tokens.txt`, plus
`bpe.model`, which hotwords use to split words exactly as the model was trained to.
Everything about the model itself, including training data, accuracy and limits, is in
its model card on Hugging Face.

## How it works

![Figure 1. Architecture of Kiri ASR: log-mel features, a streaming Zipformer encoder of six stacks, a stateless decoder, a joiner and a search step that feeds each token back](docs/architecture.svg)

Kiri ASR is a streaming transducer. Audio is cut into short frames and described by 80
numbers each. The **encoder** reads those frames 320 ms at a time, keeping a memory of
what it has already heard, and produces one vector for every 40 ms of audio. For each of
those, the **joiner** combines it with a vector from the **decoder**, which summarises the
last two tokens written, and scores every possible next token, including "nothing yet".
A **search** step picks the tokens, and each one it writes is fed back to the decoder.
Because nothing needs to see the end of the recording, text appears while you speak.

Every model size shares this design; sizes differ only in how many layers each encoder
stack has and how wide they are. The default is the medium model, about 66 million
parameters; the small one has about 24 million. Both run faster than real time on one CPU core.

## What is inside

Everything between raw audio and text lives in `kiri_asr/model/`:

| File | Job |
|---|---|
| `resample.py` | converts any sample rate to 16 kHz |
| `features.py` | turns audio into 80-band log-mel features |
| `engine.py` | runs the three ONNX model files chunk by chunk and picks the tokens |
| `hotwords.py` | splits hotwords into the model's tokens and matches them during the search |

Word timestamps are in `kiri_asr/words.py`, and the Khmer word splitter in `kiri_asr/khmer_words.py`
with its data in `kiri_asr/data/khmer_words.json.gz` (1.3 MB).

Dependencies are deliberately few: `numpy`, `onnxruntime`, `soundfile` for reading audio
files, and `huggingface_hub` for the one-time model download. For a locked-down install,
pin them to exact versions with hashes and load the model from a local folder.

## Text helpers

The transcript is plain normalised text: no punctuation, digits as written. To score a
transcript against a reference, normalise both the same way.

```python
from kiri_asr import normalize_text, cer

normalize_text("សួស្តី។  Hello!")        # 'សួស្តី hello'
cer(reference, hypothesis)              # character error rate in percent, spaces ignored
```

## Community and Pro

| | Kiri ASR (this project) | Pro at [kiritts.com](https://www.kiritts.com) |
|---|---|---|
| Where it runs | your own machine | hosted service |
| Cost | free, Apache-2.0 | see kiritts.com |
| Best for | offline use, experiments, building it into your own app | production workloads |

## Development

```bash
pip install -e '.[dev,ui]'
```

```bash
pytest
```

The tests that load a model run only when you point them at one:

```bash
KIRI_ASR_MODEL=path/to/model KIRI_ASR_WAV=clip.wav pytest
```

## License

Apache License 2.0. See [LICENSE](LICENSE).

The license covers the code in this package. Model files have their own terms, stated in
the model card.
