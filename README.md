# Kiri ASR

**Real-time Khmer speech recognition that runs on your own machine.**

Early work in progress. The text helpers come first; the recogniser follows.

## Text helpers

The transcript is plain normalised text: no punctuation, digits as written. To score a
transcript against a reference, normalise both the same way.

```python
from kiri_asr import normalize_text, cer

normalize_text("សួស្តី។  Hello!")        # 'សួស្តី hello'
cer(reference, hypothesis)              # character error rate in percent, spaces ignored
```

## Development

```bash
pip install -e '.[dev]'
```

```bash
pytest
```

## License

Apache License 2.0. See [LICENSE](LICENSE).

The license covers the code in this package. Model files have their own terms, stated in
the model card.
