"""Command line: kiri-asr transcribe file1.wav [file2.wav ...]   (--model DIR for a local model)"""
import argparse
import json
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kiri-asr", description="Kiri ASR: real-time Khmer speech recognition")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transcribe", help="transcribe audio files")
    t.add_argument("files", nargs="+", help="audio files (wav, flac, ogg, mp3)")
    src = t.add_mutually_exclusive_group()
    src.add_argument("--model", help="local model folder, or a folder with one model folder per language "
                     "(km, en, zh, vn); default: $KIRI_ASR_MODELS, else the Kiri ASR model from the Hugging Face Hub")
    src.add_argument("--hub", help="another Hugging Face repo id to download the model from")
    t.add_argument("--language", help="km, en, zh or vn: which language folder to use")
    t.add_argument("--precision", choices=["fp32", "int8"], default="fp32",
                   help="fp32 (default) or int8 (quantised: smaller and faster)")
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--decoding-method", choices=["greedy_search", "modified_beam_search"], default="greedy_search")
    t.add_argument("--blank-penalty", type=float, default=0.0,
                   help="0 = off; 1.5 with modified_beam_search drops fewer characters")
    t.add_argument("--hotwords-file", default="", help="text file of words to lean towards, one per line "
                   "(needs --decoding-method modified_beam_search)")
    t.add_argument("--hotwords-score", type=float, default=3.0, help="3 = gentle (default), 6 = firm")
    t.add_argument("--provider", default="cpu", help="onnxruntime provider: cpu, cuda, coreml")
    t.add_argument("--segments", action="store_true", help="split at pauses and print one line per segment")
    t.add_argument("--words", action="store_true",
                   help="print one line per word with its start and end time (with --json: add a words list)")
    t.add_argument("--live", action="store_true", help="show the transcript growing as audio is fed")
    t.add_argument("--json", action="store_true", help="one JSON object per file")
    u = sub.add_parser("ui", help="local web page to test with file upload and the microphone")
    usrc = u.add_mutually_exclusive_group()
    usrc.add_argument("--model", help="local model folder, or a folder with one model folder per language "
                     "(km, en, zh, vn); default: $KIRI_ASR_MODELS, else the Kiri ASR model from the Hugging Face Hub")
    usrc.add_argument("--hub", help="another Hugging Face repo id to download the model from")
    u.add_argument("--language", help="the language to start with: km, en, zh or vn")
    u.add_argument("--precision", choices=["fp32", "int8"], default="fp32",
                   help="fp32 (default) or int8 (quantised: smaller and faster)")
    u.add_argument("--threads", type=int, default=2)
    u.add_argument("--decoding-method", choices=["greedy_search", "modified_beam_search"], default="greedy_search")
    u.add_argument("--blank-penalty", type=float, default=0.0,
                   help="0 = off; 1.5 with modified_beam_search drops fewer characters")
    u.add_argument("--hotwords-file", default="", help="text file of words to lean towards, one per line "
                   "(needs --decoding-method modified_beam_search)")
    u.add_argument("--hotwords-score", type=float, default=3.0, help="3 = gentle (default), 6 = firm")
    u.add_argument("--provider", default="cpu")
    u.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach it from other devices")
    u.add_argument("--port", type=int, default=8790)
    u.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    args = p.parse_args(argv)
    if args.command == "ui":
        args.segments = True   # split at pauses so long microphone sessions stay accurate

    from .recognizer import KiriASR, available_languages, default_repo

    kwargs = dict(precision=args.precision, num_threads=args.threads, decoding_method=args.decoding_method,
                  blank_penalty=args.blank_penalty,
                  hotwords_file=args.hotwords_file, hotwords_score=args.hotwords_score,
                  provider=args.provider, endpointing=args.segments)
    source, language = args.model or args.hub, args.language     # neither: the default Hub model
    languages = available_languages(source) if args.command == "ui" else []
    if "km" in languages and not language:
        language = "km"
    try:
        asr = KiriASR(source, language=language, **kwargs)
    except (FileNotFoundError, ValueError, ImportError) as e:
        print(f"kiri-asr: {e}", file=sys.stderr)
        return 2

    if args.command == "ui":
        from pathlib import Path
        from .ui import serve

        def load(code):                            # each language's model is loaded (or downloaded) when first used
            return KiriASR(source, language=code, **{**kwargs, "hotwords_file": ""})   # the file is for the first language
        try:
            serve(asr, languages=languages, load=load, host=args.host, port=args.port, open_browser=not args.no_browser,
                  model_name=f"{Path(args.model).name if args.model else (args.hub or default_repo())} · {args.precision}"
                             + (f" · blank penalty {args.blank_penalty:g}" if args.blank_penalty else ""))
        except ImportError as e:
            print(f"kiri-asr: {e}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            pass
        return 0

    status = 0
    for f in args.files:
        try:
            if args.live and not args.json:
                for partial in asr.stream_file(f):
                    print(f"\r\033[K{partial}", end="", flush=True)
                print()
                continue
            r = asr.transcribe(f)
        except Exception as e:  # unreadable file: report and go on to the next
            print(f"kiri-asr: {f}: {e}", file=sys.stderr)
            status = 1
            continue
        if args.json:
            out = dict(file=f, text=r.text, duration=round(r.duration, 3), rtf=round(r.rtf, 4),
                       segments=[dict(start=round(s.start, 2), end=round(s.end, 2), text=s.text)
                                 for s in r.segments])
            if args.words:
                out["words"] = [dict(start=w.start, end=w.end, text=w.text) for w in r.words]
            print(json.dumps(out, ensure_ascii=False))
        elif args.words:
            print(f"# {f}")
            for w in r.words:
                print(f"[{w.start:7.2f} - {w.end:7.2f}] {w.text}")
        elif args.segments:
            print(f"# {f}")
            for s in r.segments:
                print(f"[{s.start:7.2f} - {s.end:7.2f}] {s.text}")
        else:
            print(f"{f}\t{r.text}" if len(args.files) > 1 else r.text)
    return status


if __name__ == "__main__":
    sys.exit(main())
