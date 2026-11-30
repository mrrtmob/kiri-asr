"""Command line: kiri-asr transcribe --model DIR file1.wav [file2.wav ...]"""
import argparse
import json
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kiri-asr", description="Kiri ASR: real-time Khmer speech recognition")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transcribe", help="transcribe audio files")
    t.add_argument("files", nargs="+", help="audio files (wav, flac, ogg, mp3)")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="model folder (*.onnx and tokens.txt)")
    src.add_argument("--hub", help="Hugging Face repo id to download the model from")
    t.add_argument("--precision", choices=["fp32", "int8"], default="fp32",
                   help="fp32 (default) or int8 (quantised: smaller and faster)")
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--decoding-method", choices=["greedy_search", "modified_beam_search"], default="greedy_search")
    t.add_argument("--blank-penalty", type=float, default=0.0,
                   help="0 = off; 1.5 with modified_beam_search drops fewer characters")
    t.add_argument("--provider", default="cpu", help="onnxruntime provider: cpu, cuda, coreml")
    t.add_argument("--segments", action="store_true", help="split at pauses and print one line per segment")
    t.add_argument("--live", action="store_true", help="show the transcript growing as audio is fed")
    t.add_argument("--json", action="store_true", help="one JSON object per file")
    args = p.parse_args(argv)

    from .recognizer import KiriASR, download_model

    kwargs = dict(precision=args.precision, num_threads=args.threads, decoding_method=args.decoding_method,
                  blank_penalty=args.blank_penalty,
                  provider=args.provider, endpointing=args.segments)
    try:
        asr = KiriASR(args.model or download_model(args.hub, args.precision), **kwargs)
    except (FileNotFoundError, ValueError, ImportError) as e:
        print(f"kiri-asr: {e}", file=sys.stderr)
        return 2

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
            print(json.dumps(dict(file=f, text=r.text, duration=round(r.duration, 3), rtf=round(r.rtf, 4),
                                  segments=[dict(start=round(s.start, 2), end=round(s.end, 2), text=s.text)
                                            for s in r.segments]), ensure_ascii=False))
        elif args.segments:
            print(f"# {f}")
            for s in r.segments:
                print(f"[{s.start:7.2f} - {s.end:7.2f}] {s.text}")
        else:
            print(f"{f}\t{r.text}" if len(args.files) > 1 else r.text)
    return status


if __name__ == "__main__":
    sys.exit(main())
