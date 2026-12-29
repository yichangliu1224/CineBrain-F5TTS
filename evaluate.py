"""Evaluate matched test outputs. ASR can run in a separate environment."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("acoustic", "asr", "text"):
        p = subs.add_parser(cmd)
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--expected", type=int, help="Require exactly the IDs from 0 to N-1")
        if cmd == "text":
            p.add_argument("--gt", type=Path, required=True)
            p.add_argument("--gen", type=Path, required=True)
        else:
            p.add_argument("--wav", type=Path, required=True)
        if cmd == "acoustic":
            p.add_argument("--plots", action="store_true")
        if cmd == "asr":
            p.add_argument("--model", default="turbo", help="Whisper tag or local .pt file")
            p.add_argument("--batch-size", type=int, default=16)
            p.add_argument("--gen-only", action="store_true")
    a = parser.parse_args()
    if a.cmd == "acoustic":
        from metrics.compute_metrics import acoustic

        acoustic(a.wav, a.output, a.expected, a.plots)
    elif a.cmd == "asr":
        from metrics.wav2text import transcribe

        transcribe(a.wav, a.output, a.model, a.batch_size, a.expected, a.gen_only)
    else:
        from metrics.get_metrics import text_metrics

        text_metrics(a.gt, a.gen, a.output, a.expected)


if __name__ == "__main__":
    main()
