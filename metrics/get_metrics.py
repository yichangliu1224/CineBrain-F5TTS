"""Per-utterance arithmetic means as in the original get_metrics.py."""

from pathlib import Path

from jiwer import cer, wer

from .pairs import pairs, report


def text_metrics(gt_dir, gen_dir, output, expected=None):
    rows = []
    for idx, ref, hyp in pairs(gt_dir, gen_dir, "txt", expected):
        gt, gen = (" ".join(p.read_text(encoding="utf-8").splitlines()) for p in (ref, hyp))
        if not gt.strip():
            raise ValueError(f"Empty reference: {ref}")
        rows.append(dict(id=idx, WER=wer(gt, gen), CER=cer(gt, gen)))
    return report(
        rows, output, "text", {"gt": str(Path(gt_dir).resolve()), "gen": str(Path(gen_dir).resolve())}
    )
