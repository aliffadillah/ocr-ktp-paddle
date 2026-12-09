"""Evaluasi akurasi per field.

Struktur folder:  samples/<nama>.jpg  +  samples/<nama>.json  (jawaban benar, kunci = nama field)
Jalankan:         PYTHONPATH=. .venv/bin/python scripts/evaluate.py samples
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from app.pipeline import KTPPipeline

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main(folder: str):
    pipe = KTPPipeline()
    ok, tot, review = defaultdict(int), defaultdict(int), defaultdict(int)
    n, t0, wrong = 0, time.time(), []
    for img in sorted(Path(folder).iterdir()):
        gt_path = img.with_suffix(".json")
        if img.suffix.lower() not in EXTS or not gt_path.exists():
            continue
        gt = json.loads(gt_path.read_text())
        pred = pipe.extract(img.read_bytes())["fields"]
        n += 1
        for k, truth in gt.items():
            tot[k] += 1
            got = pred[k]["value"]
            if got == truth:
                ok[k] += 1
            else:
                wrong.append((img.name, k, truth, got, pred[k]["needs_review"]))
            review[k] += pred[k]["needs_review"] and got != truth
    if not n:
        sys.exit("tidak ada pasangan gambar+json")
    print(f"{n} gambar, {(time.time() - t0) / n:.2f} dtk/gambar\n")
    print(f"{'field':20s} {'akurasi':>8s}  salah-tapi-ditandai-review")
    for k in sorted(tot):
        caught = f"{review[k]}/{tot[k] - ok[k]}" if tot[k] > ok[k] else "-"
        print(f"{k:20s} {ok[k] / tot[k]:8.1%}  {caught}")
    print(f"\nTOTAL {sum(ok.values()) / sum(tot.values()):.1%}\n\nKesalahan:")
    for w in wrong:
        print("  %s %s: benar=%r  hasil=%r  review=%s" % w)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples")
