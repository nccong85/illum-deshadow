import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

METHODS = ("input", "model_only", "full_chain")
METRICS = ("psnr", "ssim", "rmse", "psnr_gain")


def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    top = (2 * ma * mb + 6.5025) * (2 * cov + 58.5225)
    return float((top / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225))).mean())


def rmse(a, b):
    return float(np.sqrt(((a.astype(np.float64) - b) ** 2).mean()))


def psnr(error):
    return float(20 * np.log10(255 / max(error, 1e-6)))


def match_gain(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    gain = (a * b).sum(axis=(0, 1)) / np.maximum((a * a).sum(axis=(0, 1)), 1)
    return np.clip(a * gain, 0, 255)


def score(image, target):
    error = rmse(image, target)
    return dict(psnr=psnr(error), ssim=ssim(image, target), rmse=error, psnr_gain=psnr(rmse(match_gain(image, target), target)))


def run_image(args, path):
    source = cv2.imread(str(path))
    target = cv2.imread(str(args.data / "target" / path.name))
    if source is None or target is None or source.shape != target.shape:
        raise SystemExit(f"bad pair: {path.name}")
    rows = [dict(image=path.name, method="input", **score(source, target))]
    for method in METHODS[1:]:
        out = args.out / f"{path.stem}_{method}.png"
        extra = ["--model-only"] if method == "model_only" else []
        subprocess.run([args.cli, args.model, path, out, *extra], check=True)
        rows.append(dict(image=path.name, method=method, **score(cv2.imread(str(out)), target)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="folder with input/ and target/")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--cli", type=Path, default=Path("build/illum-deshadow"))
    parser.add_argument("--model", type=Path, default=Path("models/illum_deshadow_256.onnx"))
    parser.add_argument("--out", type=Path, default=Path("benchmark/out"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in (args.data / "input").iterdir() if p.suffix.lower() in {".jpg", ".png"})
    if not images:
        raise SystemExit("no images")
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [row for group in pool.map(lambda p: run_image(args, p), images) for row in group]
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["image", "method", *METRICS], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    for method in METHODS:
        chosen = [r for r in rows if r["method"] == method]
        print(f"{method:11s} n={len(chosen)} " + " ".join(f"{m}={np.mean([r[m] for r in chosen]):.4f}" for m in METRICS))


if __name__ == "__main__":
    main()
