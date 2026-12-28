import argparse

import cv2
import numpy as np
import onnxruntime as ort

SIDE = 256
SHADING_FLOOR = 0.05


def load(model_path):
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def predict_shading(session, bgr):
    small = cv2.resize(bgr, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    name = session.get_inputs()[0].name
    return session.run(None, {name: small.transpose(2, 0, 1)[None]})[0][0].transpose(1, 2, 0)


def divide_by_shading(bgr, shading):
    height, width = bgr.shape[:2]
    full = np.maximum(cv2.resize(shading, (width, height), interpolation=cv2.INTER_LINEAR), SHADING_FLOOR)
    return np.clip(np.rint(bgr / full), 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Model-only shadow removal, without the C++ post-processing")
    parser.add_argument("model")
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    page = cv2.imread(args.input)
    if page is None:
        raise SystemExit(f"cannot read {args.input}")
    if not cv2.imwrite(args.output, divide_by_shading(page, predict_shading(load(args.model), page))):
        raise SystemExit(f"cannot write {args.output}")


if __name__ == "__main__":
    main()
