from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
WIDTH, HEIGHT = 1500, 2000


def page():
    image = np.full((HEIGHT, WIDTH, 3), (236, 240, 242), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, "SAMPLE INVOICE", (120, 190), font, 2.4, (30, 30, 30), 6, cv2.LINE_AA)
    cv2.putText(image, "Not a real document", (120, 260), font, 1.2, (150, 70, 30), 2, cv2.LINE_AA)
    for row in range(14):
        y = 400 + row * 90
        cv2.line(image, (120, y + 28), (WIDTH - 120, y + 28), (190, 190, 190), 2, cv2.LINE_AA)
        cv2.putText(image, f"{row + 1:02d}  Example item", (130, y), font, 1.2, (45, 45, 45), 2, cv2.LINE_AA)
        cv2.putText(image, f"{(row + 3) * 1375:,}", (1130, y), font, 1.2, (45, 45, 45), 2, cv2.LINE_AA)
    cv2.putText(image, "TOTAL  180,125", (880, 1780), font, 1.5, (40, 40, 190), 4, cv2.LINE_AA)
    return image


def soft_mask(points, sigma):
    mask = np.zeros((HEIGHT, WIDTH), np.float32)
    cv2.fillPoly(mask, [np.array(points, np.int32)], 1.0)
    return cv2.GaussianBlur(mask, (0, 0), sigma)


def shade(image, mask, strength):
    ramp = np.linspace(1.0, 0.82, WIDTH, dtype=np.float32)[None, :, None]
    light = ramp * (1.0 - mask[..., None] * np.array(strength, np.float32))
    noise = np.random.default_rng(7).normal(0, 1.5, image.shape)
    return np.clip(image * light + noise, 0, 255).astype(np.uint8)


def main():
    clean = page()
    soft = soft_mask([(700, 0), (WIDTH, 0), (WIDTH, 1500), (1000, 1100)], 70)
    hard = soft_mask([(0, 900), (850, 1250), (700, HEIGHT), (0, HEIGHT)], 12)
    cv2.imwrite(str(HERE / "soft_input.jpg"), shade(clean, soft, (0.42, 0.47, 0.50)), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(HERE / "hard_input.jpg"), shade(clean, hard, (0.50, 0.55, 0.58)), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
