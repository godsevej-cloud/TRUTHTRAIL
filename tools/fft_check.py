import numpy as np
from PIL import Image


def check_fft(image_path: str) -> dict:
    """Computes a 2D-FFT high-to-low frequency energy ratio to flag synthetic anomalies."""
    img = Image.open(image_path).convert("L").resize((256, 256))
    arr = np.asarray(img, dtype=np.float32)

    # 2D FFT shifted so low frequencies are in the center
    f = np.fft.fft2(arr)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    # Measure energy in center (low freq) vs outer ring (high freq)
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    low_energy = float(magnitude[dist <= 30].mean())
    high_energy = float(magnitude[dist > 60].mean())
    ratio = high_energy / (low_energy + 1e-6)

    # Heuristic threshold; calibrate later on a few real vs AI images
    anomaly = ratio > 0.78 or ratio < 0.35

    return {
        "tool": "fft_check",
        "anomaly": anomaly,
        "energy_ratio": round(ratio, 3),
        "reason": (
            f"2D-FFT high/low frequency ratio is {ratio:.3f}. "
            + ("Unusual spectral distribution detected."
               if anomaly else "Spectral energy falloff looks consistent with natural camera optics.")
        ),
    }


if __name__ == "__main__":
    print("FFT Check:", check_fft("sample_data/reposted.jpg"))
