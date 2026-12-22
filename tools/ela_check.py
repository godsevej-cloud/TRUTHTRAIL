import os
import numpy as np
from PIL import Image, ImageChops, ImageEnhance


def check_ela(image_path: str, quality: int = 90) -> dict:
    """Performs Error Level Analysis (ELA) to spot edited or spliced regions."""
    original = Image.open(image_path).convert("RGB")
    temp_path = "temp_ela.jpg"

    # Re-save the image at a known JPEG quality
    original.save(temp_path, "JPEG", quality=quality)
    resaved = Image.open(temp_path)

    # Compute pixel-by-pixel difference
    diff = ImageChops.difference(original, resaved)
    diff_array = np.asarray(diff, dtype=np.float32)

    mean_error = float(diff_array.mean())
    max_error = float(diff_array.max())

    # Clean up the temporary file
    os.remove(temp_path)

    # Simple heuristic: unusually high local variance or mean error can indicate edits
    suspicious = mean_error > 8.0 or (max_error - mean_error) > 60.0

    return {
        "tool": "ela_check",
        "suspicious": suspicious,
        "mean_error": round(mean_error, 2),
        "max_error": round(max_error, 2),
        "reason": (
            f"ELA mean error is {mean_error:.2f} (max {max_error:.2f}). "
            + ("Elevated error levels suggest possible editing or heavy re-compression."
               if suspicious else "Compression error levels look uniform.")
        )
    }


if __name__ == "__main__":
    print("ELA Check:", check_ela("sample_data/reposted.jpg"))
