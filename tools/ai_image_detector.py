from PIL import Image
from transformers import pipeline

# Load the pre-trained model once (first run downloads it automatically)
detector = None


def _get_detector():
    global detector
    if detector is None:
        detector = pipeline(
            "image-classification",
            model="umm-maybe/AI-image-detector"
        )
    return detector


def check_ai_image(image_path: str) -> dict:
    """Uses a pre-trained Hugging Face model to estimate if an image is AI-generated."""
    img = Image.open(image_path).convert("RGB")
    pipe = _get_detector()
    results = pipe(img)

    # results looks like: [{'label': 'artificial', 'score': 0.91}, {'label': 'human', 'score': 0.09}]
    top = results[0]
    label = top["label"].lower()
    score = float(top["score"])

    is_ai = label in ("artificial", "ai", "fake") and score >= 0.60

    return {
        "tool": "ai_image_detector",
        "is_ai_generated": is_ai,
        "label": label,
        "confidence": round(score, 3),
        "reason": f"Pre-trained classifier predicts '{label}' with {score * 100:.1f}% confidence."
    }


if __name__ == "__main__":
    print("AI Image Check:", check_ai_image("sample_data/reposted.jpg"))
