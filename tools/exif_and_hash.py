from PIL import Image, ExifTags
import imagehash


def check_exif(image_path: str) -> dict:
    """Reads hidden camera/software metadata (EXIF) from an image."""
    img = Image.open(image_path)
    raw_exif = img.getexif()

    if not raw_exif:
        return {
            "tool": "exif_check",
            "has_exif": False,
            "reason": "No EXIF metadata found (often stripped by social media or AI generators)."
        }

    # Convert numeric tag IDs into readable names like 'Make', 'Model', 'DateTime'
    readable = {}
    for tag_id, value in raw_exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, tag_id)
        if tag_name in ("Make", "Model", "DateTime", "Software"):
            readable[tag_name] = str(value)

    return {
        "tool": "exif_check",
        "has_exif": True,
        "metadata": readable,
        "reason": f"Found metadata tags: {list(readable.keys())}"
    }


def compute_phash(image_path: str) -> str:
    """Creates a perceptual fingerprint of the image."""
    img = Image.open(image_path)
    return str(imagehash.phash(img))


def compare_with_known(image_path: str, known_originals: dict, threshold: int = 8) -> dict:
    """Compares an image's pHash against a dictionary of known old originals."""
    new_hash = imagehash.phash(Image.open(image_path))

    for old_name, old_hash_str in known_originals.items():
        old_hash = imagehash.hex_to_hash(old_hash_str)
        distance = new_hash - old_hash  # Hamming distance: 0 = identical, smaller = more similar

        if distance <= threshold:
            return {
                "tool": "duplicate_check",
                "match_found": True,
                "matched_original": old_name,
                "distance": int(distance),
                "reason": f"Image visually matches '{old_name}' (distance {distance}/64)."
            }

    return {
        "tool": "duplicate_check",
        "match_found": False,
        "distance": None,
        "reason": "No matching old original found in local index."
    }


# --- Quick Test ---
if __name__ == "__main__":
    # Replace these paths with your actual images inside sample_data/
    original_img = "sample_data/original.jpg"
    reposted_img = "sample_data/reposted.jpg"

    print("1. EXIF Check:", check_exif(reposted_img))

    # Build a tiny fake database of "known old photos"
    known_db = {
        "2019_flood_photo": compute_phash(original_img)
    }

    print("2. Duplicate Check:", compare_with_known(reposted_img, known_db))
