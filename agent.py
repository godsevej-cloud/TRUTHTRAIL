import time
from tools.exif_and_hash import check_exif, compute_phash, compare_with_known
from tools.ela_check import check_ela
from tools.fft_check import check_fft
from tools.ai_image_detector import check_ai_image
from tools.feedback_db import lookup_feedback


def run_truthtrail_agent(image_path: str, known_hashes: dict | None = None) -> dict:
    """
    Adaptive triage agent:
    - Layer 0 (Memory): Checks SQLite reviewer_feedback for prior human decisions.
    - Layer 1 (Fast): EXIF + perceptual hash duplicate check. Short-circuits on known reposts.
    - Layer 2 (Heavy): ELA + 2D-FFT + Hugging Face AI-image detector.
    - Conflict rule: Abstained/UNCERTAIN if neural detector disagrees with signal forensics.
    """
    start = time.perf_counter()
    trace = []
    evidence = {}

    # Compute perceptual hash once so both Feedback Memory and Duplicate Check can reuse it
    img_hash = compute_phash(image_path)

    # --- LAYER 0: ACTIVE FEEDBACK MEMORY ---
    prior = lookup_feedback(img_hash)
    if prior:
        evidence["feedback_memory"] = prior
        trace.append(f"[Memory] Matched prior human review: {prior['human_action']} (distance={prior['distance']}/64)")
        if prior["note"]:
            trace.append(f"[Memory] Reviewer note: {prior['note']}")
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        return {
            "verdict": f"REVIEWED ({prior['human_action']})",
            "confidence": 1.0,
            "escalated": False,
            "latency_ms": elapsed,
            "phash": str(img_hash),
            "trace": trace,
            "evidence": evidence,
        }

    # --- LAYER 1: FAST CHECKS ---
    exif_res = check_exif(image_path)
    evidence["exif"] = exif_res
    trace.append(f"[Fast] EXIF check: has_exif={exif_res.get('has_exif')}")

    if known_hashes:
        dup_res = compare_with_known(image_path, known_hashes)
        evidence["duplicate"] = dup_res
        trace.append(f"[Fast] pHash duplicate check: match_found={dup_res.get('match_found')}")

        # Short-circuit if it's a known recycled photo
        if dup_res.get("match_found") and dup_res.get("distance", 99) <= 4:
            elapsed = round((time.perf_counter() - start) * 1000, 1)
            trace.append("[Decision] Short-circuit triggered (known recycled media). Skipping heavy models.")
            return {
                "verdict": "MISLEADING CONTEXT",
                "confidence": 0.90,
                "escalated": False,
                "latency_ms": elapsed,
                "phash": str(img_hash),
                "trace": trace,
                "evidence": evidence,
            }

    # --- LAYER 2: HEAVY FORENSIC ESCALATION ---
    trace.append("[Escalate] No exact duplicate match. Running ELA, 2D-FFT, and AI detector...")

    ela_res = check_ela(image_path)
    evidence["ela"] = ela_res
    trace.append(f"[Heavy] ELA check: suspicious={ela_res['suspicious']} (mean={ela_res['mean_error']})")

    fft_res = check_fft(image_path)
    evidence["fft"] = fft_res
    trace.append(f"[Heavy] 2D-FFT check: anomaly={fft_res['anomaly']} (ratio={fft_res['energy_ratio']})")

    ai_res = check_ai_image(image_path)
    evidence["ai_detector"] = ai_res
    trace.append(f"[Heavy] AI detector: label={ai_res['label']} ({ai_res['confidence']*100:.1f}%)")

    # --- DECISION & CONFLICT RESOLUTION ---
    ai_flagged = ai_res["is_ai_generated"]
    signal_flags = int(ela_res["suspicious"]) + int(fft_res["anomaly"])

    if ai_flagged and signal_flags >= 1:
        verdict = "LIKELY AI / MANIPULATED"
        confidence = round(min(0.99, ai_res["confidence"]), 3)
        trace.append("[Decision] Neural detector and signal forensics agree.")
    elif not ai_flagged and signal_flags == 2:
        verdict = "UNCERTAIN — NEEDS HUMAN REVIEW"
        confidence = 0.50
        trace.append("[Conflict] Neural detector says human, but both ELA and 2D-FFT flagged anomalies.")
    elif ai_flagged and signal_flags == 0:
        verdict = "UNCERTAIN — NEEDS HUMAN REVIEW"
        confidence = 0.55
        trace.append("[Conflict] Neural detector flagged AI, but signal forensics look clean.")
    elif ai_res["confidence"] < 0.65:
        verdict = "UNCERTAIN — LOW CONFIDENCE"
        confidence = ai_res["confidence"]
        trace.append("[Abstain] Classifier confidence falls inside the gray zone.")
    else:
        verdict = "LIKELY AUTHENTIC"
        confidence = round(ai_res["confidence"], 3)
        trace.append("[Decision] All checks align with authentic media.")

    elapsed = round((time.perf_counter() - start) * 1000, 1)
    return {
        "verdict": verdict,
        "confidence": confidence,
        "escalated": True,
        "latency_ms": elapsed,
        "phash": str(img_hash),
        "trace": trace,
        "evidence": evidence,
    }


if __name__ == "__main__":
    known = {"2019_flood_photo": compute_phash("sample_data/original.jpg")}
    result = run_truthtrail_agent("sample_data/reposted.jpg", known_hashes=known)

    print("\n=== TRUTHTRAIL VERDICT ===")
    print(f"Verdict    : {result['verdict']}")
    print(f"Confidence : {result['confidence']}")
    print(f"Escalated  : {result['escalated']}")
    print(f"Latency    : {result['latency_ms']} ms")
    print("\n--- Tool Trace ---")
    for line in result["trace"]:
        print(line)
