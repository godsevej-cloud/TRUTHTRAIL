import os
import tempfile
import cv2
from agent import run_truthtrail_agent


def analyze_video(video_path: str, sample_frames: int = 5, known_hashes: dict | None = None) -> dict:
    """
    Samples evenly spaced frames from a video and runs TruthTrail's
    adaptive image triage agent on each frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": "Could not open video file."}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 1
    duration_sec = round(total_frames / fps, 1)

    if total_frames <= 0:
        cap.release()
        return {"error": "Video has no readable frames."}

    # Pick evenly spaced frame indices
    step = max(1, total_frames // sample_frames)
    indices = [min(i * step, total_frames - 1) for i in range(sample_frames)]

    frame_results = []
    ai_count = 0
    uncertain_count = 0
    total_latency = 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue

            frame_path = os.path.join(tmpdir, f"frame_{idx}.jpg")
            cv2.imwrite(frame_path, frame)

            res = run_truthtrail_agent(frame_path, known_hashes=known_hashes)
            total_latency += res["latency_ms"]

            if "AI" in res["verdict"] or "MISLEADING" in res["verdict"]:
                ai_count += 1
            elif "UNCERTAIN" in res["verdict"]:
                uncertain_count += 1

            frame_results.append({
                "frame": idx,
                "timestamp_s": round(idx / fps, 1),
                "verdict": res["verdict"],
                "confidence": res["confidence"],
                "latency_ms": res["latency_ms"],
                "trace": res["trace"],
            })

    cap.release()

    checked = len(frame_results)
    if checked == 0:
        return {"error": "No frames could be processed."}

    if ai_count >= max(1, checked // 2):
        overall = "LIKELY AI / MANIPULATED VIDEO"
    elif ai_count > 0 or uncertain_count >= max(1, checked // 2):
        overall = "UNCERTAIN — NEEDS HUMAN REVIEW"
    else:
        overall = "LIKELY AUTHENTIC VIDEO"

    return {
        "overall_verdict": overall,
        "duration_s": duration_sec,
        "frames_checked": checked,
        "flagged_frames": ai_count,
        "uncertain_frames": uncertain_count,
        "total_latency_ms": round(total_latency, 1),
        "frame_results": frame_results,
    }
