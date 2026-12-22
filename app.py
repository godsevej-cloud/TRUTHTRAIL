import sqlite3
import numpy as np
import streamlit as st
from PIL import Image
from agent import run_truthtrail_agent
from tools.exif_and_hash import compute_phash
from tools.feedback_db import save_feedback, init_db, DB_PATH
from tools.video_check import analyze_video

st.set_page_config(page_title="TruthTrail SOC", layout="wide")

st.title("TruthTrail — Autonomous Disinformation Agent")
st.caption("Adaptive triage: Feedback Memory → Fast Layer (EXIF + pHash) → Heavy Layer (ELA + 2D-FFT + AI Detector)")

tab_inspect, tab_audit = st.tabs(["Inspect Media", "Audit Log (Feedback Memory)"])

with tab_inspect:
    uploaded = st.file_uploader(
        "Upload an image or video to inspect",
        type=["jpg", "jpeg", "png", "mp4", "mov"],
    )

    if uploaded is not None:
        ext = uploaded.name.split(".")[-1].lower()
        is_video = ext in {"mp4", "mov"}

        known_hashes = {}
        try:
            known_hashes["2019_flood_photo"] = compute_phash("sample_data/original.jpg")
        except Exception:
            pass

        if is_video:
            temp_path = f"temp_upload.{ext}"
            with open(temp_path, "wb") as f:
                f.write(uploaded.getbuffer())

            st.video(temp_path)
            with st.spinner("Sampling key frames and running adaptive triage..."):
                vid_res = analyze_video(temp_path, sample_frames=5, known_hashes=known_hashes)

            if "error" in vid_res:
                st.error(vid_res["error"])
            else:
                v1, v2, v3 = st.columns([2, 1, 1])
                with v1:
                    verdict = vid_res["overall_verdict"]
                    if "AUTHENTIC" in verdict:
                        st.success(f"**Verdict:** {verdict}")
                    elif "AI" in verdict or "MISLEADING" in verdict:
                        st.error(f"**Verdict:** {verdict}")
                    else:
                        st.warning(f"**Verdict:** {verdict}")
                with v2:
                    st.metric("Frames Flagged", f"{vid_res['flagged_frames']} / {vid_res['frames_checked']}")
                with v3:
                    st.metric("Total Latency", f"{vid_res['total_latency_ms']} ms")

                st.subheader("Frame-by-Frame Triage")
                st.dataframe(
                    [
                        {
                            "Frame": r["frame"],
                            "Timestamp (s)": r["timestamp_s"],
                            "Verdict": r["verdict"],
                            "Confidence": f"{r['confidence'] * 100:.1f}%",
                            "Latency (ms)": r["latency_ms"],
                        }
                        for r in vid_res["frame_results"]
                    ],
                    use_container_width=True,
                )
        else:
            temp_path = "temp_upload.jpg"
            with open(temp_path, "wb") as f:
                f.write(uploaded.getbuffer())

            with st.spinner("Running adaptive triage agent..."):
                result = run_truthtrail_agent(temp_path, known_hashes=known_hashes)

            # --- TOP VERDICT BANNER ---
            v_col1, v_col2, v_col3 = st.columns([2, 1, 1])
            with v_col1:
                verdict = result["verdict"]
                if "AUTHENTIC" in verdict or "ACCEPTED" in verdict:
                    st.success(f"**Verdict:** {verdict}")
                elif "MISLEADING" in verdict or "AI" in verdict:
                    st.error(f"**Verdict:** {verdict}")
                else:
                    st.warning(f"**Verdict:** {verdict}")
            with v_col2:
                st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
            with v_col3:
                st.metric("Latency", f"{result['latency_ms']} ms")

            st.divider()

            # --- VISUALS & SIGNAL PANEL ---
            left, right = st.columns(2)
            with left:
                st.subheader("Uploaded Media")
                st.image(temp_path, use_container_width=True)

            with right:
                st.subheader("2D-FFT Frequency Spectrum")
                gray = Image.open(temp_path).convert("L").resize((256, 256))
                fshift = np.fft.fftshift(np.fft.fft2(np.asarray(gray, dtype=np.float32)))
                mag = np.log1p(np.abs(fshift))
                mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-6)
                st.image(
                    mag_norm,
                    caption="Log-magnitude 2D-FFT (low freq center, high freq edges)",
                    use_container_width=True,
                )

            # --- TOOL TRACE LOG ---
            st.subheader("Agent Tool Trace")
            st.code("\n".join(result["trace"]), language="text")

            # --- EVIDENCE CARDS ---
            st.subheader("Evidence Details")
            for tool_name, data in result["evidence"].items():
                with st.expander(f"{tool_name.upper()} — {data.get('reason', 'Details')}"):
                    st.json(data)

            # --- HUMAN-IN-THE-LOOP CONTROLS ---
            st.subheader("Reviewer Feedback")
            note = st.text_input(
                "Optional reviewer note (saved with your decision):",
                placeholder="e.g., Confirmed real event photo from local news",
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Accept Verdict", use_container_width=True):
                    save_feedback(result["phash"], result["verdict"], "ACCEPTED", note)
                    st.success("Saved to feedback memory! Check the Audit Log tab to view it.")
            with b2:
                if st.button("Override / Flag for Review", use_container_width=True):
                    save_feedback(result["phash"], result["verdict"], "OVERRIDDEN", note)
                    st.warning("Saved override to feedback memory! Re-upload this image to see Layer 0 catch it.")

with tab_audit:
    st.subheader("Human-in-the-Loop Audit Log")
    st.caption("All reviewer Accept/Override decisions stored in SQLite (`truthtrail.db`) for Layer 0 short-circuiting.")
    init_db()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, created_at, phash, original_verdict, human_action, note FROM reviewer_feedback ORDER BY id DESC"
    ).fetchall()
    conn.close()

    if rows:
        st.dataframe(
            [
                {
                    "ID": r[0],
                    "Timestamp": r[1],
                    "pHash": r[2],
                    "Original Verdict": r[3],
                    "Human Action": r[4],
                    "Note": r[5],
                }
                for r in rows
            ],
            use_container_width=True,
        )
    else:
        st.info("No reviewer feedback logged yet. Accept or override an image verdict in the Inspect Media tab to populate this log.")
