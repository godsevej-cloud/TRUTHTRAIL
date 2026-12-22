import numpy as np
import streamlit as st
from PIL import Image
from agent import run_truthtrail_agent
from tools.exif_and_hash import compute_phash
from tools.feedback_db import save_feedback

st.set_page_config(page_title="TruthTrail SOC", layout="wide")

st.title("TruthTrail — Autonomous Disinformation Agent")
st.caption("Adaptive triage: Feedback Memory → Fast Layer (EXIF + pHash) → Heavy Layer (ELA + 2D-FFT + AI Detector)")

uploaded = st.file_uploader("Upload an image to inspect", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    temp_path = "temp_upload.jpg"
    with open(temp_path, "wb") as f:
        f.write(uploaded.getbuffer())

    known_hashes = {}
    try:
        known_hashes["2019_flood_photo"] = compute_phash("sample_data/original.jpg")
    except Exception:
        pass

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
        st.image(mag_norm, caption="Log-magnitude 2D-FFT (low freq center, high freq edges)", use_container_width=True)

    # --- TOOL TRACE LOG ---
    st.subheader("Agent Tool Trace")
    st.code("\n".join(result["trace"]), language="text")

    # --- EVIDENCE CARDS ---
    st.subheader("Evidence Details")
    for tool_name, data in result["evidence"].items():
        with st.expander(f"{tool_name.upper()} — {data.get('reason', 'Details')}"):
            st.json(data)

    # --- HUMAN-IN-THE-LOOP CONTROLS (SAVED TO SQLITE) ---
    st.subheader("Reviewer Feedback")
    note = st.text_input("Optional reviewer note (saved with your decision):", placeholder="e.g., Confirmed real event photo from local news")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Accept Verdict", use_container_width=True):
            save_feedback(result["phash"], result["verdict"], "ACCEPTED", note)
            st.success("Saved to feedback memory! Future uploads of this image will recall your decision.")
    with b2:
        if st.button("Override / Flag for Review", use_container_width=True):
            save_feedback(result["phash"], result["verdict"], "OVERRIDDEN", note)
            st.warning("Saved override to feedback memory! Re-run or re-upload this image to see Layer 0 catch it.")
