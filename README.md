# TruthTrail — Autonomous Adaptive Media Triage Agent

TruthTrail is an SOC-style media verification agent that determines whether an image or video is **authentic, AI-generated, edited, or recycled out of context**—and knows when to **abstain and escalate to a human reviewer** instead of guessing.

## Architecture (3-Layer Adaptive Triage)

```text
Input (Image / Video Frame)
   │
   ▼
Layer 0: Active Feedback Memory (SQLite: truthtrail.db)
   ├── Match found (pHash distance ≤ 6) → Short-circuit with prior human decision
   ▼
Layer 1: Fast Forensic Checks (EXIF + pHash Duplicate Check)
   ├── Known recycled media (distance ≤ 4) → Short-circuit: MISLEADING CONTEXT
   ▼
Layer 2: Heavy Escalation (ELA + 2D-FFT + Pre-trained AI Image Detector)
   └── Conflict Resolution:
         • Neural detector + signal forensics agree → Final verdict
         • Neural detector disagrees with signal forensics → UNCERTAIN (Human Review)
         • Low classifier confidence (< 0.65) → UNCERTAIN (Abstain)
