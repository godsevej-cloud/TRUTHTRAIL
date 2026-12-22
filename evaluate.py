import os
import statistics
from agent import run_truthtrail_agent
from tools.exif_and_hash import compute_phash

# Map your test images in sample_data/ to their expected ground-truth category.
# Add more real, AI-generated, or edited images here as you collect them!
TEST_CASES = [
    ("sample_data/original.jpg", "AUTHENTIC"),
    ("sample_data/reposted.jpg", "MISLEADING"),
]

# Build a known reference index (simulating an archive of older event photos)
known_hashes = {}
if os.path.exists("sample_data/original.jpg"):
    known_hashes["2019_flood_photo"] = compute_phash("sample_data/original.jpg")

print("\n=== TRUTHTRAIL EVALUATION BENCHMARK ===")
print(f"{'Image':<28} {'Expected':<12} {'Predicted':<30} {'Esc?':<6} {'Latency':<10} {'FFT Ratio'}")
print("-" * 102)

fast_latencies = []
heavy_latencies = []
abstained = 0
ran = 0

for path, expected in TEST_CASES:
    if not os.path.exists(path):
        print(f"{path:<28} [SKIPPED — file not found]")
        continue

    result = run_truthtrail_agent(path, known_hashes=known_hashes)
    ran += 1

    if result["escalated"]:
        heavy_latencies.append(result["latency_ms"])
    else:
        fast_latencies.append(result["latency_ms"])

    if "UNCERTAIN" in result["verdict"]:
        abstained += 1

    fft_ratio = result["evidence"].get("fft", {}).get("energy_ratio", "-")
    print(
        f"{path:<28} {expected:<12} {result['verdict']:<30} "
        f"{str(result['escalated']):<6} {result['latency_ms']:>6.1f} ms  {fft_ratio}"
    )

print("-" * 102)
print(f"Total evaluated : {ran}")
print(f"Abstain rate    : {(abstained / ran * 100):.1f}%" if ran else "Abstain rate    : N/A")
if fast_latencies:
    print(f"Avg Fast/Memory latency  : {statistics.mean(fast_latencies):.1f} ms")
if heavy_latencies:
    print(f"Avg Heavy-layer latency  : {statistics.mean(heavy_latencies):.1f} ms")
if fast_latencies and heavy_latencies:
    saved = statistics.mean(heavy_latencies) - statistics.mean(fast_latencies)
    pct = (saved / statistics.mean(heavy_latencies)) * 100
    print(f"Latency saved by triage  : {saved:.1f} ms ({pct:.1f}% faster)")
