"""Optional Assignment 02 experiment: temporal smoothing after height correction.

Place this file in <project>/scripts/ next to p1_2_post_processing.py.
Run from the project root:
    python scripts/p1_4_smoothing.py --name motion --window 5 --polyorder 2 --joint 15 --frame 331

This DOES NOT overwrite the baseline _raw.npy or _target.npy files.
"""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
def create_height_corrected_target(raw_seq):
    # Same Y grounding algorithm as the provided p1_2_post_processing.py.
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


def export_unity_csv(motion, output_path):
    # Match the course CSV columns; visualization-only visibility is set to 1.
    t, n, _ = motion.shape
    frame_ids = np.repeat(np.arange(t), n)
    landmarks = np.tile(np.arange(n), t)
    arr = motion.reshape(-1, 3)
    df = pd.DataFrame({"frame": frame_ids, "landmark": landmarks,
                       "x": arr[:, 0], "y": arr[:, 1], "z": arr[:, 2],
                       "visibility": np.ones(len(arr))})
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Unity CSV saved: {output_path}")

EDGES = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(25,27),(27,31),
    (24,26),(26,28),(28,32),
]


def frame_ids_for_motion(name, num_frames):
    """Preserve original video frame IDs where possible (some detections may be skipped)."""
    path = ROOT / "data" / "raw_keypoints" / f"{name}.npz"
    if not path.exists():
        print("NOTE: original .npz not found; using detected-pose indices for time axis.")
        return np.arange(num_frames)
    values = np.load(path, allow_pickle=True)["data"]
    ids = np.unique(values[:, 0].astype(np.int64))
    if len(ids) != num_frames:
        print("WARNING: .npz frame count does not match .npy; treating all poses as contiguous.")
        return np.arange(num_frames)
    gaps = int(np.count_nonzero(np.diff(ids) > 1))
    if gaps:
        print(f"NOTE: {gaps} frame gap(s) in detected poses; smoothing each contiguous segment separately.")
    return ids


def smooth_contiguous_segments(data, frame_ids, window, polyorder):
    if window < 3 or window % 2 != 1:
        raise ValueError("--window must be an odd integer >= 3 (e.g. 5 or 7)")
    if polyorder < 1 or polyorder >= window:
        raise ValueError("--polyorder must be >= 1 and less than --window")
    result = data.copy()
    boundaries = np.flatnonzero(np.diff(frame_ids) != 1) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(data)]
    for start, end in zip(starts, ends):
        length = end - start
        w = min(window, length if length % 2 else length - 1)
        if w < 3:
            continue
        p = min(polyorder, w - 1)
        result[start:end] = savgol_filter(data[start:end], window_length=w,
                                           polyorder=p, axis=0, mode="interp")
    return result


def second_difference_rms(data):
    """Changes in frame-to-frame motion; lower does NOT imply more accurate pose."""
    if len(data) < 3:
        return float("nan")
    return float(np.sqrt(np.mean(np.diff(data, n=2, axis=0) ** 2)))


def plot_pose(ax, pts, title, color):
    for a, b in EDGES:
        ax.plot(pts[[a,b], 0], pts[[a,b], 1], lw=2.2, color=color)
    ax.scatter(pts[:,0], pts[:,1], c=color, s=12)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_title(title)
    ax.set(xlabel="X (m)", ylabel="Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.2)


def main():
    parser = argparse.ArgumentParser(description="Compare baseline height correction and optional smoothing")
    parser.add_argument("--name", default="motion")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--polyorder", type=int, default=2)
    parser.add_argument("--joint", type=int, default=15, help="BlazePose joint ID; 15=left wrist")
    parser.add_argument("--frame", type=int, default=331, help="Detected-pose index for comparison")
    parser.add_argument("--visualize", action="store_true", help="Open Viser to compare baseline and smoothed motion")
    parser.add_argument("--fps", type=float, default=30)
    args = parser.parse_args()
    processed = ROOT / "data" / "processed"
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    raw_path = processed / f"{args.name}_raw.npy"
    target_path = processed / f"{args.name}_target.npy"
    if not raw_path.exists() or not target_path.exists():
        raise FileNotFoundError("First run p1_2_post_processing.py to create _raw.npy and _target.npy")
    raw = np.asarray(np.load(raw_path), dtype=np.float64)
    target = np.asarray(np.load(target_path), dtype=np.float64)
    if raw.shape != target.shape or raw.ndim != 3 or raw.shape[1:] != (33, 3):
        raise ValueError(f"Bad motion shapes: {raw.shape}, {target.shape}; expected (T,33,3)")
    if not np.isfinite(raw).all() or not np.isfinite(target).all():
        raise ValueError("Input motion contains NaN/Inf; inspect extraction before smoothing.")
    if not (0 <= args.joint < 33):
        raise ValueError("--joint must be 0..32")
    if not (0 <= args.frame < len(raw)):
        raise ValueError(f"--frame must be 0..{len(raw)-1}")

    frame_ids = frame_ids_for_motion(args.name, len(raw))
    # Baseline is height correction. New method smooths RAW trajectories first,
    # then applies the SAME height correction so foot reference remains Y=0.
    smooth_raw = smooth_contiguous_segments(raw, frame_ids, args.window, args.polyorder)
    smoothed = create_height_corrected_target(smooth_raw)

    out_npy = processed / f"{args.name}_smoothed.npy"
    out_csv = processed / f"{args.name}_smoothed.csv"
    np.save(out_npy, smoothed)
    export_unity_csv(smoothed, str(out_csv))

    # Numeric comparison. This is a motion-smoothness proxy, not ground-truth pose error.
    baseline_d2 = second_difference_rms(target)
    smooth_d2 = second_difference_rms(smoothed)
    displacement = np.linalg.norm(smoothed - target, axis=2)
    corrected_foot = np.minimum(smoothed[:,31,1], smoothed[:,32,1])
    metrics = pd.DataFrame([
        ["Frames", len(raw), "detected poses"],
        ["Window length", args.window, "frames"],
        ["Polynomial order", args.polyorder, "Savitzky-Golay"],
        ["Baseline 2nd difference RMS", baseline_d2, "m/frame^2"],
        ["Smoothed 2nd difference RMS", smooth_d2, "m/frame^2"],
        ["Mean baseline-to-smoothed joint displacement", float(displacement.mean()), "m"],
        ["95th percentile joint displacement", float(np.percentile(displacement,95)), "m"],
        ["Max smoothed foot reference abs", float(np.max(np.abs(corrected_foot))), "m"],
    ], columns=["metric", "value", "unit"])
    metrics_path = results / f"{args.name}_smoothing_metrics.csv"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    # Full-time position comparison for an identifiable joint.
    joint_name = {15:"Left wrist", 16:"Right wrist",27:"Left ankle",28:"Right ankle",23:"Left hip"}.get(args.joint, f"Joint {args.joint}")
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
    for ax in axs:
        ax.plot(frame_ids, target[:,args.joint,1], label="Height corrected", lw=1.25)
        ax.plot(frame_ids, smoothed[:,args.joint,1], label="Height + smoothing", lw=1.25, alpha=.85)
        ax.set(ylabel="Y coordinate (m)")
        ax.grid(alpha=.2)
    axs[0].set_title(f"{joint_name} Y trajectory: height correction vs smoothing")
    axs[0].legend()
    center = int(np.argmax(np.abs(smoothed[:,args.joint,1] - target[:,args.joint,1])))
    low, high = max(0,center-45), min(len(raw),center+46)
    axs[1].set_xlim(frame_ids[low], frame_ids[high-1])
    axs[1].set_title("Zoom near the largest change (visualize possible over-smoothing)")
    axs[1].set_xlabel("Original video frame index when available")
    fig.savefig(results/f"{args.name}_smoothing_joint.png",dpi=180)
    plt.close(fig)

    # Identical frame + axes for comparing poses.
    frame = args.frame
    fig, axs = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    plot_pose(axs[0], target[frame], f"Height corrected — detected frame {frame}", "tab:orange")
    plot_pose(axs[1], smoothed[frame], f"Height + smoothing — frame {frame}", "tab:blue")
    pts = np.concatenate((target[frame],smoothed[frame]))
    span_x = max(float(np.ptp(pts[:,0])),.4)
    span_y = max(float(np.ptp(pts[:,1])),.4)
    for ax in axs:
        ax.set_xlim(float(pts[:,0].min())-.15*span_x, float(pts[:,0].max())+.15*span_x)
        ax.set_ylim(min(0,float(pts[:,1].min())-.1*span_y), float(pts[:,1].max())+.1*span_y)
    fig.suptitle("Same-frame shape comparison after optional smoothing")
    fig.tight_layout()
    fig.savefig(results/f"{args.name}_smoothing_frame_comparison.png",dpi=180)
    plt.close(fig)

    print("Saved:",out_npy,out_csv,metrics_path,sep="\n - ")
    print("Images:",results/f"{args.name}_smoothing_joint.png",results/f"{args.name}_smoothing_frame_comparison.png",sep="\n - ")
    print(metrics.to_string(index=False))
    print("NOTE: Lower second-difference RMS means smoother motion, NOT automatically more accurate motion.")
    print("NOTE: Blurring rapid authentic movement is a possible side effect; inspect original video.")
    if args.visualize:
        root_s = ROOT
        sys.path.insert(0, str(root_s))
        from utils.viser_test import PoseViser
        print("Check the Viser server console for actual HTTP port (often 8080). Ctrl+C to stop.")
        vis = PoseViser(fps=args.fps)
        vis.play_two_sequences(target, smoothed, offset=1.5)

if __name__ == "__main__":
    main()
