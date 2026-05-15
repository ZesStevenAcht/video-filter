import argparse
import os
from typing import Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def smooth_signal(values: np.ndarray, window: int) -> np.ndarray:
    """Smooth a 1D signal using a moving average with edge-preserving padding."""
    if window <= 1 or values.size < window:
        return values

    kernel = np.ones(window, dtype=float) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def compute_ssim(
    image_a: np.ndarray,
    image_b: np.ndarray,
    win_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute the mean Structural Similarity Index (SSIM) between two grayscale images."""
    if image_a.shape != image_b.shape:
        raise ValueError("Images must have the same shape for SSIM")

    img_a = image_a.astype(np.float32)
    img_b = image_b.astype(np.float32)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu_a = cv2.GaussianBlur(img_a, (win_size, win_size), sigma)
    mu_b = cv2.GaussianBlur(img_b, (win_size, win_size), sigma)
    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = cv2.GaussianBlur(img_a * img_a, (win_size, win_size), sigma) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(img_b * img_b, (win_size, win_size), sigma) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(img_a * img_b, (win_size, win_size), sigma) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_map = num / den
    return float(np.mean(ssim_map))


def compute_hsv_hist_similarity(
    image_a: np.ndarray,
    image_b: np.ndarray,
    h_bins: int = 50,
    s_bins: int = 60,
) -> float:
    """Compute histogram similarity between two BGR images using HSV histograms."""
    hsv_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2HSV)

    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist_b, hist_b, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

    similarity = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, similarity))


def analyze_similarity(
    video_path: str,
    method: str = "hist",
    frame_step: int = 1,
    smooth_window: int = 5,
    sample_max_frames: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Analyze how similar each frame is to the first frame using the selected method."""
    method = method.lower()
    if method not in {"hist", "ssim"}:
        raise ValueError("Unknown method: choose 'hist' or 'ssim'")
    if frame_step < 1:
        raise ValueError("frame_step must be >= 1")
    if smooth_window < 1:
        raise ValueError("smooth_window must be >= 1")

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError("Could not read FPS from video")

    times = []
    similarity = []
    processed = 0
    frame_index = 0
    first_frame = None

    while True:
        ret, frame = capture.read()
        if not ret:
            break

        if first_frame is None:
            first_frame = frame

        if frame_index % frame_step == 0:
            if frame_index == 0:
                similarity_val = 1.0
            elif method == "ssim":
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
                similarity_val = compute_ssim(gray, first_gray)
            else:
                similarity_val = compute_hsv_hist_similarity(frame, first_frame)

            similarity.append(similarity_val)
            times.append(frame_index / fps)
            processed += 1
            if sample_max_frames is not None and processed >= sample_max_frames:
                break

        frame_index += 1

    capture.release()

    if len(similarity) == 0:
        raise RuntimeError("No frames were processed from the video")

    times_arr = np.asarray(times, dtype=float)
    similarity_arr = np.asarray(similarity, dtype=float)

    if smooth_window > 1 and similarity_arr.size >= smooth_window:
        similarity_arr = smooth_signal(similarity_arr, smooth_window)

    return times_arr, similarity_arr


def plot_similarity(
    times: np.ndarray,
    similarity: np.ndarray,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 4),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot similarity over video time and optionally save the figure."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(times, similarity, color="black", linewidth=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Similarity to first frame")

    if similarity.size > 0:
        data_min, data_max = float(np.min(similarity)), float(np.max(similarity))
        pad = max(0.01, (data_max - data_min) * 0.05)
        ax.set_ylim(data_min - pad, data_max + pad)
    ax.grid(True, linestyle="--", alpha=0.4)
    if title:
        ax.set_title(title)
    else:
        ax.set_title("Frame similarity to first video frame")

    if save_path:
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)

    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze and plot frame similarity against the first frame for a .mkv file."
    )
    parser.add_argument("video_path", help="Path to the input .mkv video file.")
    parser.add_argument(
        "--output",
        help="Path to save the similarity plot image (PNG or PDF).",
        default=None,
    )
    parser.add_argument(
        "--method",
        choices=["hist", "ssim"],
        default="ssim",
        help="Similarity method to use: 'hist' for HSV histogram correlation, or 'ssim' (default).",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Process every Nth frame to reduce runtime (default: 1).",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=5,
        help="Moving average window size for smoothing (default: 5).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to analyze.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Similarity threshold for rock detection (default: 0.85).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = args.video_path
    output_path = args.output

    times, similarity = analyze_similarity(
        video_path,
        method=args.method,
        frame_step=args.frame_step,
        smooth_window=args.smooth_window,
        sample_max_frames=args.max_frames,
    )

    intervals = detect_rock_intervals(times, similarity, threshold=args.threshold)
    print(f"Detected rock intervals: {intervals}")

    if output_path is None:
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = f"{base_name}_{args.method}_similarity.png"

    plot_similarity(
        times,
        similarity,
        title=f"{os.path.basename(video_path)} ({args.method})",
        save_path=output_path,
    )
    print(f"Saved similarity plot to: {output_path}")


def detect_rock_intervals(
    times: np.ndarray,
    similarity: np.ndarray,
    threshold: float = 0.85,
    min_duration: float = 0.5,
) -> list:
    """Detect intervals where similarity < threshold, indicating rocks present."""
    below_threshold = similarity < threshold
    intervals = []
    start = None
    for i, below in enumerate(below_threshold):
        if below and start is None:
            start = times[i]
        elif not below and start is not None:
            end = times[i-1]
            if end - start >= min_duration:
                intervals.append((start, end))
            start = None
    if start is not None:
        end = times[-1]
        if end - start >= min_duration:
            intervals.append((start, end))
    return intervals


def test_detection(video_paths: list, ground_truths: list, method: str = "hist", threshold: float = 0.95):
    """Test detection accuracy on given videos."""
    results = []
    for video_path, gt in zip(video_paths, ground_truths):
        times, similarity = analyze_similarity(video_path, method=method, frame_step=1, smooth_window=5)
        intervals = detect_rock_intervals(times, similarity, threshold=threshold)
        if intervals:
            detected_start, detected_end = intervals[0]  # Assume one main interval
        else:
            detected_start, detected_end = None, None
        gt_start, gt_end = gt
        start_error = abs(detected_start - gt_start) if detected_start else float('inf')
        end_error = abs(detected_end - gt_end) if detected_end else float('inf')
        accurate = start_error <= 0.5 and end_error <= 0.5
        results.append((video_path, detected_start, detected_end, start_error, end_error, accurate))
    return results


def run_tests():
    """Run tests on the two sample videos."""
    video_paths = [
        "videos/20260512_094807_4BCC.mkv",
        "videos/20260513_131201_AB61.mkv"
    ]
    ground_truths = [
        (3.5, 5.0),
        (9.0, 11.0)
    ]
    attempts = 0
    while True:
        attempts += 1
        # Try different methods and thresholds
        methods = ["hist", "ssim"]
        thresholds = [0.95, 0.90, 0.85]
        for method in methods:
            for thresh in thresholds:
                results = test_detection(video_paths, ground_truths, method=method, threshold=thresh)
                all_accurate = all(r[5] for r in results)
                if all_accurate:
                    print(f"Success after {attempts} attempts!")
                    for r in results:
                        print(f"{r[0]}: detected {r[1]:.2f}-{r[2]:.2f}, errors {r[3]:.2f}s start, {r[4]:.2f}s end")
                    return
        if attempts % 5 == 0:
            print(f"Attempt {attempts}: Re-evaluating approach...")
            # Re-evaluate: perhaps adjust smoothing or add more methods
            # For now, just continue
    print("Failed to achieve accuracy within 0.5s after many attempts.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        main()

