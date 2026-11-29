import argparse
import csv
import os
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from frames_processor import (
    DEFAULT_BLUR_SIZE,
    DEFAULT_DOWNSCALE_RATIO,
    DEFAULT_THRESHOLD,
    MERGE_DIST,
    MIN_BOX_SIZE,
    MIN_CLUSTER_AREA,
)
from pipeline_core import process_frame
from crop_classificator import classify_crop_buffer, load_classifier, save_image

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS
# ==========================================
VIDEO_PATH = r"InputVideo\Basic1.AVI"
CAMERA_INDEX = 0
SIMULATE_VIDEO = True       # True (1) = simulate camera from VIDEO_PATH; False (0) = live webcam
VIDEO_START_SEC = 0.0       # Optional start offset when simulating from a video file (0.0 = start)

CAMERA_FPS = 15.0           # Target capture frame rate (frames per second)
BATCH_SIZE = 3              # Number of frames accumulated before running processing
MAX_BUFFER_SIZE = 30        # Max frames held in RAM buffer before dropping oldest
FRAME_SHAPE = (1080, 1920)  # Default input frame resolution (height, width)

# ==========================================
# DIRECTORIES (1: Raw, 2: Processed, 3: Classified Crops)
# ==========================================
OUTPUT_DIR = Path(__file__).resolve().parent / "ProcessedFrames"
RAW_FRAMES_OUT_DIR = OUTPUT_DIR / "RawFrames_Output"
PROCESSED_FRAMES_OUT_DIR = OUTPUT_DIR / "ProcessedFrame_Output"
CLASSIFIED_CROPS_DIR = OUTPUT_DIR / "Classified_Crops_Output"

# --- CLASSIFIER CONFIG ---
CLS_MODEL_NAME = "yolo11n_cls_main_combined"
CLS_MODEL_DIR = Path(__file__).resolve().parent / "DatesetPreparator" / "runs" / "classify" / CLS_MODEL_NAME
CLS_WEIGHTS_PATH = CLS_MODEL_DIR / "weights" / "best.pt"
# ==========================================


def str_to_bool(value: str) -> bool:
    if value.lower() in ("true", "1", "yes", "y"):
        return True
    if value.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{value}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time / simulated camera batch pipeline.")
    parser.add_argument(
        "--simulate",
        type=int,
        choices=[0, 1],
        default=1,
        help="1 = simulate camera using video file (default), 0 = use live camera",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=FRAME_SHAPE[0],
        help=f"Input frame height in pixels (default: {FRAME_SHAPE[0]})",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=FRAME_SHAPE[1],
        help=f"Input frame width in pixels (default: {FRAME_SHAPE[1]})",
    )
    parser.add_argument(
        "--save-raw",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="Save raw captured frames to disk before inference: true/false (default: False)",
    )
    return parser.parse_args()


def setup_folder(folder_path: str | Path) -> None:
    """Creates a folder or wipes its contents clean."""
    path = Path(folder_path)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
    else:
        for item in path.iterdir():
            try:
                if item.is_file() or item.is_symlink():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
            except Exception as e:
                print(f"Failed to delete {item}. Reason: {e}")


def pre_extract_raw_frames(
    source: int | str,
    output_dir: Path,
    target_fps: float,
    start_sec: float,
) -> int:
    """Fast pre-pass: saves all target raw frames to disk with a progress bar before starting inference."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source for raw extraction: {source}")
        return 0

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if start_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
    actual_start_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

    frame_step = max(1, int(round(source_fps / target_fps))) if target_fps > 0 else 1
    remaining_raw = max(0, total_raw_frames - actual_start_frame)
    expected_frames = (remaining_raw + frame_step - 1) // frame_step if remaining_raw > 0 else None

    raw_idx = 0
    saved_count = 0
    t_start = time.perf_counter()

    with tqdm(
        total=expected_frames,
        desc="Saving Raw Frames",
        unit="frame",
        dynamic_ncols=True,
    ) as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if raw_idx % frame_step == 0:
                cv2.imwrite(str(output_dir / f"frame_{saved_count:06d}.png"), frame)
                saved_count += 1
                pbar.update(1)

            raw_idx += 1

    cap.release()
    elapsed = time.perf_counter() - t_start
    print(f"[RAW EXTRACT] Saved {saved_count} raw frames to '{output_dir}' in {elapsed:.2f}s.\n")
    return saved_count


def camera_capture_worker(
    source: int | str,
    target_fps: float,
    simulate_video: bool,
    start_sec: float,
    frame_buffer: queue.Queue,
    stop_event: threading.Event,
) -> None:
    """
    Captures frames at target_fps and pushes them into frame_buffer.
    When simulate_video=True, paces video reading in real time so it behaves like a live camera.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera/video source: {source}")
        stop_event.set()
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if simulate_video:
        total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start_raw_frame = int(round(start_sec * source_fps)) if start_sec > 0.0 else 0
        if start_sec > 0.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

        frame_step = max(1, int(round(source_fps / target_fps))) if target_fps > 0 else 1
        effective_fps = source_fps / frame_step

        remaining_raw_frames = max(0, total_raw_frames - start_raw_frame)
        expected_target_frames = (remaining_raw_frames + frame_step - 1) // frame_step
        expected_batches = expected_target_frames // BATCH_SIZE

        print(
            f"[SIMULATOR] Opened '{source}' (native {source_fps:.1f} FPS) | "
            f"Target FPS: {target_fps} | Effective FPS: {effective_fps:.1f} (step={frame_step})"
        )
        print(
            f"[SIMULATOR] Total frames to process: {expected_target_frames} "
            f"({expected_batches} batches of {BATCH_SIZE} from {start_sec}s to end)"
        )
    else:
        cap.set(cv2.CAP_PROP_FPS, target_fps)
        frame_step = 1
        effective_fps = target_fps if target_fps > 0 else source_fps
        print(
            f"[CAMERA] Opened webcam {source} | Requested FPS: {target_fps} | "
            f"Driver reported FPS: {cap.get(cv2.CAP_PROP_FPS):.1f}"
        )

    frame_interval = 1.0 / effective_fps if effective_fps > 0 else 0.0
    next_capture_time = time.perf_counter()
    raw_idx = 0
    captured_id = 0

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            print("[CAMERA] Stream ended.")
            stop_event.set()
            break

        if simulate_video:
            if raw_idx % frame_step != 0:
                raw_idx += 1
                continue
            raw_idx += 1

            now = time.perf_counter()
            sleep_time = next_capture_time - now
            if sleep_time > 0:
                time.sleep(sleep_time)
            next_capture_time = max(next_capture_time + frame_interval, time.perf_counter())
        else:
            now = time.perf_counter()
            if now < next_capture_time:
                continue
            next_capture_time = max(next_capture_time + frame_interval, now)

        # Drop oldest frame if consumer falls behind, mimicking a real-time camera buffer
        if frame_buffer.full():
            try:
                dropped_id, _ = frame_buffer.get_nowait()
                print(f"[BUFFER WARNING] Buffer full — dropped frame {dropped_id}")
            except queue.Empty:
                pass

        frame_buffer.put((captured_id, frame))
        captured_id += 1

    cap.release()
    print("[CAMERA] Capture thread stopped.")


def run_camera_pipeline(
    simulate_video: bool = SIMULATE_VIDEO,
    frame_shape: tuple[int, int] = FRAME_SHAPE,
    save_raw: bool = False,
) -> None:
    source: int | str = VIDEO_PATH if simulate_video else CAMERA_INDEX
    frame_buffer: queue.Queue = queue.Queue(maxsize=MAX_BUFFER_SIZE)
    crop_buffer: list[tuple[str, np.ndarray]] = []
    stop_event = threading.Event()

    final_cls_dir = CLASSIFIED_CROPS_DIR / CLS_MODEL_NAME
    final_csv_path = final_cls_dir / "predictions.csv"

    # Reset output directories before starting
    setup_folder(OUTPUT_DIR)
    if save_raw:
        setup_folder(RAW_FRAMES_OUT_DIR)
    setup_folder(PROCESSED_FRAMES_OUT_DIR)
    setup_folder(final_cls_dir)

    # Step 1 (Optional): Save all raw frames upfront so inference loop is never slowed by raw disk writes
    if save_raw and simulate_video:
        pre_extract_raw_frames(source, RAW_FRAMES_OUT_DIR, CAMERA_FPS, VIDEO_START_SEC)

    # Load classification model ONCE before starting the buffered inference stream
    classifier_ctx = load_classifier(CLS_WEIGHTS_PATH)

    # Start background thread to push camera/video frames at CAMERA_FPS
    capture_thread = threading.Thread(
        target=camera_capture_worker,
        args=(
            source,
            CAMERA_FPS,
            simulate_video,
            VIDEO_START_SEC,
            frame_buffer,
            stop_event,
        ),
        daemon=True,
    )
    capture_thread.start()

    print(
        f"[PIPELINE] Running in batches of {BATCH_SIZE} frames | "
        f"Simulate: {simulate_video} | Frame shape: {frame_shape} | Pre-saved raw: {save_raw}\n"
    )
    batch_num = 0
    total_pos = 0
    total_neg = 0
    total_proc_time = 0.0
    total_cls_time = 0.0
    t_stream_start = time.perf_counter()

    try:
        with open(final_csv_path, mode="w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([
                "original_filename",
                "saved_filename",
                "predicted_class",
                "confidence",
                "positive_prob",
                "negative_prob",
            ])

            # Process batches while stream is active or enough buffered frames remain
            while not stop_event.is_set() or frame_buffer.qsize() >= BATCH_SIZE:
                batch_items = []
                while len(batch_items) < BATCH_SIZE:
                    try:
                        item = frame_buffer.get(timeout=0.5)
                        batch_items.append(item)
                    except queue.Empty:
                        if stop_event.is_set():
                            break

                if len(batch_items) < BATCH_SIZE:
                    break

                batch_num += 1

                # 1. Process the 3 buffered frames in memory
                (_, frame_prev), (curr_id, frame_curr), (_, frame_next) = batch_items
                base_name = f"frame_{curr_id:06d}"

                t_proc = time.perf_counter()
                result_frame, crops = process_frame(
                    frame_prev, frame_curr, frame_next,
                    orig_shape=frame_shape,
                    blur_size=DEFAULT_BLUR_SIZE,
                    downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
                    threshold=DEFAULT_THRESHOLD,
                    min_cluster_area=MIN_CLUSTER_AREA,
                    merge_dist=MERGE_DIST,
                    min_box_size=MIN_BOX_SIZE,
                )
                total_proc_time += time.perf_counter() - t_proc

                # Skip batch if nothing detected
                if result_frame is None or len(crops) == 0:
                    continue

                # Save processed frame and push crops into memory buffer
                cv2.imwrite(str(PROCESSED_FRAMES_OUT_DIR / f"processed_{base_name}.png"), result_frame)
                for c_idx, crop in enumerate(crops):
                    crop_filename = f"{base_name}_crop_{c_idx}.png"
                    crop_buffer.append((crop_filename, crop))

                # 2. Classify crops in buffer and save classified output
                crop_buf_size = len(crop_buffer)
                t_cls = time.perf_counter()
                predictions = classify_crop_buffer(classifier_ctx, crop_buffer)
                total_cls_time += time.perf_counter() - t_cls
                crop_buffer.clear()

                batch_pos = 0
                batch_neg = 0
                for pred in predictions:
                    label = pred["predicted_class"]
                    if label == "positive":
                        batch_pos += 1
                    else:
                        batch_neg += 1

                    out_img_path = final_cls_dir / label / pred["saved_filename"]
                    save_image(out_img_path, pred["image"])

                    csv_writer.writerow([
                        pred["original_filename"],
                        pred["saved_filename"],
                        label,
                        f"{pred['confidence']:.4f}",
                        f"{pred['positive_prob']:.4f}",
                        f"{pred['negative_prob']:.4f}",
                    ])

                total_pos += batch_pos
                total_neg += batch_neg

                print(
                    f"[Batch #{batch_num:03d} | Frames {[idx for idx, _ in batch_items]}] "
                    f"FrameBuf: {frame_buffer.qsize()}/{MAX_BUFFER_SIZE} | "
                    f"CropBuf: {crop_buf_size} (+{batch_pos} / -{batch_neg})"
                )

    except KeyboardInterrupt:
        print("\n[PIPELINE] Stopping camera pipeline...")
    finally:
        stop_event.set()
        capture_thread.join(timeout=2.0)

        total_wall_time = time.perf_counter() - t_stream_start
        total_infer_time = total_proc_time + total_cls_time
        processed_frames = batch_num * BATCH_SIZE
        infer_fps = (processed_frames / total_infer_time) if total_infer_time > 0 else 0.0

        print(
            f"\n[PIPELINE] Done. Processed: {processed_frames} frames ({batch_num} batches) | "
            f"Crops: {total_pos + total_neg} (+{total_pos} positive / -{total_neg} negative)\n"
            f"[TIMING]   Total Inference Time: {total_infer_time:.2f}s ({infer_fps:.1f} FPS) "
            f"[FrameProc: {total_proc_time:.2f}s | Cls: {total_cls_time:.2f}s] | "
            f"Wall Time: {total_wall_time:.2f}s -> '{OUTPUT_DIR}'"
        )


# ==========================================
# MAIN RUNNER
# Usage: python video_extractor.py [--simulate 1] [--height 1080] [--width 1920] [--save-raw false]
# ==========================================
if __name__ == "__main__":
    args = parse_args()
    run_camera_pipeline(
        simulate_video=bool(args.simulate),
        frame_shape=(args.height, args.width),
        save_raw=args.save_raw,
    )