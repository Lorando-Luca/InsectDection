import cv2
import os
import shutil
import time
import csv
from tqdm import tqdm
from pipeline_core import process_frame

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS
# ==========================================
RAW_FRAMES_DIR = "RawExtractedFrames"

PROCESSED_FRAMES_DIR = "ProcessedFrames"
OUTPUT_DIR = os.path.join(PROCESSED_FRAMES_DIR, "ProcessedFrame_Output")
DISCARDED_DIR = os.path.join(PROCESSED_FRAMES_DIR, "DiscardedFrames_Output")
YOLO_CROPS_DIR = os.path.join(PROCESSED_FRAMES_DIR, "YOLO_Crops_Output")
STATS_FILE = os.path.join(PROCESSED_FRAMES_DIR, "processing_stats.csv")

PIPELINE_NAME = "3-Frame Batch (no green after threshold)"

DEFAULT_BLUR_SIZE = 5
DEFAULT_DOWNSCALE_RATIO = 0.75
DEFAULT_THRESHOLD = 40
BATCH_SIZE = 3

MIN_CLUSTER_AREA = 250
MERGE_DIST = 150
MIN_BOX_SIZE = 128
# ==========================================

def setup_folder(folder_path):
    """Checks if the folder exists, creates it, or wipes it clean."""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
    else:
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")

def process_extracted_frames(raw_dir, out_dir, discard_dir, yolo_crops_dir):
    os.makedirs(PROCESSED_FRAMES_DIR, exist_ok=True)
    setup_folder(out_dir)
    setup_folder(discard_dir)
    setup_folder(yolo_crops_dir)

    if not os.path.exists(raw_dir):
        print(f"Error: Directory '{raw_dir}' does not exist.")
        return

    frame_files = sorted([f for f in os.listdir(raw_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if len(frame_files) < BATCH_SIZE:
        print(f"Not enough frames found in '{raw_dir}' (minimum {BATCH_SIZE} required).")
        return

    sample_frame = cv2.imread(os.path.join(raw_dir, frame_files[0]))
    if sample_frame is None:
        print("Error: Could not read sample frame.")
        return
    orig_shape = sample_frame.shape[:2]

    total_batches = 0
    saved_count = 0
    discard_none_count = 0
    discard_no_crops_count = 0
    total_processing_time = 0.0

    # Step strictly 3 frames at a time: (0,1,2), (3,4,5), (6,7,8)...
    usable_frames = (len(frame_files) // BATCH_SIZE) * BATCH_SIZE
    num_batches = usable_frames // BATCH_SIZE
    print(f"Evaluating {usable_frames}/{len(frame_files)} frames in {num_batches} batches of 3...\n")

    pbar = tqdm(total=num_batches, desc="Processing Batches", unit="batch")

    for i in range(0, usable_frames, BATCH_SIZE):
        frame_prev = cv2.imread(os.path.join(raw_dir, frame_files[i]))
        frame_curr = cv2.imread(os.path.join(raw_dir, frame_files[i + 1]))  # Middle frame (2, 5, 8, ...)
        frame_next = cv2.imread(os.path.join(raw_dir, frame_files[i + 2]))

        middle_frame_name = frame_files[i + 1]
        base_name, _ = os.path.splitext(middle_frame_name)
        total_batches += 1
        start_time = time.time()

        result_frame, crops = process_frame(
            frame_prev, frame_curr, frame_next,
            orig_shape=orig_shape,
            blur_size=DEFAULT_BLUR_SIZE,
            downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
            threshold=DEFAULT_THRESHOLD,
            min_cluster_area=MIN_CLUSTER_AREA,
            merge_dist=MERGE_DIST,
            min_box_size=MIN_BOX_SIZE
        )

        if result_frame is None:
            # Discarded because threshold mask was completely black (returned None)
            discard_none_count += 1
            cv2.imwrite(os.path.join(discard_dir, f"discard_none_{base_name}.png"), frame_curr)
        elif len(crops) == 0:
            # Discarded because no valid clusters/crops were found
            discard_no_crops_count += 1
            cv2.imwrite(os.path.join(discard_dir, f"discard_nocrops_{base_name}.png"), frame_curr)
        else:
            # Keep original frame number in filename (e.g., frame2 -> processed_frame2.png)
            cv2.imwrite(os.path.join(out_dir, f"processed_{base_name}.png"), result_frame)

            for c_idx, crop in enumerate(crops):
                crop_filename = f"{base_name}_crop_{c_idx}.png"
                cv2.imwrite(os.path.join(yolo_crops_dir, crop_filename), crop)

            saved_count += 1

        total_processing_time += (time.time() - start_time)
        pbar.update(1)

    pbar.close()

    avg_time = (total_processing_time / total_batches) if total_batches > 0 else 0.0
    avg_fps = (usable_frames / total_processing_time) if total_processing_time > 0 else 0.0
    total_cluster_crops = len([name for name in os.listdir(yolo_crops_dir) if os.path.isfile(os.path.join(yolo_crops_dir, name))])

    stats_report = f"""
==========================================
FRAME PROCESSING STATISTICS REPORT
==========================================
Pipeline Name              : {PIPELINE_NAME}
Total Batches (of 3)       : {total_batches}
Middle Frames Saved        : {saved_count}
Total YOLO Cluster Crops   : {total_cluster_crops}
------------------------------------------
DISCARD BREAKDOWN:
- Discarded (None / Black Mask) : {discard_none_count}
- Discarded (No Crops Found)    : {discard_no_crops_count}
------------------------------------------
PERFORMANCE METRICS:
Total Processing Time      : {total_processing_time:.4f} seconds
Avg Time per Batch         : {avg_time:.4f} seconds/batch
Average Processing Speed   : {avg_fps:.2f} FPS
==========================================
"""
    print(stats_report)

    file_exists = os.path.isfile(STATS_FILE) and os.path.getsize(STATS_FILE) > 0

    with open(STATS_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Pipeline_Name", "Total_Batches", "Middle_Frames_Saved", "Total_YOLO_Cluster_Crops",
                "Discarded_None_BlackMask", "Discarded_No_Crops",
                "Total_Processing_Time_Sec", "Avg_Time_Per_Batch_Sec", "Avg_FPS"
            ])
        writer.writerow([
            PIPELINE_NAME, total_batches, saved_count, total_cluster_crops,
            discard_none_count, discard_no_crops_count,
            f"{total_processing_time:.4f}", f"{avg_time:.4f}", f"{avg_fps:.2f}"
        ])
if __name__ == "__main__":
    process_extracted_frames(RAW_FRAMES_DIR, OUTPUT_DIR, DISCARDED_DIR, YOLO_CROPS_DIR)