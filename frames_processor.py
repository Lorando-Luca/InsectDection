import cv2
import os
import shutil
import time
import csv
from tqdm import tqdm
from pipeline_core import process_frame, process_frame_absolute

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS
# ==========================================
# Directory containing raw extracted frames for the main pipeline
RAW_FRAMES_DIR = "RawExtractedFrames"                

# Main root directory for full pipeline output
PROCESSED_FRAMES_DIR = "ProcessedFrames"
OUTPUT_DIR = os.path.join(PROCESSED_FRAMES_DIR, "ProcessedFrame_Output") 
DISCARDED_DIR = os.path.join(PROCESSED_FRAMES_DIR, "DiscardedFrames_Output")
YOLO_CROPS_DIR = os.path.join(PROCESSED_FRAMES_DIR, "YOLO_Crops_Output")
STATS_FILE = os.path.join(PROCESSED_FRAMES_DIR, "processing_stats.csv")

PIPELINE_NAME = "3-Frame Motion Likelihood (t-1, t, t+1)"

# 3 frame parameters
DEFAULT_BLUR_SIZE = 5                               
DEFAULT_DOWNSCALE_RATIO = 0.75  
DEFAULT_THRESHOLD = 50          
DEFAULT_BUFFER_SIZE = 20    

# --- CLUSTERING & BOX PARAMETERS ---                     
MIN_CLUSTER_AREA = 1000 
MERGE_DIST = 120
CROP_PADDING = 30
MIN_BOX_SIZE = 100                       

# --- COVERAGE THRESHOLD PARAMETERS ---
MIN_MASK_COVERAGE_PCT = 0.0   
MAX_MASK_COVERAGE_PCT = 35.0  
# ==========================================

def setup_folder(folder_path):
    """Checks if the folder exists, creates it, or wipes it clean."""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
        print(f"Created directory: '{folder_path}'")
    else:
        print(f"Directory '{folder_path}' found. Wiping contents...")
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")

# ==========================================
# MAIN BATCH PROCESSING PIPELINE
# ==========================================
def process_extracted_frames(raw_dir, out_dir, discard_dir, yolo_crops_dir):
    print(f"==========================================")
    print(f"STARTING FULL BATCH FRAME PIPELINE")
    print(f"==========================================")
    os.makedirs(PROCESSED_FRAMES_DIR, exist_ok=True)
    setup_folder(out_dir)
    setup_folder(discard_dir)
    setup_folder(yolo_crops_dir)

    if not os.path.exists(raw_dir):
        print(f"Error: Directory '{raw_dir}' does not exist.")
        return

    frame_files = sorted([f for f in os.listdir(raw_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    if len(frame_files) < 3:
        print(f"Not enough frames found in '{raw_dir}' to process (minimum 3 required).")
        return

    sample_frame = cv2.imread(os.path.join(raw_dir, frame_files[0]))
    if sample_frame is None:
        print("Error: Could not read sample frame.")
        return
    orig_shape = sample_frame.shape[:2]
    total_pixels = orig_shape[0] * orig_shape[1]

    total_sets = 0
    saved_count = 0
    discard_min_coverage = 0
    discard_max_coverage = 0
    total_processing_time = 0.0

    total_iterations = len(frame_files) - 2
    print(f"Processing {len(frame_files)} frames from '{raw_dir}' ({total_iterations} sets total)...\n")

    # Initialize tqdm progress bar matching frame extraction style
    pbar = tqdm(total=total_iterations, desc="Processing Frames", unit="frame")

    for idx, i in enumerate(range(total_iterations), start=1):
        file_prev = os.path.join(raw_dir, frame_files[i])
        file_curr = os.path.join(raw_dir, frame_files[i+1])
        file_next = os.path.join(raw_dir, frame_files[i+2])

        frame_prev = cv2.imread(file_prev)
        frame_curr = cv2.imread(file_curr)
        frame_next = cv2.imread(file_next)

        curr_frame_name = frame_files[i+1]
        total_sets += 1
        start_time = time.time()

        # Unpack final result frame and the YOLO crops list using updated signature
        result_frame, crops = process_frame(
            frame_prev, frame_curr, frame_next,
            orig_shape=orig_shape,
            blur_size=DEFAULT_BLUR_SIZE,
            downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
            threshold=DEFAULT_THRESHOLD,
            buffer_size=DEFAULT_BUFFER_SIZE,
            min_cluster_area=MIN_CLUSTER_AREA,
            merge_dist=MERGE_DIST,
            padding=CROP_PADDING,
            min_box_size=MIN_BOX_SIZE,
            max_coverage_pct=MAX_MASK_COVERAGE_PCT
        )
        
        # --- ADAPTED: Handle case where pipeline returns None due to exceeding max coverage ---
        if result_frame is None:
            discard_max_coverage += 1
            total_processing_time += (time.time() - start_time)
            pbar.update(1)
            continue

        # Calculate coverage by checking non-zero pixels in the masked output frame
        gray_result = cv2.cvtColor(result_frame, cv2.COLOR_BGR2GRAY)
        non_zero_pixels = cv2.countNonZero(gray_result)
        coverage_pct = (non_zero_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

        if coverage_pct < MIN_MASK_COVERAGE_PCT:
            discard_min_coverage += 1
            cv2.imwrite(os.path.join(discard_dir, f"discard_min_{curr_frame_name}"), result_frame)
        elif coverage_pct > MAX_MASK_COVERAGE_PCT:
            discard_max_coverage += 1
            cv2.imwrite(os.path.join(discard_dir, f"discard_max_{curr_frame_name}"), result_frame)
        else:
            base_name = os.path.splitext(curr_frame_name)[0]
            cv2.imwrite(os.path.join(out_dir, f"processed_frame_{idx:06d}.png"), result_frame)
            
            # Save individual cluster crops for YOLO
            for c_idx, crop in enumerate(crops):
                crop_filename = f"{base_name}_crop_{c_idx}.png"
                cv2.imwrite(os.path.join(yolo_crops_dir, crop_filename), crop)
                
            saved_count += 1

        total_processing_time += (time.time() - start_time)
        pbar.update(1)

    pbar.close()

    avg_time = (total_processing_time / total_sets) if total_sets > 0 else 0.0
    avg_fps = (1.0 / avg_time) if avg_time > 0 else 0.0

    # Count total cluster crop files saved in the output folder
    total_cluster_crops = len([name for name in os.listdir(yolo_crops_dir) if os.path.isfile(os.path.join(yolo_crops_dir, name))])

    stats_report = f"""
==========================================
PART 2: FRAME PROCESSING STATISTICS REPORT
==========================================
Pipeline Name              : {PIPELINE_NAME}
Total Sets Evaluated       : {total_sets}
Successfully Saved Frames  : {saved_count}
Total YOLO Cluster Crops   : {total_cluster_crops}
------------------------------------------
DISCARD BREAKDOWN:
- Discarded (< Min {MIN_MASK_COVERAGE_PCT}%)   : {discard_min_coverage}
- Discarded (> Max {MAX_MASK_COVERAGE_PCT}%)  : {discard_max_coverage}
------------------------------------------
PERFORMANCE METRICS:
Total Processing Time      : {total_processing_time:.4f} seconds
Avg Time per Frame         : {avg_time:.4f} seconds/frame
Average Processing Speed   : {avg_fps:.2f} FPS
==========================================
"""
    print(stats_report)

    csv_headers = [
        "Pipeline_Name", "Total_Sets_Evaluated", "Successfully_Saved_Frames", "Total_YOLO_Cluster_Crops",
        "Discarded_Min_Coverage", "Discarded_Max_Coverage", 
        "Total_Processing_Time_Sec", "Avg_Time_Per_Frame_Sec", "Avg_FPS"
    ]
    csv_row = [
        PIPELINE_NAME, total_sets, saved_count, total_cluster_crops,
        discard_min_coverage, discard_max_coverage,
        f"{total_processing_time:.4f}", f"{avg_time:.4f}", f"{avg_fps:.2f}"
    ]

    with open(STATS_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        writer.writerow(csv_row)

if __name__ == "__main__":
    process_extracted_frames(RAW_FRAMES_DIR, OUTPUT_DIR, DISCARDED_DIR, YOLO_CROPS_DIR)