import cv2
import os
import shutil
import time
import csv
from pipeline_core import process_frame, process_frame_absolute

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS
# ==========================================
# Directory containing raw extracted frames for the main pipeline
RAW_FRAMES_DIR = "RawExtractedFrames"                

# Directories for single-frame isolated parameter tests
TEST_FRAMES_DIR = os.path.join("TestRes", "TestFrames")               
TEST_OUTPUT_DIR = os.path.join("TestRes", "Isolated_Tests_Output")    

# Main root directory for full pipeline output
PROCESSED_FRAMES_DIR = "ProcessedFrames"
OUTPUT_DIR = os.path.join(PROCESSED_FRAMES_DIR, "ProcessedFrame_Output") 
DISCARDED_DIR = os.path.join(PROCESSED_FRAMES_DIR, "DiscardedFrames_Output")
STATS_FILE = os.path.join(PROCESSED_FRAMES_DIR, "processing_stats.csv")

PIPELINE_NAME = "3-Frame Motion Likelihood (t-1, t, t+1)"

# 3 frame parameters
DEFAULT_BLUR_SIZE = 5                               
DEFAULT_DOWNSCALE_RATIO = 0.75   
DEFAULT_THRESHOLD = 45          
DEFAULT_BUFFER_SIZE = 20    

# --- CLUSTERING PARAMETERS ---
MIN_CLUSTER_SIDE = 45                     
MIN_CLUSTER_AREA = MIN_CLUSTER_SIDE ** 2  
MERGE_DISTANCE = 100                      
CROP_BOX_SIZE = 150                       

# --- COVERAGE THRESHOLD PARAMETERS ---
MIN_MASK_COVERAGE_PCT = 0.0   
MAX_MASK_COVERAGE_PCT = 50.0  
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
# TEST FUNCTION: ISOLATED PARAMETER TESTING 
# ==========================================
def run_isolated_parameter_test(param_to_test="blur_size", test_values=[0, 5, 6, 10]):
    print(f"\n==========================================")
    print(f"STARTING ISOLATED PARAMETER TEST")
    print(f"==========================================")
    setup_folder(TEST_OUTPUT_DIR)

    path_prev = os.path.join(TEST_FRAMES_DIR, "base_test_frame1.png")
    path_curr = os.path.join(TEST_FRAMES_DIR, "base_test_frame2.png")
    path_next = os.path.join(TEST_FRAMES_DIR, "base_test_frame3.png")

    frame_prev = cv2.imread(path_prev)
    frame_curr = cv2.imread(path_curr)
    frame_next = cv2.imread(path_next)

    if frame_prev is None or frame_curr is None or frame_next is None:
        print(f"Error: Could not load real test frames from '{TEST_FRAMES_DIR}'.")
        return

    orig_shape = frame_curr.shape[:2]
    processed_results = []

    print(f"Isolating parameter: [{param_to_test}] across values: {test_values}\n")

    for val in test_values:
        current_params = {
            "blur_size": DEFAULT_BLUR_SIZE,
            "downscale_ratio": DEFAULT_DOWNSCALE_RATIO,
            "threshold": DEFAULT_THRESHOLD,
            "buffer_size": DEFAULT_BUFFER_SIZE,
            "min_cluster_area": MIN_CLUSTER_AREA,
            "merge_dist": MERGE_DISTANCE,
            "box_size": CROP_BOX_SIZE
        }
        current_params[param_to_test] = val

        print(f"Testing {param_to_test} = {val}...")
        
        # Pipeline now returns only the result_frame
        res_frame = process_frame(
            frame_prev, frame_curr, frame_next,
            orig_shape=orig_shape,
            blur_size=current_params["blur_size"],
            downscale_ratio=current_params["downscale_ratio"],
            threshold=current_params["threshold"],
            buffer_size=current_params["buffer_size"],
            min_cluster_area=current_params["min_cluster_area"],
            merge_dist=current_params["merge_dist"],
            box_size=current_params["box_size"]
        )

        if res_frame is not None:
            display_img = res_frame.copy()
            label_text = f"{param_to_test}={val}"
            cv2.putText(display_img, label_text, (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
            cv2.putText(display_img, label_text, (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            file_path = os.path.join(TEST_OUTPUT_DIR, f"test_{param_to_test}_{val}.png")
            cv2.imwrite(file_path, display_img)
            processed_results.append(display_img)

    if processed_results:
        target_height = 400
        resized_results = []
        for img in processed_results:
            h, w = img.shape[:2]
            target_width = int(target_height * (w / h))
            resized_results.append(cv2.resize(img, (target_width, target_height)))

        comparison_grid = cv2.hconcat(resized_results)
        grid_path = os.path.join(TEST_OUTPUT_DIR, f"comparison_grid_{param_to_test}.png")
        cv2.imwrite(grid_path, comparison_grid)
        print(f"\nParameter test finished! Outputs saved inside '{TEST_OUTPUT_DIR}/'.\n")

# ==========================================
# MAIN BATCH PROCESSING PIPELINE
# ==========================================
def process_extracted_frames(raw_dir, out_dir, discard_dir):
    print(f"==========================================")
    print(f"STARTING FULL BATCH FRAME PIPELINE")
    print(f"==========================================")
    os.makedirs(PROCESSED_FRAMES_DIR, exist_ok=True)
    setup_folder(out_dir)
    setup_folder(discard_dir)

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

    print(f"Processing {len(frame_files)} frames from '{raw_dir}'...\n")

    for idx, i in enumerate(range(len(frame_files) - 2), start=1):
        file_prev = os.path.join(raw_dir, frame_files[i])
        file_curr = os.path.join(raw_dir, frame_files[i+1])
        file_next = os.path.join(raw_dir, frame_files[i+2])

        frame_prev = cv2.imread(file_prev)
        frame_curr = cv2.imread(file_curr)
        frame_next = cv2.imread(file_next)

        curr_frame_name = frame_files[i+1]
        total_sets += 1
        start_time = time.time()

        # Pipeline now returns only the final frame
        result_frame = process_frame(
            frame_prev, frame_curr, frame_next,
            orig_shape=orig_shape,
            blur_size=DEFAULT_BLUR_SIZE,
            downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
            threshold=DEFAULT_THRESHOLD,
            buffer_size=DEFAULT_BUFFER_SIZE,
            min_cluster_area=MIN_CLUSTER_AREA,
            merge_dist=MERGE_DISTANCE,
            box_size=CROP_BOX_SIZE
        )
        
        # Calculate coverage by checking non-zero pixels in the masked output frame
        gray_result = cv2.cvtColor(result_frame, cv2.COLOR_BGR2GRAY)
        non_zero_pixels = cv2.countNonZero(gray_result)
        coverage_pct = (non_zero_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

        if coverage_pct < MIN_MASK_COVERAGE_PCT:
            print(f"Frame {curr_frame_name} discarded: Coverage {coverage_pct:.2f}% below min.")
            discard_min_coverage += 1
            cv2.imwrite(os.path.join(discard_dir, f"discard_min_{curr_frame_name}"), result_frame)
        elif coverage_pct > MAX_MASK_COVERAGE_PCT:
            print(f"Frame {curr_frame_name} discarded: Coverage {coverage_pct:.2f}% exceeds max.")
            discard_max_coverage += 1
            cv2.imwrite(os.path.join(discard_dir, f"discard_max_{curr_frame_name}"), result_frame)
        else:
            cv2.imwrite(os.path.join(out_dir, f"processed_frame_{idx:06d}.png"), result_frame)
            saved_count += 1

        total_processing_time += (time.time() - start_time)

    avg_time = (total_processing_time / total_sets) if total_sets > 0 else 0.0
    avg_fps = (1.0 / avg_time) if avg_time > 0 else 0.0

    stats_report = f"""
==========================================
PART 2: FRAME PROCESSING STATISTICS REPORT
==========================================
Pipeline Name              : {PIPELINE_NAME}
Total Sets Evaluated       : {total_sets}
Successfully Saved Frames  : {saved_count}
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
        "Pipeline_Name", "Total_Sets_Evaluated", "Successfully_Saved_Frames",
        "Discarded_Min_Coverage", "Discarded_Max_Coverage", 
        "Total_Processing_Time_Sec", "Avg_Time_Per_Frame_Sec", "Avg_FPS"
    ]
    csv_row = [
        PIPELINE_NAME, total_sets, saved_count,
        discard_min_coverage, discard_max_coverage,
        f"{total_processing_time:.4f}", f"{avg_time:.4f}", f"{avg_fps:.2f}"
    ]

    with open(STATS_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        writer.writerow(csv_row)

if __name__ == "__main__":
    process_extracted_frames(RAW_FRAMES_DIR, OUTPUT_DIR, DISCARDED_DIR)