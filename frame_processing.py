import cv2
import os
import shutil
import numpy as np
import time
import csv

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

# 2 frame  Parameters
# DEFAULT_BLUR_SIZE = 5                           
# DEFAULT_DOWNSCALE_RATIO = 0.75   
# DEFAULT_THRESHOLD = 20          
# DEFAULT_BUFFER_SIZE = 15        

# 3 frame
DEFAULT_BLUR_SIZE = 5                           
DEFAULT_DOWNSCALE_RATIO = 0.75   
DEFAULT_THRESHOLD = 40          
DEFAULT_BUFFER_SIZE = 15      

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
# ISOLATED DEDICATED FUNCTIONS
# ==========================================

def op_blur_and_downscale(image, blur_size, downscale_ratio):
    """
    Operation: Blurring and Downscaling.
    Downscales the image, converts to grayscale, and applies Gaussian Blur 
    unless blur_size is 0 or less.
    """
    h, w = image.shape[:2]
    new_w = int(w * downscale_ratio)
    new_h = int(h * downscale_ratio)
    
    if blur_size > 0:
        b_size = blur_size + 1 if blur_size % 2 == 0 else blur_size
        work_image = cv2.GaussianBlur(image, (b_size, b_size), 0)
    else:
        work_image = image
        
    resized = cv2.resize(work_image, (new_w, new_h))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return gray


def op_absolute_intensity_difference(gray_curr, gray_prev):
    """Operation: Absolute Intensity Difference between pixels (t and t-1)."""
    return cv2.absdiff(gray_curr, gray_prev)


def op_create_buffered_mask(feature_map, threshold, buffer_size, target_shape):
    """Operation: Creation of the Mask."""
    _, mask = cv2.threshold(feature_map, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((buffer_size, buffer_size), np.uint8)
    binary_mask = cv2.dilate(mask, kernel, iterations=1)
    
    upscaled_mask = cv2.resize(binary_mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return upscaled_mask


def op_apply_mask_to_frame(frame_bgr, upscaled_mask):
    """Applies the binary mask to a full-resolution BGR frame."""
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=upscaled_mask)


def op_motion_likelihood(gray_prev, gray_curr, gray_next):
    """Operation: Method 1 Motion Likelihood Equations (t-1, t, t+1)."""
    delta_B_k = cv2.absdiff(gray_curr, gray_prev)
    delta_B_k_plus_1 = cv2.absdiff(gray_next, gray_curr)
    return cv2.add(delta_B_k, delta_B_k_plus_1)


# ==========================================
# PREPROCESS PIPELINE (3-FRAME LIKELIHOOD)
# ==========================================

def preprocess_pipeline(frame_prev, frame_curr, frame_next, orig_shape, blur_size=5, downscale_ratio=0.5, threshold=40, buffer_size=15):
    gray_prev = op_blur_and_downscale(frame_prev, blur_size, downscale_ratio)
    gray_curr = op_blur_and_downscale(frame_curr, blur_size, downscale_ratio)
    gray_next = op_blur_and_downscale(frame_next, blur_size, downscale_ratio)
    
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)
    
    # likelihood = op_absolute_intensity_difference(gray_prev, gray_curr)
    mask = op_create_buffered_mask(likelihood, threshold, buffer_size, orig_shape)
    result_frame = op_apply_mask_to_frame(frame_curr, mask)
    
    return mask, result_frame


# ==========================================
# TEST FUNCTION: ISOLATED PARAMETER TESTING (USES TestRes/TestFrames)
# ==========================================
def run_isolated_parameter_test(param_to_test="blur_size", test_values=[0, 5, 6, 10]):
    """
    Runs isolated parameter testing specifically using base test frames from 
    TEST_FRAMES_DIR ('TestRes/TestFrames') and outputs to TEST_OUTPUT_DIR.
    """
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
        print(f"Ensure base_test_frame1.png, base_test_frame2.png, and base_test_frame3.png exist inside '{TEST_FRAMES_DIR}'.")
        return

    orig_shape = frame_curr.shape[:2]
    processed_results = []

    print(f"Isolating parameter: [{param_to_test}] across values: {test_values}\n")

    for val in test_values:
        current_params = {
            "blur_size": DEFAULT_BLUR_SIZE,
            "downscale_ratio": DEFAULT_DOWNSCALE_RATIO,
            "threshold": DEFAULT_THRESHOLD,
            "buffer_size": DEFAULT_BUFFER_SIZE
        }
        current_params[param_to_test] = val

        print(f"Testing {param_to_test} = {val}...")
        mask, res_frame = preprocess_pipeline(
            frame_prev, frame_curr, frame_next,
            orig_shape=orig_shape,
            blur_size=current_params["blur_size"],
            downscale_ratio=current_params["downscale_ratio"],
            threshold=current_params["threshold"],
            buffer_size=current_params["buffer_size"]
        )

        if res_frame is not None:
            display_img = res_frame.copy()
            label_text = f"{param_to_test}={val}"
            cv2.putText(display_img, label_text, (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
            cv2.putText(display_img, label_text, (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            file_path = os.path.join(TEST_OUTPUT_DIR, f"test_{param_to_test}_{val}.png")
            cv2.imwrite(file_path, display_img)
            print(f" -> Saved image: {file_path}")

            processed_results.append(display_img)

    if processed_results:
        target_height = 400
        resized_results = []
        for img in processed_results:
            h, w = img.shape[:2]
            target_width = int(target_height * (w / h))
            resized_results.append(cv2.resize(img, (target_width, target_height)))

        comparison_grid = cv2.hconcat(resized_results)
        grid_filename = f"comparison_grid_{param_to_test}.png"
        grid_path = os.path.join(TEST_OUTPUT_DIR, grid_filename)
        cv2.imwrite(grid_path, comparison_grid)

        print(f"\nParameter test finished! Outputs saved inside '{TEST_OUTPUT_DIR}/'.\n")


# ==========================================
# MAIN BATCH PROCESSING PIPELINE (USES RawExtractedFrames)
# ==========================================
def process_extracted_frames(raw_dir, out_dir, discard_dir):
    """Processes all raw frames inside RawExtractedFrames into ProcessedFrames/ structure."""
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

        mask, result_frame = preprocess_pipeline(
            frame_prev, frame_curr, frame_next,
            orig_shape=orig_shape,
            blur_size=DEFAULT_BLUR_SIZE,
            downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
            threshold=DEFAULT_THRESHOLD,
            buffer_size=DEFAULT_BUFFER_SIZE
        )

        non_zero_pixels = cv2.countNonZero(mask)
        coverage_pct = (non_zero_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

        if coverage_pct < MIN_MASK_COVERAGE_PCT:
            print(f"Frame {curr_frame_name} discarded: Coverage {coverage_pct:.2f}% below min ({MIN_MASK_COVERAGE_PCT}%).")
            discard_min_coverage += 1
            cv2.imwrite(os.path.join(discard_dir, f"discard_min_{curr_frame_name}"), result_frame)
        elif coverage_pct > MAX_MASK_COVERAGE_PCT:
            print(f"Frame {curr_frame_name} discarded: Coverage {coverage_pct:.2f}% exceeds max ({MAX_MASK_COVERAGE_PCT}%).")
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

    print(f"Statistics successfully exported to '{STATS_FILE}'.")


if __name__ == "__main__":
    # 1. Run parameter test on TestRes/TestFrames
    # run_isolated_parameter_test(param_to_test="blur_size", test_values=[0, 5, 6, 10])

    # 2. Run full pipeline batch processing on RawExtractedFrames
    process_extracted_frames(RAW_FRAMES_DIR, OUTPUT_DIR, DISCARDED_DIR)