import cv2
import os
import shutil
import numpy as np
import time
import csv

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS (PART 2)
# ==========================================
RAW_FRAMES_DIR = "RawExtractedFrames"
OUTPUT_DIR = "ProcessedFrame_Output" 
DISCARDED_DIR = "DiscardedFrames_Output"
STATS_FILE = "processing_stats.csv"

PIPELINE_NAME = "3-Frame Motion Likelihood (t-1, t, t+1)"

GAUSSIAN_BLUR_SIZE = 5                 
DOWNSCALE_RATIO = 0.5   
THRESHOLD = 40          
BUFFER_SIZE = 15        

# --- COVERAGE THRESHOLD PARAMETERS ---
MIN_MASK_COVERAGE_PCT = 0.0   # Discard if mask covers less than 2% of the frame
MAX_MASK_COVERAGE_PCT = 50.0  # Discard if mask covers more than 50% of the frame
# ==========================================

def setup_folder(folder_path):
    """Checks if the folder exists, creates it, or wipes it clean."""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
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
    return gray, resized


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


def op_create_motion_enhanced_image(original_downscaled_bgr, motion_likelihood):
    """Operation: Red-pixel conversion."""
    b, g, r = cv2.split(original_downscaled_bgr)
    M_b = cv2.addWeighted(b, 0.5, r, 0.5, 0)
    return cv2.merge((M_b, g, motion_likelihood))


# ==========================================
# PREPROCESS PIPELINE (3-FRAME LIKELIHOOD)
# ==========================================

def preprocess_pipeline(frame_prev, frame_curr, frame_next, orig_shape, blur_size=5, downscale_ratio=0.5, threshold=40, buffer_size=15):
    # Process all three frames using blur and downscale
    gray_prev, _ = op_blur_and_downscale(frame_prev, blur_size, downscale_ratio)
    gray_curr, down_curr = op_blur_and_downscale(frame_curr, blur_size, downscale_ratio)
    gray_next, _ = op_blur_and_downscale(frame_next, blur_size, downscale_ratio)
    
    # Compute 3-frame motion likelihood and generate the mask
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)
    mask = op_create_buffered_mask(likelihood, threshold, buffer_size, orig_shape)
    
    # Apply mask to current frame
    result_frame = op_apply_mask_to_frame(frame_curr, mask)
    
    return mask, result_frame
  

# ==========================================
# MAIN PROCESSING LOOP WITH TIMING & STATS
# ==========================================
def process_extracted_frames(raw_dir, out_dir, discard_dir):
    setup_folder(out_dir)
    setup_folder(discard_dir)
    
    frame_files = sorted([f for f in os.listdir(raw_dir) if f.endswith('.png')])
    if len(frame_files) < 3:
        print("Not enough frames extracted to process (minimum 3 required).")
        return

    # Read the first frame once to calculate the dimensions (orig_shape) globally
    sample_frame = cv2.imread(os.path.join(raw_dir, frame_files[0]))
    if sample_frame is None:
        print("Error: Could not read sample frame.")
        return
    orig_shape = sample_frame.shape[:2]
    total_pixels = orig_shape[0] * orig_shape[1]

    # Metrics counters
    total_sets = 0
    saved_count = 0
    discard_min_coverage = 0
    discard_max_coverage = 0
    total_processing_time = 0.0

    for i in range(len(frame_files) - 2):
        file_prev = os.path.join(raw_dir, frame_files[i])
        file_curr = os.path.join(raw_dir, frame_files[i+1])
        file_next = os.path.join(raw_dir, frame_files[i+2])
        
        frame_prev = cv2.imread(file_prev)
        frame_curr = cv2.imread(file_curr)
        frame_next = cv2.imread(file_next)
        
        curr_frame_id_str = frame_files[i+1].split('_')[1].split('.')[0]
        total_sets += 1
        
        start_time = time.time()
        
        # Pass frames into the 3-frame motion pipeline
        mask, result_frame = preprocess_pipeline(
            frame_prev, frame_curr, frame_next, 
            orig_shape=orig_shape,
            blur_size=GAUSSIAN_BLUR_SIZE, 
            downscale_ratio=DOWNSCALE_RATIO, 
            threshold=THRESHOLD, 
            buffer_size=BUFFER_SIZE
        )
        
        # Calculate mask coverage percentage
        non_zero_pixels = cv2.countNonZero(mask)
        coverage_pct = (non_zero_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

        # Discard Logic Evaluation & Saving to Respective Folders
        if coverage_pct < MIN_MASK_COVERAGE_PCT:
            print(f"Frame {curr_frame_id_str} discarded: Coverage {coverage_pct:.2f}% below min limit ({MIN_MASK_COVERAGE_PCT}%).")
            discard_min_coverage += 1
            cv2.imwrite(os.path.join(discard_dir, f"frame_{curr_frame_id_str}_min.png"), result_frame)
        elif coverage_pct > MAX_MASK_COVERAGE_PCT:
            print(f"Frame {curr_frame_id_str} discarded: Coverage {coverage_pct:.2f}% exceeds max limit ({MAX_MASK_COVERAGE_PCT}%).")
            discard_max_coverage += 1
            cv2.imwrite(os.path.join(discard_dir, f"frame_{curr_frame_id_str}_max.png"), result_frame)
        else:
            cv2.imwrite(os.path.join(out_dir, f"frame_{curr_frame_id_str}_processed.png"), result_frame)
            saved_count += 1
            
        frame_duration = time.time() - start_time
        total_processing_time += frame_duration

    # Compute Performance Metrics
    avg_time = (total_processing_time / total_sets) if total_sets > 0 else 0.0
    avg_fps = (1.0 / avg_time) if avg_time > 0 else 0.0

    # Build Console Stats Report Layout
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

    # Print report to the console
    print(stats_report)

    # Write Stats to CSV File
    csv_headers = [
        "Pipeline_Name",
        "Total_Sets_Evaluated",
        "Successfully_Saved_Frames",
        "Discarded_Min_Coverage",
        "Discarded_Max_Coverage",
        "Total_Processing_Time_Sec",
        "Avg_Time_Per_Frame_Sec",
        "Avg_FPS"
    ]
    
    csv_row = [
        PIPELINE_NAME,
        total_sets,
        saved_count,
        discard_min_coverage,
        discard_max_coverage,
        f"{total_processing_time:.4f}",
        f"{avg_time:.4f}",
        f"{avg_fps:.2f}"
    ]

    with open(STATS_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        writer.writerow(csv_row)

    print(f"Statistics successfully exported to '{STATS_FILE}'.")

if __name__ == "__main__":
    print(f"--- STARTING PART 2: FRAME PROCESSING ---")
    process_extracted_frames(RAW_FRAMES_DIR, OUTPUT_DIR, DISCARDED_DIR)