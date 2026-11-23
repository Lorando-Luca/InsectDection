import cv2
import numpy as np
import math
import os
import shutil
import time

# ==========================================
# GLOBAL PARAMETERS
# ==========================================
LOW_COVERAGE_PCT = 0.1
HIGH_COVERAGE_PCT = 50.0

DEFAULT_BLUR_SIZE = 5
DEFAULT_DOWNSCALE_RATIO = 0.75
DEFAULT_THRESHOLD = 75
MIN_CLUSTER_AREA = 1000
MERGE_DIST = 120
MIN_BOX_SIZE = 100
MAX_MASK_COVERAGE_PCT = HIGH_COVERAGE_PCT

# ==========================================
# ISOLATED DEDICATED FUNCTIONS
# ==========================================

def op_blur_and_downscale(image_bgr, blur_size, downscale_ratio):
    h, w = image_bgr.shape[:2]
    new_w = int(w * downscale_ratio)
    new_h = int(h * downscale_ratio)
    
    if blur_size > 0:
        b_size = blur_size + 1 if blur_size % 2 == 0 else blur_size
        work_image = cv2.GaussianBlur(image_bgr, (b_size, b_size), 0)
    else:
        work_image = image_bgr
        
    resized = cv2.resize(work_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized

def op_to_grayscale(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

def op_get_green_mask(image_bgr):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_green = np.array([40, 140, 45])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    return green_mask

def op_motion_likelihood(prev_gray, curr_gray, next_gray):
    delta_B_k = cv2.absdiff(curr_gray, prev_gray)
    delta_B_k_plus_1 = cv2.absdiff(next_gray, curr_gray)
    return cv2.add(delta_B_k, delta_B_k_plus_1)

def op_cluster_and_box_mask(binary_mask, min_area, merge_dist, min_box_size=60, fixed_box_size=None):
    """
    Clusters the mask, merges nearby centroids, and draws bounding boxes.
    Uses connectivity=8 to prevent blocky/upscaled masks from splitting at diagonal corners.
<<<<<<< Updated upstream
=======
    Greedy Euclidean Centroid Merging for clustering.
>>>>>>> Stashed changes
    """
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    valid_components = []
    
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        valid_components.append({
            'centroid': (int(centroids[i][0]), int(centroids[i][1])),
            'stat': stats[i].copy()
        })
        
    # --- CENTROID MERGING ---
    merged_groups = []
    for comp in valid_components:
        cx, cy = comp['centroid']
        merged = False
        for group in merged_groups:
            gcx, gcy = group['centroid']
            if abs(cx - gcx) < merge_dist and abs(cy - gcy) < merge_dist:
                if math.hypot(cx - gcx, cy - gcy) < merge_dist:
                    group['centroid'] = (int((cx + gcx) / 2), int((cy + gcy) / 2))
                    x1 = min(group['stat'][cv2.CC_STAT_LEFT], comp['stat'][cv2.CC_STAT_LEFT])
                    y1 = min(group['stat'][cv2.CC_STAT_TOP], comp['stat'][cv2.CC_STAT_TOP])
                    x2 = max(group['stat'][cv2.CC_STAT_LEFT] + group['stat'][cv2.CC_STAT_WIDTH], 
                             comp['stat'][cv2.CC_STAT_LEFT] + comp['stat'][cv2.CC_STAT_WIDTH])
                    y2 = max(group['stat'][cv2.CC_STAT_TOP] + group['stat'][cv2.CC_STAT_HEIGHT], 
                             comp['stat'][cv2.CC_STAT_TOP] + comp['stat'][cv2.CC_STAT_HEIGHT])
                    group['stat'][cv2.CC_STAT_LEFT] = x1
                    group['stat'][cv2.CC_STAT_TOP] = y1
                    group['stat'][cv2.CC_STAT_WIDTH] = x2 - x1
                    group['stat'][cv2.CC_STAT_HEIGHT] = y2 - y1
                    merged = True
                    break
        if not merged:
            merged_groups.append(comp)
            
    debug_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    height, width = binary_mask.shape[:2]
    new_mask = np.zeros((height, width), dtype=np.uint8)
    
    bboxes = []
    for group in merged_groups:
        cx, cy = group['centroid']
        cv2.circle(debug_mask, (cx, cy), 5, (0, 0, 255), -1)
        
        if fixed_box_size is not None and fixed_box_size > 0:
            # Fixed-size box drawing (for LOW movement)
            startX = max(0, cx - fixed_box_size // 2)
            startY = max(0, cy - fixed_box_size // 2)
            endX = min(width, cx + fixed_box_size // 2)
            endY = min(height, cy + fixed_box_size // 2)
        else:
            # Adaptive box drawing (for NORMAL movement)
            stat = group['stat']
            bx = stat[cv2.CC_STAT_LEFT]
            by = stat[cv2.CC_STAT_TOP]
            bw = stat[cv2.CC_STAT_WIDTH]
            bh = stat[cv2.CC_STAT_HEIGHT]
            
            if bw < min_box_size:
                diff = min_box_size - bw
                bx = max(0, bx - diff // 2)
                bw = min_box_size
            if bh < min_box_size:
                diff = min_box_size - bh
                by = max(0, by - diff // 2)
                bh = min_box_size
                
            startX = max(0, bx)
            startY = max(0, by)
            endX = min(width, bx + bw)
            endY = min(height, by + bh)
        
        cv2.rectangle(new_mask, (startX, startY), (endX, endY), 255, -1)
        bboxes.append((startX, startY, endX, endY))
        
    return new_mask, debug_mask, bboxes
<<<<<<< Updated upstream
=======

def op_discard_big_components(
    binary_mask,      # Input 8-bit binary mask (0 = background, 255 = foreground)
    erode_size=10,    # Erosion (px) to wipe out small insects while keeping solidified plant leaves
    dilate_size=70,   # Dilation (px) to restore plant shapes (keep close to erode_size so it doesn't cover the whole frame)
    skip_erosion=False
):
    """
    Discards large components (e.g., plant leaves) by isolating them via 
    erosion + dilation.
    """
    # 1. Erosion: erases small insects; solidified big plant leaves survive
    if not skip_erosion and erode_size > 0:
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
        working_mask = cv2.erode(binary_mask, erode_kernel, iterations=1)
    else:
        working_mask = binary_mask

    # 2. Dilation: expands surviving cores back to (or slightly beyond) leaf size
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    big_plant_zone = cv2.dilate(working_mask, dilate_kernel, iterations=1)

    return big_plant_zone
>>>>>>> Stashed changes
    
def op_apply_mask_to_frame(frame_bgr, final_mask):
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=final_mask)

# ==========================================
# PRODUCTION INFERENCE FUNCTION
# ==========================================
def process_frame(
    frame_prev, frame_curr, frame_next,
    orig_shape=None,
    blur_size=DEFAULT_BLUR_SIZE,
    downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
    threshold=DEFAULT_THRESHOLD,
    min_cluster_area=MIN_CLUSTER_AREA,
    merge_dist=MERGE_DIST,
    min_box_size=MIN_BOX_SIZE,
    max_coverage_pct=MAX_MASK_COVERAGE_PCT
):
    """
    Runs the 3-mode motion detection pipeline in-memory without saving any images.
    Returns (result_frame, crops) where crops is a list of ROI numpy arrays.
    """
    blur_prev = op_blur_and_downscale(frame_prev, blur_size, downscale_ratio)
    blur_curr = op_blur_and_downscale(frame_curr, blur_size, downscale_ratio)
    blur_next = op_blur_and_downscale(frame_next, blur_size, downscale_ratio)
    
    target_shape = blur_curr.shape[:2]
    total_target_pixels = target_shape[0] * target_shape[1]

    gray_prev = op_to_grayscale(blur_prev)
    gray_curr = op_to_grayscale(blur_curr)
    gray_next = op_to_grayscale(blur_next)

    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)

    # Initial threshold
    _, raw_binary_mask = cv2.threshold(likelihood, threshold, 255, cv2.THRESH_BINARY)

    # Apply green mask and remove green pixels
    green_mask = op_get_green_mask(blur_curr)
    clean_mask = raw_binary_mask.copy()
    clean_mask[green_mask > 0] = 0

    # --- 3-MODE COVERAGE LOGIC ---
    non_zero_count = cv2.countNonZero(clean_mask)
    coverage_pct = (non_zero_count / total_target_pixels) * 100.0 if total_target_pixels > 0 else 0.0

    bboxes = []
    final_mask = None

    if coverage_pct > max_coverage_pct:
        height, width = target_shape
        bboxes = [(0, 0, width, height)]
        final_mask = np.ones((height, width), dtype=np.uint8) * 255

    elif coverage_pct < LOW_COVERAGE_PCT:
        fixed_box_size = 150
        final_mask, _, bboxes = op_cluster_and_box_mask(
            clean_mask,
            min_area=min_cluster_area,
            merge_dist=merge_dist,
            fixed_box_size=fixed_box_size
        )

    else:
        normal_mode_threshold = 75
        _, updated_raw = cv2.threshold(likelihood, normal_mode_threshold, 255, cv2.THRESH_BINARY)
        updated_clean = updated_raw.copy()
        updated_clean[green_mask > 0] = 0

        final_mask, _, bboxes = op_cluster_and_box_mask(
            updated_clean,
            min_area=min_cluster_area,
            merge_dist=merge_dist,
            min_box_size=min_box_size,
            fixed_box_size=None
        )

    # Scale outputs to orig_shape if specified and different from processing shape
    if orig_shape is not None and orig_shape[:2] != target_shape:
        orig_h, orig_w = orig_shape[:2]
        scale_x = orig_w / target_shape[1]
        scale_y = orig_h / target_shape[0]

        upscaled_final_mask = cv2.resize(final_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        base_frame = frame_curr if frame_curr.shape[:2] == (orig_h, orig_w) else cv2.resize(frame_curr, (orig_w, orig_h))
        result_frame = op_apply_mask_to_frame(base_frame, upscaled_final_mask)

        crops = []
        for (startX, startY, endX, endY) in bboxes:
            sx = max(0, int(startX * scale_x))
            sy = max(0, int(startY * scale_y))
            ex = min(orig_w, int(endX * scale_x))
            ey = min(orig_h, int(endY * scale_y))
            crops.append(base_frame[sy:ey, sx:ex])
    else:
        result_frame = op_apply_mask_to_frame(blur_curr, final_mask)
        crops = [gray_curr[startY:endY, startX:endX] for (startX, startY, endX, endY) in bboxes]

    return result_frame, crops

# ==========================================
# TEST FUNCTION
# ==========================================
def setup_folder(folder_path):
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

def run_pipeline_test(input_dir, output_dir, save_intermediate=True):
    if save_intermediate:
        setup_folder(output_dir)

    if not os.path.exists(input_dir):
        print(f"Error: Directory '{input_dir}' does not exist.")
        return

    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    frame_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)])

    if len(frame_files) < 3:
        print(f"Error: Found only {len(frame_files)} frames. At least 3 are required.")
        return

    print(f"Found frames: {frame_files[:3]}")
    
    frame_prev = cv2.imread(os.path.join(input_dir, frame_files[0]))
    frame_curr = cv2.imread(os.path.join(input_dir, frame_files[1]))
    frame_next = cv2.imread(os.path.join(input_dir, frame_files[2]))

    # Default parameters
    blur_size = 5
    downscale_ratio = 0.75
<<<<<<< Updated upstream
    threshold = 40
    buffer_size = 25
=======
    low_mode_threshold = 40
    normal_mode_threshold = 75
>>>>>>> Stashed changes
    min_cluster_area = 1000
    merge_dist = 120
    min_box_size = 150

    print("Starting pipeline test execution...")
    start_time = time.perf_counter()

    blur_prev = op_blur_and_downscale(frame_prev, blur_size, downscale_ratio)
    blur_curr = op_blur_and_downscale(frame_curr, blur_size, downscale_ratio)
    blur_next = op_blur_and_downscale(frame_next, blur_size, downscale_ratio)
<<<<<<< Updated upstream
    target_shape = blur_curr.shape[:2]
    total_target_pixels = target_shape[0] * target_shape[1]
    
=======

>>>>>>> Stashed changes
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "01_blur_downscale_curr.png"), blur_curr)

    gray_prev = op_to_grayscale(blur_prev)
    gray_curr = op_to_grayscale(blur_curr)
    gray_next = op_to_grayscale(blur_next)
    
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "02_grayscale_curr.png"), gray_curr)
    
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)

    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "03_motion_likelihood.png"), likelihood)

<<<<<<< Updated upstream
    # Initial threshold
    _, raw_binary_mask = cv2.threshold(likelihood, threshold, 255, cv2.THRESH_BINARY)
    
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "06_threshold_binary_mask.png"), raw_binary_mask)
    
    # Apply green mask and remove green pixels
    green_mask = op_get_green_mask(blur_curr)
    clean_mask = raw_binary_mask.copy()
    clean_mask[green_mask > 0] = 0
    
=======
    _, mask = cv2.threshold(likelihood, low_mode_threshold, 255, cv2.THRESH_BINARY)

    # Check coverage; if not in low mode (>= 0.1%), re-threshold at 75
    total_pixels = mask.shape[0] * mask.shape[1]
    coverage_pct = (cv2.countNonZero(mask) / total_pixels) * 100.0 if total_pixels > 0 else 0.0
    is_low_mode = coverage_pct < LOW_COVERAGE_PCT

    if not is_low_mode:
        _, mask = cv2.threshold(likelihood, normal_mode_threshold, 255, cv2.THRESH_BINARY)

    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "04_threshold_mask.png"), mask)

    # Op B: Discard big components (skip erosion if in low mode)
    if is_low_mode:
        print(f"Mask coverage ({coverage_pct:.4f}%) is under {LOW_COVERAGE_PCT}%. Skipping erosion in op_discard_big_components.")

    mask = op_discard_big_components(mask, skip_erosion=is_low_mode)
>>>>>>> Stashed changes
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "04_green_pixels_detected.png"), green_mask)
        cv2.imwrite(os.path.join(output_dir, "05_likelihood_minus_green.png"), clean_mask)

<<<<<<< Updated upstream
    # --- CHECK HERE: 3-MODE COVERAGE LOGIC ---
    non_zero_count = cv2.countNonZero(clean_mask)
    coverage_pct = (non_zero_count / total_target_pixels) * 100.0 if total_target_pixels > 0 else 0.0
    print(f"Motion coverage is {coverage_pct:.1f}%")

    bboxes = []
    final_mask = None

    if coverage_pct > HIGH_COVERAGE_PCT:
        print("--> Mode: HIGH MOVEMENT. Returning full grayscale frame.")
        height, width = target_shape
        bboxes = [(0, 0, width, height)]
        final_mask = np.ones((height, width), dtype=np.uint8) * 255

    elif coverage_pct < LOW_COVERAGE_PCT:
        fixed_box_size = 150 
        buffer_size = 30
        print(f"--> Mode: LOW MOVEMENT. Using merged centroids and fixed box size ({fixed_box_size}).")
        
        # Buffer the base clean_mask
        base_mask = op_create_buffered_mask(clean_mask, 0, buffer_size, target_shape)
        if save_intermediate:
            cv2.imwrite(os.path.join(output_dir, "07_buffered_mask.png"), base_mask)
            
        final_mask, debug_mask, bboxes = op_cluster_and_box_mask(
            base_mask, 
            min_area=min_cluster_area, 
            merge_dist=merge_dist, 
            fixed_box_size=fixed_box_size
        )
        if save_intermediate and debug_mask is not None:
            cv2.imwrite(os.path.join(output_dir, "08_centroids.png"), debug_mask)
            
    else:
        normal_mode_threshold = 75 
        buffer_size = 15
        print(f"--> Mode: NORMAL MOVEMENT. Using complex clustering (Threshold={normal_mode_threshold}).")
        
        # Apply the new requested threshold parameter for normal mode to the likelihood mask
        _, updated_raw = cv2.threshold(likelihood, normal_mode_threshold, 255, cv2.THRESH_BINARY)
        updated_clean = updated_raw.copy()
        updated_clean[green_mask > 0] = 0
        
        updated_base_mask = op_create_buffered_mask(updated_clean, 0, buffer_size, target_shape)
        if save_intermediate:
            cv2.imwrite(os.path.join(output_dir, "07_buffered_mask_normal.png"), updated_base_mask)

        final_mask, debug_mask, bboxes = op_cluster_and_box_mask(
            updated_base_mask, 
            min_area=min_cluster_area, 
            merge_dist=merge_dist, 
            padding=padding, 
            min_box_size=min_box_size,
            fixed_box_size=None
        )
        if save_intermediate and debug_mask is not None:
            cv2.imwrite(os.path.join(output_dir, "08_centroids.png"), debug_mask)

    # Output application
    result_frame = op_apply_mask_to_frame(blur_curr, final_mask)
=======
    # Op D: Cluster blobs and draw bounding boxes
    mask, debug_mask, bboxes = op_cluster_and_box_mask(
        mask,
        min_area=min_cluster_area,
        merge_dist=merge_dist,
        min_box_size=min_box_size,
        fixed_box_size=None
    )
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "08_centroids_debug.png"), debug_mask)
        cv2.imwrite(os.path.join(output_dir, "09_final_mask.png"), mask)

    # 3. Apply final `mask` to frame & save crops
    result_frame = op_apply_mask_to_frame(blur_curr, mask)
>>>>>>> Stashed changes

    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "08_final_mask.png"), final_mask)
        cv2.imwrite(os.path.join(output_dir, "09_final_result.png"), result_frame)

        if bboxes:
            for idx, (startX, startY, endX, endY) in enumerate(bboxes):
                crop = gray_curr[startY:endY, startX:endX]
                cv2.imwrite(os.path.join(output_dir, f"10_yolo_crop_gray_{idx}.png"), crop)
            print(f"Total clusters/boxes found: {len(bboxes)}")

        print(f"All intermediate frames and grayscale crops successfully saved to: '{output_dir}'")

    end_time = time.perf_counter()
    inference_time_ms = (end_time - start_time) * 1000.0
    print(f"--> Frame Inference Time: {inference_time_ms:.2f} ms")
    return result_frame

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    INPUT_DIR = os.path.join("PipelineTest", "TestFrames")
    OUTPUT_DIR = os.path.join("PipelineTest", "PipelineTestRes")
    
    run_pipeline_test(INPUT_DIR, OUTPUT_DIR, save_intermediate=True)