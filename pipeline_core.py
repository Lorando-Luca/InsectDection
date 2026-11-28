import csv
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
HIGH_COVERAGE_PCT = 20.0

DEFAULT_BLUR_SIZE = 5
DEFAULT_DOWNSCALE_RATIO = 0.75
LOW_MODE_THRESHOLD = 40
NORMAL_MODE_THRESHOLD = 75
HIGH_MODE_THRESHOLD = 75
DEFAULT_THRESHOLD = LOW_MODE_THRESHOLD

LOW_ERODE_SIZE = 0
NORMAL_ERODE_SIZE = 5
HIGH_ERODE_SIZE = 10
DEFAULT_DILATE_SIZE = 20

MIN_CLUSTER_AREA = 250
MERGE_DIST = 150
MIN_BOX_SIZE = 128
CROP_SIZE = 128
MAX_MASK_COVERAGE_PCT = HIGH_COVERAGE_PCT

# ==========================================
# ISOLATED DEDICATED FUNCTIONS
# ==========================================

def op_blur_and_downscale(image_bgr, blur_size, downscale_ratio):
    """Applies Gaussian blur to suppress sensor noise and downscales the frame for faster processing."""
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
    """Converts a BGR image to single-channel grayscale."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

def op_get_green_mask(image_bgr):
    """Segments foliage/green regions in HSV space so background leaf sway can be suppressed."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_green = np.array([40, 140, 45])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    return green_mask

def op_motion_likelihood(prev_gray, curr_gray, next_gray):
    """Computes a 3-frame temporal difference map by summing |curr - prev| and |next - curr|."""
    delta_B_k = cv2.absdiff(curr_gray, prev_gray)
    delta_B_k_plus_1 = cv2.absdiff(next_gray, curr_gray)
    return cv2.add(delta_B_k, delta_B_k_plus_1)

def draw_label_with_banner(image_bgr, text, padding=10):
    """Draws green text inside a solid dark banner anchored at the top-right with inner padding only."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.85
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    img_h, img_w = image_bgr.shape[:2]
    box_h = text_h + baseline + padding * 2
    box_w = text_w + padding * 2

    # Bottom-right coordinates (kept for reference):
    x1 = max(0, img_w - box_w)
    y1 = max(0, img_h - box_h)
    x2 = img_w
    y2 = img_h

    # Top-left coordinates:
    #x1 = 0
    #y1 = 0
    #x2 = min(img_w, box_w)
    #y2 = min(img_h, box_h)

    # Solid dark background banner + green border
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Green text (BGR: 0, 255, 0) with inner padding
    text_org = (x1 + padding, y1 + padding + text_h)
    cv2.putText(image_bgr, text, text_org, font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)
def annotate_mask(mask, text):
    """Converts a single-channel mask to BGR and overlays a high-contrast banner label without mutating the mask."""
    vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    draw_label_with_banner(vis, text)
    return vis

def op_cluster_and_box_mask(binary_mask, min_area, merge_dist=MERGE_DIST, min_box_size=128, dilate_size=DEFAULT_DILATE_SIZE):
    """Extracts 8-connected components above min_area, merges nearby centroids, and draws minimum-sized bounding boxes."""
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
            merged_groups.append({
                'centroid': comp['centroid'],
                'stat': comp['stat'].copy()
            })

    debug_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    height, width = binary_mask.shape[:2]
    new_mask = np.zeros((height, width), dtype=np.uint8)

    # 1. Draw original centroids BEFORE merging (Orange)
    for comp in valid_components:
        ocx, ocy = comp['centroid']
        cv2.circle(debug_mask, (ocx, ocy), 5, (1, 77, 220), -1)  # Filled orange dot
        cv2.circle(debug_mask, (ocx, ocy), 6, (0, 0, 0), 1)      # Black border

    # 2. Draw final centroids AFTER merging (Green) + build boxes
    bboxes = []
    for group in merged_groups:
        cx, cy = group['centroid']
        cv2.circle(debug_mask, (cx, cy), 5, (0, 255, 0), -1)  # Filled green dot
        cv2.circle(debug_mask, (cx, cy), 6, (0, 0, 0), 1)    # Black border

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

    draw_label_with_banner(debug_mask, f"Dilate: {dilate_size} | Area: {min_area} | Centroid: {len(valid_components)} -> {len(merged_groups)}")

    return new_mask, debug_mask, bboxes

def op_erosion(binary_mask, erode_size=15):
    """Filters small noise via elliptical erosion (skipped if erode_size < 1)."""
    if erode_size >= 1:
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
        return cv2.erode(binary_mask, erode_kernel, iterations=1)
    return binary_mask

def op_dilation(binary_mask, dilate_size=DEFAULT_DILATE_SIZE):
    """Expands surviving foreground blobs via elliptical dilation."""
    if dilate_size >= 1:
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
        return cv2.dilate(binary_mask, dilate_kernel, iterations=1)
    return binary_mask
    
def op_apply_mask_to_frame(frame_bgr, final_mask):
    """Zeroes out all pixels outside the binary ROI mask."""
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=final_mask)

def save_pipeline_report(
    output_dir,
    inference_times_ms,
    num_boxes,
    params,
    csv_filename="benchmark_results.csv"
):
    """Appends a benchmark row (parm, time, box) to a dedicated CSV file."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, csv_filename)

    avg_time_ms = sum(inference_times_ms) / len(inference_times_ms) if inference_times_ms else 0.0
    parm_str = "; ".join(f"{k}={v}" for k, v in params.items())

    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["parm", "time", "box"])
        writer.writerow([parm_str, f"{avg_time_ms:.4f}", num_boxes])

    print(f"Appended result to CSV: '{csv_path}' -> time={avg_time_ms:.4f} ms, box={num_boxes}")
    return csv_path

# ==========================================
# PRODUCTION INFERENCE FUNCTION
# ==========================================
def process_frame(
    frame_prev, frame_curr, frame_next,
    orig_shape=None,
    blur_size=DEFAULT_BLUR_SIZE,
    downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
    threshold=LOW_MODE_THRESHOLD,
    dilate_size=DEFAULT_DILATE_SIZE,
    min_cluster_area=MIN_CLUSTER_AREA,
    merge_dist=MERGE_DIST,
    min_box_size=MIN_BOX_SIZE,
    max_coverage_pct=MAX_MASK_COVERAGE_PCT
):
    """
    Runs the 3-mode motion detection pipeline in-memory without saving any images.
    Returns (result_frame, crops) where crops is a list of 128x128 ROI numpy arrays.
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

    # Remove green pixels once before thresholding
    green_mask = op_get_green_mask(blur_curr)
    #likelihood[green_mask > 0] = 0

    # Initial threshold (40) to measure coverage
    _, mask = cv2.threshold(likelihood, threshold, 255, cv2.THRESH_BINARY)
    non_zero_count = cv2.countNonZero(mask)
    if non_zero_count == 0:
        return None, []

    # --- 3-MODE COVERAGE LOGIC ---
    coverage_pct = (non_zero_count / total_target_pixels) * 100.0 if total_target_pixels > 0 else 0.0

    if coverage_pct < LOW_COVERAGE_PCT:
        erode_size = LOW_ERODE_SIZE
    elif coverage_pct <= max_coverage_pct:
        erode_size = NORMAL_ERODE_SIZE
        _, mask = cv2.threshold(likelihood, NORMAL_MODE_THRESHOLD, 255, cv2.THRESH_BINARY)
    else:
        erode_size = HIGH_ERODE_SIZE
        _, mask = cv2.threshold(likelihood, HIGH_MODE_THRESHOLD, 255, cv2.THRESH_BINARY)

    if cv2.countNonZero(mask) == 0:
        return None, []

    # Op B & C: Erosion & Dilation
    mask = op_erosion(mask, erode_size=erode_size)
    mask = op_dilation(mask, dilate_size=dilate_size)

    # Op D: Cluster blobs and draw bounding boxes
    mask, _, bboxes = op_cluster_and_box_mask(
        mask,
        min_area=min_cluster_area,
        merge_dist=merge_dist,
        min_box_size=min_box_size,
        dilate_size=dilate_size
    )

    # Scale outputs to orig_shape if specified and different from processing shape
    if orig_shape is not None and orig_shape[:2] != target_shape:
        orig_h, orig_w = orig_shape[:2]
        scale_x = orig_w / target_shape[1]
        scale_y = orig_h / target_shape[0]

        upscaled_final_mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        base_frame = frame_curr if frame_curr.shape[:2] == (orig_h, orig_w) else cv2.resize(frame_curr, (orig_w, orig_h))
        result_frame = op_apply_mask_to_frame(base_frame, upscaled_final_mask)

        crops = []
        for (startX, startY, endX, endY) in bboxes:
            sx = max(0, int(startX * scale_x))
            sy = max(0, int(startY * scale_y))
            ex = min(orig_w, int(endX * scale_x))
            ey = min(orig_h, int(endY * scale_y))
            crop = cv2.resize(base_frame[sy:ey, sx:ex], (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
            crops.append(crop)
    else:
        result_frame = op_apply_mask_to_frame(blur_curr, mask)
        crops = [
            cv2.resize(gray_curr[startY:endY, startX:endX], (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
            for (startX, startY, endX, endY) in bboxes
        ]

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

def run_pipeline_test(
    input_dir,
    output_dir,
    save_intermediate=False,
    num_runs=1,
    low_coverage_pct=LOW_COVERAGE_PCT,
    high_coverage_pct=HIGH_COVERAGE_PCT,
    blur_size=DEFAULT_BLUR_SIZE,
    downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
    low_mode_threshold=LOW_MODE_THRESHOLD,
    normal_mode_threshold=NORMAL_MODE_THRESHOLD,
    high_mode_threshold=HIGH_MODE_THRESHOLD,
    low_erode_size=LOW_ERODE_SIZE,
    normal_erode_size=NORMAL_ERODE_SIZE,
    high_erode_size=HIGH_ERODE_SIZE,
    dilate_size=DEFAULT_DILATE_SIZE,
    min_cluster_area=MIN_CLUSTER_AREA,
    merge_dist=MERGE_DIST,
    min_box_size=MIN_BOX_SIZE,
    crop_size=CROP_SIZE
):
    os.makedirs(output_dir, exist_ok=True)
    run_img_dir = os.path.join(output_dir, f"area_{min_cluster_area}_dilate_{dilate_size}")
    if save_intermediate:
        setup_folder(run_img_dir)

    if not os.path.exists(input_dir):
        print(f"Error: Directory '{input_dir}' does not exist.")
        return None

    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    frame_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)])

    if len(frame_files) < 3:
        print(f"Error: Found only {len(frame_files)} frames. At least 3 are required.")
        return None

    print(f"Found frames: {frame_files[:3]}")
    
    frame_prev = cv2.imread(os.path.join(input_dir, frame_files[0]))
    frame_curr = cv2.imread(os.path.join(input_dir, frame_files[1]))
    frame_next = cv2.imread(os.path.join(input_dir, frame_files[2]))

    print(f"Starting 3-mode pipeline test execution ({num_runs} run(s))...")
    inference_times_ms = []
    result_frame = None
    bboxes = []
    coverage_pct = 0.0
    mode = "NONE"
    active_threshold = low_mode_threshold
    erode_size = low_erode_size

    saved_stages = {}

    for run_idx in range(num_runs):
        capture_this_run = save_intermediate and (run_idx == 0)
        start_time = time.perf_counter()

        # 1. Pre-processing
        blur_prev = op_blur_and_downscale(frame_prev, blur_size, downscale_ratio)
        blur_curr = op_blur_and_downscale(frame_curr, blur_size, downscale_ratio)
        blur_next = op_blur_and_downscale(frame_next, blur_size, downscale_ratio)

        gray_prev = op_to_grayscale(blur_prev)
        gray_curr = op_to_grayscale(blur_curr)
        gray_next = op_to_grayscale(blur_next)

        # 2. Motion Likelihood & Initial Coverage Check
        likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)

        _, mask = cv2.threshold(likelihood, low_mode_threshold, 255, cv2.THRESH_BINARY)

        green_mask = op_get_green_mask(blur_curr)
        mask[green_mask > 0] = 0

        total_pixels = mask.shape[0] * mask.shape[1]
        non_zero_count = cv2.countNonZero(mask)
        if non_zero_count == 0:
            print("Threshold mask is completely black (0 pixels). Frame discarded.")
            return None

        coverage_pct = (non_zero_count / total_pixels) * 100.0 if total_pixels > 0 else 0.0

        # --- 3-MODE SELECTION ---
        if coverage_pct < low_coverage_pct:
            mode = "LOW"
            active_threshold = low_mode_threshold
            erode_size = low_erode_size
        elif coverage_pct <= high_coverage_pct:
            mode = "NORMAL"
            active_threshold = normal_mode_threshold
            erode_size = normal_erode_size
            _, mask = cv2.threshold(likelihood, active_threshold, 255, cv2.THRESH_BINARY)
        else:
            mode = "HIGH"
            active_threshold = high_mode_threshold
            erode_size = high_erode_size
            _, mask = cv2.threshold(likelihood, active_threshold, 255, cv2.THRESH_BINARY)

        if cv2.countNonZero(mask) == 0:
            print(f"Threshold mask in {mode} mode is completely black (0 pixels). Frame discarded.")
            return None

        thresh_mask_copy = mask.copy() if capture_this_run else None

        # Op B: Erosion
        mask = op_erosion(mask, erode_size=erode_size)
        eroded_mask_copy = mask.copy() if capture_this_run else None

        # Op C: Dilation
        mask = op_dilation(mask, dilate_size=dilate_size)

        # Op D: Cluster blobs and draw bounding boxes
        mask, debug_mask, bboxes = op_cluster_and_box_mask(
            mask,
            min_area=min_cluster_area,
            merge_dist=merge_dist,
            min_box_size=min_box_size,
            dilate_size=dilate_size
        )

        # 3. Apply final `mask` to frame
        result_frame = op_apply_mask_to_frame(blur_curr, mask)

        end_time = time.perf_counter()
        run_time_ms = (end_time - start_time) * 1000.0
        inference_times_ms.append(run_time_ms)

        if capture_this_run:
            saved_stages = {
                "likelihood": likelihood,
                "thresh_mask": thresh_mask_copy,
                "eroded_mask": eroded_mask_copy,
                "debug_mask": debug_mask,
                "result_frame": result_frame.copy(),
                "bboxes": list(bboxes)
            }

    # --- WRITE INTERMEDIATE & FINAL IMAGES OUTSIDE TIMING ---
    if save_intermediate and saved_stages:
        cv2.imwrite(os.path.join(run_img_dir, "01_motion_likelihood.png"), saved_stages["likelihood"])

        thresh_vis = annotate_mask(
            saved_stages["thresh_mask"],
            f"Mode: {mode} | Threshold: {active_threshold} (Cov: {coverage_pct:.2f}%)"
        )
        cv2.imwrite(os.path.join(run_img_dir, "02_threshold_mask.png"), thresh_vis)

        erode_vis = annotate_mask(
            saved_stages["eroded_mask"],
            f"Mode: {mode} | Erode Size: {erode_size}"
        )
        cv2.imwrite(os.path.join(run_img_dir, "03_eroded_mask.png"), erode_vis)

        cv2.imwrite(os.path.join(run_img_dir, "04_dilated_centroids.png"), saved_stages["debug_mask"])

        vis_result = saved_stages["result_frame"]
        for (startX, startY, endX, endY) in saved_stages["bboxes"]:
            cv2.rectangle(vis_result, (startX, startY), (endX, endY), (0, 0, 255), 2)
        cv2.imwrite(os.path.join(run_img_dir, "05_final_result.png"), vis_result)

    avg_inference_ms = sum(inference_times_ms) / len(inference_times_ms)
    print(f"Coverage: {coverage_pct:.4f}% -> Mode: {mode}")
    print(f"--> Average Inference Time ({num_runs} runs): {avg_inference_ms:.2f} ms")

    params_used = {
        "LOW_COVERAGE_PCT": low_coverage_pct,
        "HIGH_COVERAGE_PCT": high_coverage_pct,
        "BLUR_SIZE": blur_size,
        "DOWNSCALE_RATIO": downscale_ratio,
        "LOW_MODE_THRESHOLD": low_mode_threshold,
        "NORMAL_MODE_THRESHOLD": normal_mode_threshold,
        "HIGH_MODE_THRESHOLD": high_mode_threshold,
        "LOW_ERODE_SIZE": low_erode_size,
        "NORMAL_ERODE_SIZE": normal_erode_size,
        "HIGH_ERODE_SIZE": high_erode_size,
        "DILATE_SIZE": dilate_size,
        "MIN_CLUSTER_AREA": min_cluster_area,
        "MERGE_DIST": merge_dist,
        "MIN_BOX_SIZE": min_box_size,
        "CROP_SIZE": crop_size
    }

    save_pipeline_report(
        output_dir=output_dir,
        inference_times_ms=inference_times_ms,
        num_boxes=len(bboxes),
        params=params_used
    )
    
    return result_frame

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    INPUT_DIR = os.path.join("PipelineTest", "TestFrames")
    OUTPUT_DIR = os.path.join("PipelineTest", "PipelineTestRes")

    # Reset CSV before running the batch of tests
    csv_file = os.path.join(OUTPUT_DIR, "benchmark_results.csv")
    if os.path.exists(csv_file):
        os.remove(csv_file)

    run_pipeline_test(INPUT_DIR, OUTPUT_DIR, min_cluster_area=250, dilate_size=20, save_intermediate=True, num_runs=1000)
    run_pipeline_test(INPUT_DIR, OUTPUT_DIR, min_cluster_area=500, dilate_size=45, save_intermediate=True, num_runs=1000)
    run_pipeline_test(INPUT_DIR, OUTPUT_DIR, min_cluster_area=1000, dilate_size=70, save_intermediate=True, num_runs=1000)