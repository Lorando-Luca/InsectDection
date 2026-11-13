import cv2
import numpy as np
import math
import os
import shutil
import time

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
        
    resized = cv2.resize(work_image, (new_w, new_h))
    return resized

def op_to_grayscale(image_bgr):
    """Converts a BGR image to grayscale."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

def op_get_green_mask(image_bgr):
    """
    Finds bright green pixels in the color frame and creates a binary mask 
    (White where green is detected, Black elsewhere).
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([85, 255, 255])
    
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    return green_mask

def op_absolute_intensity_difference(curr_gray, prev_gray):
    return cv2.absdiff(curr_gray, prev_gray)

def op_motion_likelihood(prev_gray, curr_gray, next_gray):
    delta_B_k = cv2.absdiff(curr_gray, prev_gray)
    delta_B_k_plus_1 = cv2.absdiff(next_gray, curr_gray)
    return cv2.add(delta_B_k, delta_B_k_plus_1)

def op_create_buffered_mask(feature_map, threshold, buffer_size, target_shape):
    """Thresholds the feature map and dilates it using buffer_size, then upscales to target_shape."""
    _, mask = cv2.threshold(feature_map, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((buffer_size, buffer_size), np.uint8)
    binary_mask = cv2.dilate(mask, kernel, iterations=1)
    upscaled_mask = cv2.resize(binary_mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return upscaled_mask

def op_cluster_and_box_mask(binary_mask, min_area, merge_dist, box_size):
    """
    Clusters the mask, merges nearby centroids based on merge_dist, 
    and returns the drawn mask, debug mask, and bounding boxes.
    """
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=4)
    valid_centroids = []
    
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        valid_centroids.append((int(centroids[i][0]), int(centroids[i][1])))
        
    # --- CENTROID MERGING ---
    merged_centroids = []
    for cx, cy in valid_centroids:
        merged = False
        for i, (mcx, mcy) in enumerate(merged_centroids):
            dist = math.hypot(cx - mcx, cy - mcy)
            if dist < merge_dist:
                merged_centroids[i] = (int((cx + mcx) / 2), int((cy + mcy) / 2))
                merged = True
                break
        
        if not merged:
            merged_centroids.append((cx, cy))
            
    debug_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    for cX, cY in merged_centroids:
        cv2.circle(debug_mask, (cX, cY), 5, (0, 0, 255), -1)
            
    height, width = binary_mask.shape[:2]
    new_mask = np.zeros((height, width), dtype=np.uint8)
    half_box = box_size // 2
    
    bboxes = []
    for cX, cY in merged_centroids:
        startX = max(0, cX - half_box)
        startY = max(0, cY - half_box)
        endX = min(width, cX + half_box)
        endY = min(height, cY + half_box)
        
        cv2.rectangle(new_mask, (startX, startY), (endX, endY), 255, -1)
        bboxes.append((startX, startY, endX, endY))
        
    return new_mask, debug_mask, bboxes

def op_apply_mask_to_frame(frame_bgr, final_mask):
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=final_mask)


# ==========================================
# PREPROCESS PIPELINE (3-FRAME LIKELIHOOD - DEFAULT)
# ==========================================

def process_frame(frame_prev, frame_curr, frame_next, orig_shape, 
                  blur_size=5, downscale_ratio=0.75, threshold=75, buffer_size=20,
                  min_cluster_area=1000, merge_dist=100, box_size=150):
    
    # 1. Blur and Downscale
    blur_prev = op_blur_and_downscale(frame_prev, blur_size, downscale_ratio)
    blur_curr = op_blur_and_downscale(frame_curr, blur_size, downscale_ratio)
    blur_next = op_blur_and_downscale(frame_next, blur_size, downscale_ratio)
    
    target_shape = blur_curr.shape[:2]
    
    # 2. Convert to Grayscale
    gray_prev = op_to_grayscale(blur_prev)
    gray_curr = op_to_grayscale(blur_curr)
    gray_next = op_to_grayscale(blur_next)
    
    # 3. Motion Likelihood
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)
    
    # 4. Extract Green Mask and Combine with motion map before thresholding
    green_mask = op_get_green_mask(blur_curr)
    clean_likelihood = likelihood.copy()
    clean_likelihood[green_mask > 0] = 0
    
    # 5. Threshold to binary motion mask
    _, motion_binary_mask = cv2.threshold(clean_likelihood, threshold, 255, cv2.THRESH_BINARY)
    
    # 6. Dilate to buffer size & upscale
    base_mask = op_create_buffered_mask(motion_binary_mask, 0, buffer_size, target_shape)
    
    # 7. Cluster, merge centroids, and get bounding boxes
    clustered_mask, debug_mask, bboxes = op_cluster_and_box_mask(
        base_mask, min_area=min_cluster_area, merge_dist=merge_dist, box_size=box_size
    )
    
    # 8. Apply final mask to original color frame
    result_frame = op_apply_mask_to_frame(blur_curr, clustered_mask)
    
    # 9. Extract isolated cluster crops for YOLO (Grayscale)
    crops = []
    for (startX, startY, endX, endY) in bboxes:
        crop = gray_curr[startY:endY, startX:endX]
        crops.append(crop)
    
    return result_frame, crops


# ==========================================
# PREPROCESS PIPELINE (2-FRAME ABSOLUTE INTENSITY DIFFERENCE)
# ==========================================

def process_frame_absolute(frame_prev, frame_curr, orig_shape, 
                           blur_size=5, downscale_ratio=0.75, threshold=75, buffer_size=20,
                           min_cluster_area=1000, merge_dist=100, box_size=150):
    
    # 1. Blur and Downscale
    blur_prev = op_blur_and_downscale(frame_prev, blur_size, downscale_ratio)
    blur_curr = op_blur_and_downscale(frame_curr, blur_size, downscale_ratio)
    
    target_shape = blur_curr.shape[:2]
    
    # 2. Convert to Grayscale
    gray_prev = op_to_grayscale(blur_prev)
    gray_curr = op_to_grayscale(blur_curr)
    
    # 3. Motion Difference
    likelihood = op_absolute_intensity_difference(gray_curr, gray_prev)
    
    # 4. Extract Green Mask and Combine before thresholding
    green_mask = op_get_green_mask(blur_curr)
    clean_likelihood = likelihood.copy()
    clean_likelihood[green_mask > 0] = 0
    
    # 5. Threshold to binary motion mask
    _, motion_binary_mask = cv2.threshold(clean_likelihood, threshold, 255, cv2.THRESH_BINARY)
    
    # 6. Dilate to buffer size & upscale
    base_mask = op_create_buffered_mask(motion_binary_mask, 0, buffer_size, target_shape)
    
    # 7. Cluster, merge centroids, and get bounding boxes
    clustered_mask, debug_mask, bboxes = op_cluster_and_box_mask(
        base_mask, min_area=min_cluster_area, merge_dist=merge_dist, box_size=box_size
    )
    
    # 8. Apply final mask to original color frame
    result_frame = op_apply_mask_to_frame(blur_curr, clustered_mask)
    
    # 9. Extract isolated cluster crops for YOLO (Grayscale)
    crops = []
    for (startX, startY, endX, endY) in bboxes:
        crop = gray_curr[startY:endY, startX:endX]
        crops.append(crop)
    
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
        print(f"Error: Found only {len(frame_files)} frames in '{input_dir}'. At least 3 are required.")
        return

    print(f"Found frames: {frame_files[:3]}")
    
    frame_prev = cv2.imread(os.path.join(input_dir, frame_files[0]))
    frame_curr = cv2.imread(os.path.join(input_dir, frame_files[1]))
    frame_next = cv2.imread(os.path.join(input_dir, frame_files[2]))

    blur_size = 5
    downscale_ratio = 0.60
    threshold = 45
    buffer_size = 20
    min_cluster_area = 750
    merge_dist = 100
    box_size = 150

    print("Starting pipeline test execution...")
    start_time = time.perf_counter()

    # 1. Blur and Downscale
    blur_prev = op_blur_and_downscale(frame_prev, blur_size, downscale_ratio)
    blur_curr = op_blur_and_downscale(frame_curr, blur_size, downscale_ratio)
    blur_next = op_blur_and_downscale(frame_next, blur_size, downscale_ratio)
    target_shape = blur_curr.shape[:2]
    
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "01_blur_downscale_curr.png"), blur_curr)

    # 2. Convert to Grayscale
    gray_prev = op_to_grayscale(blur_prev)
    gray_curr = op_to_grayscale(blur_curr)
    gray_next = op_to_grayscale(blur_next)
    
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "02_grayscale_curr.png"), gray_curr)

    # 3. Motion Likelihood Calculation
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "03_motion_likelihood.png"), likelihood)

    # 4. Extract Green Mask and Combine with Likelihood Map BEFORE Binary Conversion
    green_mask = op_get_green_mask(blur_curr)
    clean_likelihood = likelihood.copy()
    clean_likelihood[green_mask > 0] = 0
    
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "04_green_pixels_detected.png"), green_mask)
        cv2.imwrite(os.path.join(output_dir, "05_likelihood_minus_green.png"), clean_likelihood)

    # 5. Threshold to Binary Motion Mask AFTER Combination
    _, motion_binary_mask = cv2.threshold(clean_likelihood, threshold, 255, cv2.THRESH_BINARY)
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "06_threshold_binary_mask.png"), motion_binary_mask)

    # 6. Dilate to Buffer Size / Upscale
    base_mask = op_create_buffered_mask(motion_binary_mask, 0, buffer_size, target_shape)
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "07_buffered_mask.png"), base_mask)

    # 7. Cluster, Merge Centroids, and get Bounding Boxes
    clustered_mask, debug_mask, bboxes = op_cluster_and_box_mask(
        base_mask, min_area=min_cluster_area, merge_dist=merge_dist, box_size=box_size
    )
    
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "08_centroids.png"), debug_mask)
        cv2.imwrite(os.path.join(output_dir, "08_clustered_mask.png"), clustered_mask)

    # 8. Apply Final Mask to Color Frame
    result_frame = op_apply_mask_to_frame(blur_curr, clustered_mask)
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "09_final_result.png"), result_frame)
        
        # 9. Save separated cluster crops for YOLO (Grayscale)
        for idx, (startX, startY, endX, endY) in enumerate(bboxes):
            crop = gray_curr[startY:endY, startX:endX]
            cv2.imwrite(os.path.join(output_dir, f"10_yolo_crop_gray_{idx}.png"), crop)
        print(f"Total cluster found {idx+1}")
            
        print(f"All intermediate frames and {len(bboxes)} grayscale cluster crops successfully saved to: '{output_dir}'")
        
    end_time = time.perf_counter()
    inference_time_ms = (end_time - start_time) * 1000.0
    
    print(f"--> Frame Inference Time: {inference_time_ms:.2f} ms")


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    INPUT_DIR = os.path.join("PipelineTest", "TestFrames")
    OUTPUT_DIR = os.path.join("PipelineTest", "PipelineTestRes")
    
    run_pipeline_test(INPUT_DIR, OUTPUT_DIR, save_intermediate=True)