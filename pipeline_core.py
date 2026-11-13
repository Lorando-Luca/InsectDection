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
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

def op_absolute_intensity_difference(gray_curr, gray_prev):
    return cv2.absdiff(gray_curr, gray_prev)

def op_motion_likelihood(gray_prev, gray_curr, gray_next):
    delta_B_k = cv2.absdiff(gray_curr, gray_prev)
    delta_B_k_plus_1 = cv2.absdiff(gray_next, gray_curr)
    return cv2.add(delta_B_k, delta_B_k_plus_1)

def op_create_buffered_mask(feature_map, threshold, buffer_size, target_shape):
    _, mask = cv2.threshold(feature_map, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((buffer_size, buffer_size), np.uint8)
    binary_mask = cv2.dilate(mask, kernel, iterations=1)
    upscaled_mask = cv2.resize(binary_mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return upscaled_mask

def op_remove_green_from_mask(binary_mask, frame_bgr):
    """
    Finds bright green pixels in the original color frame and 
    removes them from the binary motion mask so they are not clustered.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    
    # Define range for bright green in OpenCV HSV
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([85, 255, 255])
    
    # Identify where the green is
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Subtract the green areas from the motion mask
    cleaned_mask = binary_mask.copy()
    cleaned_mask[green_mask > 0] = 0
    
    return cleaned_mask, green_mask

def op_cluster_and_box_mask(binary_mask, min_area, merge_dist, box_size):
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=4)
    valid_centroids = []
    
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        valid_centroids.append((int(centroids[i][0]), int(centroids[i][1])))
        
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
    
    for cX, cY in merged_centroids:
        startX = max(0, cX - half_box)
        startY = max(0, cY - half_box)
        endX = min(width, cX + half_box)
        endY = min(height, cY + half_box)
        cv2.rectangle(new_mask, (startX, startY), (endX, endY), 255, -1)
        
    return new_mask, debug_mask

def op_apply_mask_to_frame(frame_bgr, final_mask):
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=final_mask)

# ==========================================
# HELPER FOR PIPELINES
# ==========================================
def get_processed_gray(frame, blur_size, downscale_ratio):
    bgr_blurred = op_blur_and_downscale(frame, blur_size, downscale_ratio)
    return op_to_grayscale(bgr_blurred)

# ==========================================
# PREPROCESS PIPELINE (3-FRAME LIKELIHOOD - DEFAULT)
# ==========================================

def process_frame(frame_prev, frame_curr, frame_next, orig_shape, 
                  blur_size=5, downscale_ratio=0.75, threshold=45, buffer_size=20,
                  min_cluster_area=2025, merge_dist=100, box_size=150):
    
    # 1. Blur and Grayscale
    gray_prev = get_processed_gray(frame_prev, blur_size, downscale_ratio)
    gray_curr = get_processed_gray(frame_curr, blur_size, downscale_ratio)
    gray_next = get_processed_gray(frame_next, blur_size, downscale_ratio)
    
    # 2. Motion Likelihood and Base Mask
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)
    base_mask = op_create_buffered_mask(likelihood, threshold, buffer_size, orig_shape)
    
    # 3. Remove green areas from the mask BEFORE clustering
    clean_mask, _ = op_remove_green_from_mask(base_mask, frame_curr)
    
    # 4. Cluster on the cleaned mask
    clustered_mask, debug_mask = op_cluster_and_box_mask(
        clean_mask, 
        min_area=min_cluster_area, 
        merge_dist=merge_dist, 
        box_size=box_size
    )
    
    # 5. Apply the final mask to the untouched original frame (keeps all normal color)
    result_frame = op_apply_mask_to_frame(frame_curr, clustered_mask)
    
    return result_frame

# ==========================================
# PREPROCESS PIPELINE (2-FRAME ABSOLUTE INTENSITY DIFFERENCE)
# ==========================================

def process_frame_absolute(frame_prev, frame_curr, orig_shape, 
                           blur_size=5, downscale_ratio=0.75, threshold=45, buffer_size=20,
                           min_cluster_area=2025, merge_dist=100, box_size=150):
    
    # 1. Blur and Grayscale
    gray_prev = get_processed_gray(frame_prev, blur_size, downscale_ratio)
    gray_curr = get_processed_gray(frame_curr, blur_size, downscale_ratio)
    
    # 2. Motion Likelihood and Base Mask
    likelihood = op_absolute_intensity_difference(gray_curr, gray_prev)
    base_mask = op_create_buffered_mask(likelihood, threshold, buffer_size, orig_shape)
    
    # 3. Remove green areas from the mask BEFORE clustering
    clean_mask, _ = op_remove_green_from_mask(base_mask, frame_curr)
    
    # 4. Cluster on the cleaned mask
    clustered_mask, debug_mask = op_cluster_and_box_mask(
        clean_mask, 
        min_area=min_cluster_area, 
        merge_dist=merge_dist, 
        box_size=box_size
    )
    
    # 5. Apply the final mask to the untouched original frame (keeps all normal color)
    result_frame = op_apply_mask_to_frame(frame_curr, clustered_mask)
    
    return result_frame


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
    """
    Runs the pipeline steps individually and optionally saves subframes.
    Also calculates and prints the total inference time.
    """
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

    orig_shape = frame_curr.shape[:2]

    # Pipeline Parameters
    blur_size = 5
    downscale_ratio = 0.75
    threshold = 45
    buffer_size = 20
    min_cluster_area = 2025
    merge_dist = 100
    box_size = 150

    print("Starting pipeline test execution...")
    
    # START TIMER
    start_time = time.perf_counter()

    # 1. Grayscale & Blur
    gray_prev = get_processed_gray(frame_prev, blur_size, downscale_ratio)
    gray_curr = get_processed_gray(frame_curr, blur_size, downscale_ratio)
    gray_next = get_processed_gray(frame_next, blur_size, downscale_ratio)
    
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "01_grayscale_curr.png"), gray_curr)

    # 2. Motion Likelihood
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "02_motion_likelihood.png"), likelihood)

    # 3. Base Mask Creation
    base_mask = op_create_buffered_mask(likelihood, threshold, buffer_size, orig_shape)
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "03_base_motion_mask.png"), base_mask)

    # 4. Remove Green FROM THE MASK
    clean_mask, green_mask_only = op_remove_green_from_mask(base_mask, frame_curr)
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "04_green_pixels_detected.png"), green_mask_only)
        cv2.imwrite(os.path.join(output_dir, "05_mask_minus_green.png"), clean_mask)

    # 5. Cluster and Box Mask
    clustered_mask, debug_mask = op_cluster_and_box_mask(
        clean_mask, min_area=min_cluster_area, merge_dist=merge_dist, box_size=box_size
    )
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "06_clustered_mask.png"), clustered_mask)
        cv2.imwrite(os.path.join(output_dir, "06_debug_centroids.png"), debug_mask)

    # 6. Apply Final Mask to Original Frame
    result_frame = op_apply_mask_to_frame(frame_curr, clustered_mask)
    if save_intermediate:
        cv2.imwrite(os.path.join(output_dir, "07_final_result.png"), result_frame)
        print(f"All intermediate frames successfully saved to: '{output_dir}'")
        
    # END TIMER
    end_time = time.perf_counter()
    inference_time_ms = (end_time - start_time) * 1000.0
    
    print(f"--> Frame Inference Time: {inference_time_ms:.2f} ms")


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    INPUT_DIR = os.path.join("PipelineTest", "TestFrames")
    OUTPUT_DIR = os.path.join("PipelineTest", "PipelineTestRes")
    
    # Run the test, saving all intermediate frames (e.g., "07_final_result.png")
    run_pipeline_test(INPUT_DIR, OUTPUT_DIR, save_intermediate=True)