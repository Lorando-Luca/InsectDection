import cv2
import os
import shutil

from frame_processing import DISCARDED_DIR, OUTPUT_DIR, process_extracted_frames

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS (PART 1)
# ==========================================
VIDEO_FILE = "InputVideo/Basic1.AVI" 
RAW_FRAMES_DIR = "RawExtractedFrames"

# --- NEW / MODIFIED PARAMETERS ---
START_TIME_SEC = 5.0          # Where to start extracting (in seconds)
DURATION_SEC = 2.0            # How many seconds of video to extract
TARGET_FPS = 30.0             # Desired frames per second for extraction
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

def extract_raw_frames(video_path, output_dir, target_fps, start_time, duration_sec):
    """Extracts raw frames based on start time, duration, and target FPS."""
    setup_folder(output_dir)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    original_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    interval = max(1, int(round(original_fps / target_fps)))
    
    # Calculate total frames needed based on duration and target fps
    total_processed_needed = int(duration_sec * target_fps)
    
    if start_time > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000.0)
        print(f"Skipping to start time: {start_time} seconds...")

    starting_frame_index = int(start_time * original_fps)
    frame_index = 0        
    extracted_count = 0   
    
    # We need exactly 2 extra frames to create the rolling 3-frame buffer for processing
    frames_to_extract = total_processed_needed + 2 

    while True:
        ret, frame = cap.read()

        if not ret or extracted_count >= frames_to_extract:
            break

        if frame_index % interval == 0:
            curr_frame_id = starting_frame_index + frame_index
            filename = os.path.join(output_dir, f"frame_{curr_frame_id:06d}.png")
            cv2.imwrite(filename, frame)
            extracted_count += 1

        frame_index += 1

    cap.release()
    print(f"Extraction Complete: Saved {extracted_count} raw frames to '{output_dir}'.\n")

if __name__ == "__main__":
    extract_raw_frames(VIDEO_FILE, RAW_FRAMES_DIR, TARGET_FPS, START_TIME_SEC, DURATION_SEC)
    print(f"--- STARTING PART 2: FRAME PROCESSING ---")
    process_extracted_frames(RAW_FRAMES_DIR, OUTPUT_DIR, DISCARDED_DIR)