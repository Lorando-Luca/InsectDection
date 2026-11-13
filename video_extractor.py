import cv2
import os
import shutil
from tqdm import tqdm
from frames_processor import DISCARDED_DIR, OUTPUT_DIR,YOLO_CROPS_DIR, process_extracted_frames

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS (PART 1)
# ==========================================
VIDEO_FILE = "InputVideo/Basic1.AVI" 
RAW_FRAMES_DIR = "RawExtractedFrames"

# --- PARAMETERS ---
START_TIME_SEC = 5.0          # Where to start extracting (in seconds)
DURATION_SEC = 10            # Set to 0 to extract all remaining frames until end of video
TARGET_FPS = 20.0             # Desired frames per second for extraction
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
    """Extracts raw frames based on start time, duration, and target FPS.
    If duration_sec <= 0, processes the video until the end.
    Displays a progress bar tracking extracted frames.
    """
    setup_folder(output_dir)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    original_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(1, int(round(original_fps / target_fps)))
    
    # Seek to start position
    if start_time > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000.0)
        print(f"Skipping to start time: {start_time} seconds...")

    starting_frame_index = 0
    
    # Calculate target frames to extract and maximum iterations needed
    if duration_sec > 0.0:
        total_processed_needed = int(duration_sec * target_fps)
        frames_to_extract = total_processed_needed + 2
    else:
        frames_to_extract = None

    # Determine total frames to display on the tqdm progress bar
    if frames_to_extract is not None:
        pbar_total = frames_to_extract
    else:
        remaining_raw_frames = max(0, total_video_frames - starting_frame_index)
        pbar_total = remaining_raw_frames // interval

    frame_index = 0        
    extracted_count = 0   

    # Initialize tqdm progress bar
    pbar = tqdm(total=pbar_total, desc="Extracting Frames", unit="frame")

    while True:
        ret, frame = cap.read()

        # Stop if video reaches the end OR target extraction limit is reached
        if not ret or (frames_to_extract is not None and extracted_count >= frames_to_extract):
            break

        if frame_index % interval == 0:
            # Name sequentially starting from 1
            curr_frame_id = extracted_count + 1
            filename = os.path.join(output_dir, f"frame_{curr_frame_id:06d}.png")
            cv2.imwrite(filename, frame)
            extracted_count += 1
            pbar.update(1)

        frame_index += 1

    pbar.close()
    cap.release()
    print(f"Extraction Complete: Saved {extracted_count} raw frames to '{output_dir}'.\n")

if __name__ == "__main__":
    extract_raw_frames(VIDEO_FILE, RAW_FRAMES_DIR, TARGET_FPS, START_TIME_SEC, DURATION_SEC)
    print(f"--- STARTING PART 2: FRAME PROCESSING ---")
    
    # Process extracted frames using directories from runner.py
    process_extracted_frames(RAW_FRAMES_DIR, OUTPUT_DIR, DISCARDED_DIR, YOLO_CROPS_DIR)