import csv
import time
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent

# --- Trained Model Weights ---
CLS_WEIGHTS = (
    SCRIPT_DIR / "DatesetPreparator" / "runs" / "classify" / "yolo11n_cls_binary_finetune" / "weights" / "best.pt"
)
DET_WEIGHTS = (
    SCRIPT_DIR / "DatesetPreparator" / "runs" / "detect" / "yolov5nu_ecostack_ami" / "weights" / "best.pt"
)

# --- Input & Output Directories ---
CROPS_DIR = SCRIPT_DIR / "ProcessedFrames" / "YOLO_Crops_Output"
OUTPUT_DIR = SCRIPT_DIR / "ProcessedFrames" / "Classified_Crops_Output"

# --- Inference Hyperparameters ---
CLS_IMGSZ = 128
DET_IMGSZ = 160
BATCH_SIZE = 64
CONF_THRESHOLD = 0.50
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ==========================================
# 2. IMAGE I/O & PREPROCESSING HELPERS
# ==========================================
def resolve_weights_file(weights_path: str | Path) -> Path:
    """Accepts either a direct .pt file path or a weights/ directory containing best.pt / last.pt."""
    path = Path(weights_path)
    if path.is_dir():
        for candidate in ("best.pt", "last.pt"):
            if (path / candidate).exists():
                return path / candidate
        raise FileNotFoundError(f"No best.pt or last.pt found inside directory: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Model weights not found at: {path}")
    return path


def read_image(path: Path) -> np.ndarray:
    """Safely reads PNG/JPG images on Windows regardless of path length."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def save_image(path: Path, img: np.ndarray) -> None:
    """Safely writes an image to disk on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    success, encoded = cv2.imencode(ext, img)
    if not success:
        raise ValueError(f"Failed to encode image: {path}")
    encoded.tofile(str(path))


def preprocess_downscale_grayscale(img: np.ndarray, target_size: int) -> np.ndarray:
    """
    1. Downscales image to (target_size x target_size) using INTER_AREA.
    2. Converts to grayscale and duplicates across 3 channels for YOLO inference.
    """
    resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def annotate_image(
    rgb_img: np.ndarray,
    pred_label: str,
    confidence: float,
    boxes_xyxy: list[tuple[float, float, float, float, float]] | None = None,
    input_size: int | None = None,
) -> np.ndarray:
    """
    Draws bounding boxes (when detection boxes are provided) and a readable
    label + confidence badge on the top-left of the original RGB image.
    """
    annotated = rgb_img.copy()
    h, w = annotated.shape[:2]

    # Draw scaled bounding boxes if running a detection model (yolov5nu)
    if boxes_xyxy and input_size:
        scale_x = w / float(input_size)
        scale_y = h / float(input_size)
        box_thickness = max(1, int(round(min(w, h) / 150.0)))
        for x1, y1, x2, y2, box_conf in boxes_xyxy:
            pt1 = (int(round(x1 * scale_x)), int(round(y1 * scale_y)))
            pt2 = (int(round(x2 * scale_x)), int(round(y2 * scale_y)))
            cv2.rectangle(annotated, pt1, pt2, (34, 139, 34), thickness=box_thickness)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, min(w, h) / 300.0)
    thickness = max(1, int(round(font_scale * 2)))

    if boxes_xyxy:
        text = f"INSECT ({len(boxes_xyxy)}): {confidence * 100:.1f}%"
    else:
        text = f"{pred_label.upper()}: {confidence * 100:.1f}%"

    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    pad = max(4, int(round(font_scale * 8)))
    box_w = min(w, text_w + pad * 2)
    box_h = min(h, text_h + baseline + pad * 2)

    # Green background for insect, red for not_insect (BGR format)
    bg_color = (34, 139, 34) if pred_label == "insect" else (0, 0, 200)
    text_color = (255, 255, 255)

    cv2.rectangle(annotated, (0, 0), (box_w, box_h), bg_color, thickness=-1)
    cv2.putText(
        annotated,
        text,
        (pad, text_h + pad),
        font,
        font_scale,
        text_color,
        thickness,
        lineType=cv2.LINE_AA,
    )
    return annotated


# ==========================================
# 3. UNIFIED BATCH INFERENCE & EXPORT (CLS + DETECT)
# ==========================================
def run_inference_and_export(
    weights_path: str | Path,
    input_dir: str | Path = CROPS_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    imgsz: int = 160,
    batch_size: int = BATCH_SIZE,
    conf_threshold: float = CONF_THRESHOLD,
    save_annotated: bool = True,
) -> None:
    """
    Runs batch inference on a folder of images using either a YOLO classification model
    (e.g. yolo11n-cls) or a YOLO object detection model (e.g. yolov5nu), exports sorted
    annotated RGB images into insect/ and not_insect/ folders, and writes predictions.csv.
    """
    resolved_weights = resolve_weights_file(weights_path)
    in_root = Path(input_dir)
    out_root = Path(output_dir)

    if not in_root.exists():
        raise FileNotFoundError(f"Input folder not found at: {in_root}")

    crop_files = sorted(
        p for p in in_root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not crop_files:
        print(f"No images found in {in_root}")
        return

    print(f"\nLoading model: {resolved_weights}")
    model = YOLO(str(resolved_weights))
    task = model.task  # "classify" or "detect"
    print(f"Detected task: {task.upper()} | Classes: {model.names}")

    insect_idx = next((idx for idx, name in model.names.items() if name == "insect"), None)
    if insect_idx is None:
        raise ValueError(f"Class 'insect' not found in model.names: {model.names}")
    not_insect_idx = next((idx for idx, name in model.names.items() if name == "not_insect"), None)

    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "predictions.csv"

    print(
        f"Processing {len(crop_files):,} images in batches of {batch_size} "
        f"(inference on {imgsz}x{imgsz} grayscale, saving annotated RGB)...\n"
    )

    counts = {"insect": 0, "not_insect": 0, "total_boxes": 0, "skipped": 0}
    t_start = time.perf_counter()

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "original_filename",
            "saved_filename",
            "model_task",
            "predicted_class",
            "confidence",
            "insect_prob",
            "not_insect_prob",
            "num_boxes",
        ])

        with tqdm(total=len(crop_files), desc=f"Inference [{task}]", unit="img") as pbar:
            for start in range(0, len(crop_files), batch_size):
                batch_paths = crop_files[start : start + batch_size]

                valid_paths: list[Path] = []
                raw_rgb_batch: list[np.ndarray] = []
                model_input_batch: list[np.ndarray] = []

                for crop_path in batch_paths:
                    try:
                        raw_rgb = read_image(crop_path)
                        model_input = preprocess_downscale_grayscale(raw_rgb, target_size=imgsz)
                        valid_paths.append(crop_path)
                        raw_rgb_batch.append(raw_rgb)
                        model_input_batch.append(model_input)
                    except ValueError as err:
                        counts["skipped"] += 1
                        tqdm.write(f"[WARNING] Skipping unreadable image: {err}")
                        pbar.update(1)

                if not model_input_batch:
                    continue

                predict_kwargs: dict = {
                    "source": model_input_batch,
                    "imgsz": imgsz,
                    "batch": len(model_input_batch),
                    "stream": True,
                    "verbose": False,
                }
                if task == "detect":
                    predict_kwargs["conf"] = conf_threshold

                results = model.predict(**predict_kwargs)

                for crop_path, raw_rgb_img, result in zip(valid_paths, raw_rgb_batch, results):
                    boxes_xyxy: list[tuple[float, float, float, float, float]] = []

                    if task == "classify":
                        probs = result.probs.data.cpu().numpy()
                        insect_prob = float(probs[insect_idx])
                        not_insect_prob = (
                            float(probs[not_insect_idx])
                            if not_insect_idx is not None
                            else (1.0 - insect_prob)
                        )

                        if insect_prob >= conf_threshold:
                            pred_label = "insect"
                            pred_conf = insect_prob
                        else:
                            pred_label = "not_insect"
                            pred_conf = not_insect_prob

                    elif task == "detect":
                        if result.boxes is not None and len(result.boxes) > 0:
                            xyxy_arr = result.boxes.xyxy.cpu().numpy()
                            conf_arr = result.boxes.conf.cpu().numpy()
                            cls_arr = result.boxes.cls.cpu().numpy().astype(int)

                            for (x1, y1, x2, y2), c, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                                if cls_id == insect_idx and float(c) >= conf_threshold:
                                    boxes_xyxy.append((float(x1), float(y1), float(x2), float(y2), float(c)))

                        if boxes_xyxy:
                            pred_label = "insect"
                            insect_prob = max(b[4] for b in boxes_xyxy)
                            not_insect_prob = 1.0 - insect_prob
                            pred_conf = insect_prob
                            counts["total_boxes"] += len(boxes_xyxy)
                        else:
                            pred_label = "not_insect"
                            insect_prob = 0.0
                            not_insect_prob = 1.0
                            pred_conf = 1.0

                    else:
                        raise ValueError(f"Unsupported YOLO task: {task}")

                    counts[pred_label] += 1

                    saved_name = f"{pred_label}_{pred_conf:.2f}_{crop_path.name}"
                    if save_annotated:
                        annotated_rgb = annotate_image(
                            raw_rgb_img,
                            pred_label,
                            pred_conf,
                            boxes_xyxy=boxes_xyxy if task == "detect" else None,
                            input_size=imgsz if task == "detect" else None,
                        )
                        out_img_path = out_root / pred_label / saved_name
                        save_image(out_img_path, annotated_rgb)

                    writer.writerow([
                        crop_path.name,
                        saved_name,
                        task,
                        pred_label,
                        f"{pred_conf:.4f}",
                        f"{insect_prob:.4f}",
                        f"{not_insect_prob:.4f}",
                        len(boxes_xyxy),
                    ])

                    pbar.update(1)

    elapsed = time.perf_counter() - t_start
    total_valid = counts["insect"] + counts["not_insect"]
    fps = total_valid / elapsed if elapsed > 0 else 0.0

    print("\n" + "=" * 55)
    print(f"BATCH INFERENCE COMPLETE ({task.upper()})")
    print("=" * 55)
    print(f"Total Processed:  {total_valid:,} (Skipped: {counts['skipped']})")
    print(f"Insect:           {counts['insect']:,}")
    print(f"Not Insect:       {counts['not_insect']:,}")
    if task == "detect":
        print(f"Total Boxes:      {counts['total_boxes']:,}")
    print(f"Elapsed Time:     {elapsed:.2f} s ({fps:.1f} img/s)")
    print(f"Output Folder:    {out_root}")
    print(f"CSV Report:       {csv_path}")
    print("=" * 55)


# ==========================================
# 4. MAIN RUNNER (BOTH CLS AND YOLOV5NU)
# ==========================================
if __name__ == "__main__":
    # 1. Run YOLO11n-cls Binary Classifier
    run_inference_and_export(
        weights_path=CLS_WEIGHTS,
        input_dir=CROPS_DIR,
        output_dir=OUTPUT_DIR / "yolo11n_cls",
        imgsz=CLS_IMGSZ,
        conf_threshold=CONF_THRESHOLD,
    )

    # 2. Run YOLOv5nu Object Detector
    run_inference_and_export(
        weights_path=DET_WEIGHTS,
        input_dir=CROPS_DIR,
        output_dir=OUTPUT_DIR / "yolov5nu_det",
        imgsz=DET_IMGSZ,
        conf_threshold=CONF_THRESHOLD,
    )