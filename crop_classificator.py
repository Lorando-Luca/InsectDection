import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from tqdm import tqdm
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
CLS_RUNS_DIR = SCRIPT_DIR / "DatesetPreparator" / "runs" / "classify"

# --- Default Trained Model Weights ---
WEIGHTS_MAP = {
    "yolo11": CLS_RUNS_DIR / "yolo11n_cls_main_combined" / "weights" / "best.pt",
    "yolov8": CLS_RUNS_DIR / "yolov8n_cls_main_combined" / "weights" / "best.pt",
    "mobilenetv2": CLS_RUNS_DIR / "mobilenetv2_cls_main_combined" / "weights" / "best.pt",
}

# --- Input & Output Directories ---
CROPS_DIR = SCRIPT_DIR / "ProcessedFrames" / "YOLO_Crops_Output"
OUTPUT_DIR = SCRIPT_DIR / "ProcessedFrames" / "Classified_Crops_Output"

# --- Inference Hyperparameters ---
CLS_IMGSZ = 96
BATCH_SIZE = 64
CONF_THRESHOLD = 0.50
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ==========================================
# 2. CLI ARGUMENT PARSER
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run batch binary classification inference with YOLO11, YOLOv8, and/or MobileNetV2."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["yolo11", "yolov8", "mobilenetv2", "all"],
        default="all",
        help="Model architecture(s) to run: 'yolo11', 'yolov8', 'mobilenetv2', or 'all' (default: all)",
    )
    return parser.parse_args()


# ==========================================
# 3. IMAGE I/O & PREPROCESSING HELPERS
# ==========================================
def resolve_weights_file(weights_path: str | Path) -> Path | None:
    """
    Accepts either a direct .pt file path or a weights/ directory containing best.pt / last.pt.
    Returns None if the weights file cannot be found.
    """
    path = Path(weights_path)
    if path.is_dir():
        for candidate in ("best.pt", "last.pt"):
            if (path / candidate).exists():
                return path / candidate
        return None
    if not path.exists():
        return None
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
    2. Converts to grayscale and duplicates across 3 channels for inference.
    """
    resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def annotate_image(
    rgb_img: np.ndarray,
    pred_label: str,
    confidence: float,
) -> np.ndarray:
    """Draws a readable label + confidence badge on the top-left of the original RGB image."""
    annotated = rgb_img.copy()
    h, w = annotated.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, min(w, h) / 300.0)
    thickness = max(1, int(round(font_scale * 2)))

    text = f"{pred_label.upper()}: {confidence * 100:.1f}%"
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    pad = max(4, int(round(font_scale * 8)))
    box_w = min(w, text_w + pad * 2)
    box_h = min(h, text_h + baseline + pad * 2)

    # Green background for positive, red for negative (BGR format)
    bg_color = (34, 139, 34) if pred_label == "positive" else (0, 0, 200)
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


def _load_mobilenetv2(weights_path: Path, device: torch.device) -> tuple[nn.Module, dict[int, str]]:
    """Loads a PyTorch MobileNetV2 checkpoint saved by train_classifiers.py."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.0),
        nn.Linear(in_features, len(classes)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    idx_to_name = {idx: name for idx, name in enumerate(classes)}
    return model, idx_to_name


# ==========================================
# 4. BATCH CLASSIFICATION INFERENCE & EXPORT
# ==========================================
def run_inference_and_export(
    weights_path: str | Path,
    input_dir: str | Path = CROPS_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    imgsz: int = CLS_IMGSZ,
    batch_size: int = BATCH_SIZE,
    conf_threshold: float = CONF_THRESHOLD,
    save_annotated: bool = True,
) -> None:
    """
    Runs batch inference on a folder of images using either a YOLO or MobileNetV2
    binary classification model, exports sorted annotated RGB images into positive/ and negative/
    folders, and writes predictions.csv. Skips if weights are not found.
    """
    resolved_weights = resolve_weights_file(weights_path)
    if resolved_weights is None:
        print(f"\n[SKIP] Model weights not found at: {weights_path}")
        return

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

    # Auto-detect MobileNetV2 vs Ultralytics YOLO checkpoint
    raw_ckpt = torch.load(resolved_weights, map_location="cpu", weights_only=False)
    is_mobilenet = isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt
    del raw_ckpt

    print(f"\nLoading model: {resolved_weights}")

    if is_mobilenet:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mn_model, class_names = _load_mobilenetv2(resolved_weights, device)
        arch_name = f"MobileNetV2 ({device})"
        mn_normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    else:
        yolo_model = YOLO(str(resolved_weights))
        if yolo_model.task != "classify":
            raise ValueError(f"Expected a 'classify' model, got '{yolo_model.task}'.")
        class_names = yolo_model.names
        arch_name = "YOLO-cls"

    print(f"Architecture: {arch_name} | Classes: {class_names}")

    positive_idx = next((idx for idx, name in class_names.items() if name == "positive"), None)
    if positive_idx is None:
        raise ValueError(f"Class 'positive' not found in model classes: {class_names}")
    negative_idx = next((idx for idx, name in class_names.items() if name == "negative"), None)

    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "predictions.csv"

    print(
        f"Processing {len(crop_files):,} images in batches of {batch_size} "
        f"(inference on {imgsz}x{imgsz} grayscale, saving annotated RGB)...\n"
    )

    counts = {"positive": 0, "negative": 0, "skipped": 0}
    t_start = time.perf_counter()

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "original_filename",
            "saved_filename",
            "predicted_class",
            "confidence",
            "positive_prob",
            "negative_prob",
        ])

        with tqdm(total=len(crop_files), desc=f"Inference [{arch_name}]", unit="img") as pbar:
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

                batch_probs: list[np.ndarray] = []

                if is_mobilenet:
                    tensors = []
                    for bgr_img in model_input_batch:
                        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
                        t = torch.from_numpy(rgb_img).permute(2, 0, 1).float().div_(255.0)
                        tensors.append(mn_normalize(t))
                    batch_tensor = torch.stack(tensors).to(device)

                    with torch.no_grad():
                        logits = mn_model(batch_tensor)
                        probs_tensor = torch.softmax(logits, dim=1)
                        batch_probs = list(probs_tensor.cpu().numpy())
                else:
                    results = yolo_model.predict(
                        source=model_input_batch,
                        imgsz=imgsz,
                        batch=len(model_input_batch),
                        stream=True,
                        verbose=False,
                    )
                    batch_probs = [res.probs.data.cpu().numpy() for res in results]

                for crop_path, raw_rgb_img, probs in zip(valid_paths, raw_rgb_batch, batch_probs):
                    positive_prob = float(probs[positive_idx])
                    negative_prob = (
                        float(probs[negative_idx])
                        if negative_idx is not None
                        else (1.0 - positive_prob)
                    )

                    if positive_prob >= conf_threshold:
                        pred_label = "positive"
                        pred_conf = positive_prob
                    else:
                        pred_label = "negative"
                        pred_conf = negative_prob

                    counts[pred_label] += 1

                    saved_name = f"{pred_label}_{pred_conf:.2f}_{crop_path.name}"
                    if save_annotated:
                        annotated_rgb = annotate_image(raw_rgb_img, pred_label, pred_conf)
                        out_img_path = out_root / pred_label / saved_name
                        save_image(out_img_path, annotated_rgb)

                    writer.writerow([
                        crop_path.name,
                        saved_name,
                        pred_label,
                        f"{pred_conf:.4f}",
                        f"{positive_prob:.4f}",
                        f"{negative_prob:.4f}",
                    ])

                    pbar.update(1)

    elapsed = time.perf_counter() - t_start
    total_valid = counts["positive"] + counts["negative"]
    fps = total_valid / elapsed if elapsed > 0 else 0.0

    print("\n" + "=" * 55)
    print(f"BATCH CLASSIFICATION COMPLETE ({arch_name})")
    print("=" * 55)
    print(f"Total Processed:  {total_valid:,} (Skipped: {counts['skipped']})")
    print(f"Positive:         {counts['positive']:,}")
    print(f"Negative:         {counts['negative']:,}")
    print(f"Elapsed Time:     {elapsed:.2f} s ({fps:.1f} img/s)")
    print(f"Output Folder:    {out_root}")
    print(f"CSV Report:       {csv_path}")
    print("=" * 55)


# ==========================================
# 5. MAIN RUNNER
# Usage: python infer_classifier.py [--model <yolo11|yolov8|mobilenetv2|all>]
# ==========================================
if __name__ == "__main__":
    args = parse_args()

    models_to_run = list(WEIGHTS_MAP.keys()) if args.model == "all" else [args.model]

    for model_name in models_to_run:
        run_inference_and_export(
            weights_path=WEIGHTS_MAP[model_name],
            input_dir=CROPS_DIR,
            output_dir=OUTPUT_DIR / f"{model_name}_cls",
            imgsz=CLS_IMGSZ,
            batch_size=BATCH_SIZE,
            conf_threshold=CONF_THRESHOLD,
        )