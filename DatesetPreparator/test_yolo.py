import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torchvision import models, transforms
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from dataset_preparator import PROCESSED_BASE_DIR

# ==========================================
# 1. CONFIGURATION & DEFAULT PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_RUNS_DIR = SCRIPT_DIR / "runs"
CLS_RUNS_DIR = PROJECT_RUNS_DIR / "classify"

# --- Default Trained Classifier Weights ---
CLS_WEIGHTS_MAP = {
    "yolo11": {
        "main": CLS_RUNS_DIR / "yolo11n_cls_main_combined" / "weights" / "best.pt",
        "pretrain": CLS_RUNS_DIR / "yolo11n_cls_binary_pretrain" / "weights" / "best.pt",
    },
    "yolov8": {
        "main": CLS_RUNS_DIR / "yolov8n_cls_main_combined" / "weights" / "best.pt",
        "pretrain": CLS_RUNS_DIR / "yolov8n_cls_binary_pretrain" / "weights" / "best.pt",
    },
    "mobilenetv2": {
        "main": CLS_RUNS_DIR / "mobilenetv2_cls_main_combined" / "weights" / "best.pt",
        "pretrain": CLS_RUNS_DIR / "mobilenetv2_cls_binary_pretrain" / "weights" / "best.pt",
    },
}

# --- Default Trained Detector Weights ---
DEFAULT_DET_WEIGHTS = PROJECT_RUNS_DIR / "detect" / "yolov5nu_ecostack_ami" / "weights" / "best.pt"

# --- Dataset Paths ---
COMBINED_BINARY_DIR = PROCESSED_BASE_DIR / "combined_cls_binary"
BINARY_PRETRAIN_DIR = PROCESSED_BASE_DIR / "inat_pretrain_cls_binary"
INAT_BINARY_DIR = PROCESSED_BASE_DIR / "inat_cls_binary"
AMI_BINARY_DIR = PROCESSED_BASE_DIR / "ami_trap_cls_binary"
ECOSTACK_BINARY_DIR = PROCESSED_BASE_DIR / "ecostack_cls_binary"

COMBINED_DET_YAML = PROCESSED_BASE_DIR / "combined_ecostack_ami" / "data.yaml"
ECOSTACK_DET_YAML = PROCESSED_BASE_DIR / "ecostack" / "data.yaml"
AMI_DET_YAML = PROCESSED_BASE_DIR / "ami_trap" / "data.yaml"

# --- Default Evaluation Hyperparameters ---
DEFAULT_CLS_IMG_SIZE = 96
DEFAULT_CLS_BATCH_SIZE = 64
DEFAULT_POSITIVE_LABEL = "positive"

DEFAULT_DET_IMG_SIZE = 160
DEFAULT_DET_BATCH_SIZE = 64
DEFAULT_DET_CONF_THRESHOLD = 0.25


# ==========================================
# 2. CLI ARGUMENT PARSER
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO11, YOLOv8, MobileNetV2 classifiers and/or YOLO object detectors."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["cls", "det", "all"],
        default="cls",
        help="Evaluation mode: 'cls' (classifiers), 'det' (object detector), or 'all' (default: cls)",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["yolo11", "yolov8", "mobilenetv2", "all"],
        default="all",
        help="Classifier architecture(s) to evaluate (default: all)",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["main", "pretrain", "both"],
        default="main",
        help="Which trained stage checkpoint to evaluate: 'main', 'pretrain', or 'both' (default: main)",
    )
    parser.add_argument(
        "--cls-dataset",
        type=Path,
        default=COMBINED_BINARY_DIR,
        help=f"Path to prepared binary classification dataset (default: {COMBINED_BINARY_DIR})",
    )
    parser.add_argument(
        "--positive-label",
        type=str,
        default=DEFAULT_POSITIVE_LABEL,
        help=f"Name of positive class folder (default: {DEFAULT_POSITIVE_LABEL})",
    )
    parser.add_argument(
        "--imgsz", "--img-size",
        type=int,
        default=DEFAULT_CLS_IMG_SIZE,
        help=f"Input image size for classification evaluation (default: {DEFAULT_CLS_IMG_SIZE})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_CLS_BATCH_SIZE,
        help=f"Batch size for evaluation (default: {DEFAULT_CLS_BATCH_SIZE})",
    )
    return parser.parse_args()


# ==========================================
# 3. HELPERS & BENCHMARKING UTILITIES
# ==========================================
def read_image_bgr(path: Path) -> np.ndarray:
    """Reads an image safely from disk into a BGR NumPy array."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def read_image_rgb_pil(path: Path) -> Image.Image:
    """Reads an image safely from disk into a 3-channel RGB PIL Image."""
    with Image.open(path) as img:
        return img.convert("RGB")


def resolve_weights_file(weights_path: str | Path) -> Path:
    """Accepts either a direct .pt path or a weights/ folder containing best.pt / last.pt."""
    path = Path(weights_path)
    if path.is_dir():
        for candidate in ("best.pt", "last.pt"):
            if (path / candidate).exists():
                return path / candidate
        raise FileNotFoundError(f"No best.pt or last.pt found inside directory: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found at: {path}")
    return path


def dir_has_images(directory: Path) -> bool:
    """Returns True if directory exists and contains at least one image file."""
    if not directory.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        for p in directory.rglob("*")
    )


def get_pytorch_footprint(pytorch_model: nn.Module, weights_path: Path, imgsz: int) -> dict:
    """Computes model file size, layers, parameters, and GFLOPs for any PyTorch nn.Module."""
    disk_size_mb = weights_path.stat().st_size / (1024 ** 2)
    layers = len(list(pytorch_model.modules()))
    params = sum(p.numel() for p in pytorch_model.parameters())

    try:
        gflops = float(get_flops(pytorch_model, imgsz=imgsz))
    except Exception:
        gflops = 0.0

    return {
        "weights_mb": disk_size_mb,
        "layers": layers,
        "parameters": params,
        "gflops": gflops,
    }


def benchmark_yolo_inference_time(
    model: YOLO,
    sample_images: list[Path],
    imgsz: int,
    warmup_runs: int = 10,
    bench_runs: int = 100,
) -> dict:
    """Measures single-image inference latency (ms) and throughput (FPS) for Ultralytics YOLO."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded_samples = [read_image_bgr(p) for p in sample_images[: min(20, len(sample_images))]]

    for i in range(warmup_runs):
        model.predict(source=loaded_samples[i % len(loaded_samples)], imgsz=imgsz, device=device, verbose=False)

    latencies_ms = []
    for i in range(bench_runs):
        img = loaded_samples[i % len(loaded_samples)]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        model.predict(source=img, imgsz=imgsz, device=device, verbose=False)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    std_ms = float(np.std(latencies_ms))
    return {
        "device": device,
        "mean_latency_ms": mean_ms,
        "std_latency_ms": std_ms,
        "fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


def benchmark_mobilenet_inference_time(
    model: nn.Module,
    transform: transforms.Compose,
    sample_images: list[Path],
    device: torch.device,
    warmup_runs: int = 10,
    bench_runs: int = 100,
) -> dict:
    """Measures single-image inference latency (ms) and throughput (FPS) for PyTorch MobileNetV2."""
    model.eval()
    loaded_samples = [read_image_rgb_pil(p) for p in sample_images[: min(20, len(sample_images))]]

    with torch.no_grad():
        for i in range(warmup_runs):
            tensor = transform(loaded_samples[i % len(loaded_samples)]).unsqueeze(0).to(device)
            _ = model(tensor)

        latencies_ms = []
        for i in range(bench_runs):
            pil_img = loaded_samples[i % len(loaded_samples)]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            tensor = transform(pil_img).unsqueeze(0).to(device)
            _ = model(tensor)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    std_ms = float(np.std(latencies_ms))
    return {
        "device": str(device),
        "mean_latency_ms": mean_ms,
        "std_latency_ms": std_ms,
        "fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


# ==========================================
# 4. CLASSIFICATION EVALUATION (YOLO & MOBILENETV2)
# ==========================================
def _load_mobilenetv2_from_checkpoint(weights_path: Path, device: torch.device) -> tuple[nn.Module, dict[int, str], int]:
    """Loads a saved PyTorch MobileNetV2 checkpoint created by train_classifiers.py."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]
    saved_imgsz: int = int(ckpt.get("imgsz", DEFAULT_CLS_IMG_SIZE))

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.0),
        nn.Linear(in_features, len(classes)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    idx_to_name = {idx: name for idx, name in enumerate(classes)}
    return model, idx_to_name, saved_imgsz


def test_classifier(
    weights_path: str | Path,
    dataset_dir: Path = COMBINED_BINARY_DIR,
    imgsz: int | None = None,
    batch_size: int = DEFAULT_CLS_BATCH_SIZE,
    positive_label: str = DEFAULT_POSITIVE_LABEL,
    split: str | None = None,
) -> dict:
    """
    Evaluates binary Accuracy, Precision, Recall, F1, Confusion Matrix, Model Footprint,
    and Inference Latency for both Ultralytics YOLO and PyTorch MobileNetV2 checkpoints.
    """
    resolved_weights = resolve_weights_file(weights_path)

    if split is not None:
        eval_split = split
    else:
        eval_split = "test" if dir_has_images(dataset_dir / "test") else "val"

    eval_dir = dataset_dir / eval_split
    if not dir_has_images(eval_dir):
        raise FileNotFoundError(f"No images found for split '{eval_split}' in {dataset_dir}")

    # Detect whether checkpoint is MobileNetV2 (dict with 'model_state_dict') or Ultralytics YOLO
    raw_ckpt = torch.load(resolved_weights, map_location="cpu", weights_only=False)
    is_mobilenet = isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt
    del raw_ckpt

    print(f"\nLoading classification model for testing: {resolved_weights}")

    if is_mobilenet:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mn_model, class_names, ckpt_imgsz = _load_mobilenetv2_from_checkpoint(resolved_weights, device)
        eval_imgsz = imgsz if imgsz is not None else ckpt_imgsz
        arch_label = "MobileNetV2"
    else:
        yolo_model = YOLO(str(resolved_weights))
        class_names = yolo_model.names
        eval_imgsz = imgsz if imgsz is not None else DEFAULT_CLS_IMG_SIZE
        arch_label = "YOLO-cls"

    print(f"Architecture: {arch_label} | Eval imgsz: {eval_imgsz} | Model class names: {class_names}")

    if positive_label not in class_names.values():
        raise ValueError(f"Positive label '{positive_label}' not found in model classes: {class_names}")
    pos_idx = next(idx for idx, name in class_names.items() if name == positive_label)

    image_paths: list[Path] = []
    y_true: list[int] = []  # 1 = positive, 0 = negative

    for class_dir in sorted(eval_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = 1 if class_dir.name == positive_label else 0
        for img_path in sorted(class_dir.glob("*.*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                image_paths.append(img_path)
                y_true.append(label)

    print(f"Running evaluation on {len(image_paths):,} '{eval_split}' images...")
    y_pred: list[int] = []

    if is_mobilenet:
        val_transform = transforms.Compose([
            transforms.Resize((eval_imgsz, eval_imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        with torch.no_grad():
            for start in tqdm(range(0, len(image_paths), batch_size), desc=f"Testing MobileNetV2 [{eval_split}]", unit="batch"):
                batch_paths = image_paths[start : start + batch_size]
                batch_tensors = torch.stack([val_transform(read_image_rgb_pil(p)) for p in batch_paths]).to(device)
                outputs = mn_model(batch_tensors)
                preds = outputs.argmax(dim=1).cpu().tolist()
                y_pred.extend(1 if p == pos_idx else 0 for p in preds)

        footprint = get_pytorch_footprint(mn_model, resolved_weights, imgsz=eval_imgsz)
        perf = benchmark_mobilenet_inference_time(mn_model, val_transform, image_paths[:20], device=device)
    else:
        for start in tqdm(range(0, len(image_paths), batch_size), desc=f"Testing YOLO-cls [{eval_split}]", unit="batch"):
            batch_paths = image_paths[start : start + batch_size]
            batch_imgs = [read_image_bgr(p) for p in batch_paths]

            results = yolo_model.predict(
                source=batch_imgs,
                imgsz=eval_imgsz,
                batch=batch_size,
                stream=True,
                verbose=False,
            )

            for res in results:
                pred_idx = int(res.probs.top1)
                y_pred.append(1 if pred_idx == pos_idx else 0)

        footprint = get_pytorch_footprint(yolo_model.model, resolved_weights, imgsz=eval_imgsz)
        perf = benchmark_yolo_inference_time(yolo_model, image_paths[:20], imgsz=eval_imgsz)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    acc = accuracy_score(y_true_arr, y_pred_arr)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, pos_label=1, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()

    print("\n" + "=" * 60)
    print(f"{arch_label.upper()} FOOTPRINT ({len(class_names)} CLASSES)")
    print("=" * 60)
    print(f"Weights File Size:      {footprint['weights_mb']:.2f} MB")
    print(f"Total Layers:           {footprint['layers']}")
    print(f"Total Parameters:       {footprint['parameters']:,}")
    print(f"FLOPs (@ {eval_imgsz}x{eval_imgsz}):       {footprint['gflops']:.3f} GFLOPs")

    print("\n" + "=" * 60)
    print(f"INFERENCE TIME (Device: {perf['device']})")
    print("=" * 60)
    print(f"Single-Image Latency:   {perf['mean_latency_ms']:.2f} +/- {perf['std_latency_ms']:.2f} ms")
    print(f"Throughput:             {perf['fps']:.1f} FPS")

    print("\n" + "=" * 60)
    print(f"CLASSIFICATION [{eval_split.upper()}] METRICS ({len(y_true_arr):,} images | 1={positive_label})")
    print("=" * 60)
    print(f"Accuracy:               {acc * 100:.2f}%")
    print(f"Precision ({positive_label}):   {precision * 100:.2f}%")
    print(f"Recall ({positive_label}):      {recall * 100:.2f}%")
    print(f"F1 Score ({positive_label}):    {f1 * 100:.2f}%")
    print("-" * 60)
    print(f"Confusion Matrix -> TP: {tp:,} | FP: {fp:,} | TN: {tn:,} | FN: {fn:,}")
    print("=" * 60)

    return {
        "weights": str(resolved_weights),
        "arch": arch_label,
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fps": perf["fps"],
        "latency_ms": perf["mean_latency_ms"],
        "params": footprint["parameters"],
        "gflops": footprint["gflops"],
    }


# ==========================================
# 5. OBJECT DETECTION (BOX) EVALUATION
# ==========================================
def test_detector(
    weights_path: str | Path = DEFAULT_DET_WEIGHTS,
    data_yaml: str | Path = COMBINED_DET_YAML,
    imgsz: int = DEFAULT_DET_IMG_SIZE,
    batch_size: int = DEFAULT_DET_BATCH_SIZE,
    conf_threshold: float = DEFAULT_DET_CONF_THRESHOLD,
    split: str | None = None,
) -> None:
    """
    Evaluates box-level mAP/Precision/Recall/F1, image-level binary Confusion Matrix & Accuracy,
    Model Footprint, and Inference Latency (falls back to 'val' if 'test' is empty).
    """
    resolved_weights = resolve_weights_file(weights_path)
    yaml_path = Path(data_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found at: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_path = Path(cfg["path"]) if "path" in cfg else yaml_path.parent

    def _get_split_image_dirs(split_name: str) -> list[Path]:
        raw = cfg.get(split_name, [])
        if isinstance(raw, (str, Path)):
            raw = [raw]
        dirs: list[Path] = []
        for entry in raw:
            p = Path(entry)
            resolved = p if p.is_absolute() else (base_path / p)
            if dir_has_images(resolved):
                dirs.append(resolved)
        return dirs

    if split is not None:
        eval_split = split
        eval_image_dirs = _get_split_image_dirs(eval_split)
    else:
        test_dirs = _get_split_image_dirs("test")
        if test_dirs:
            eval_split = "test"
            eval_image_dirs = test_dirs
        else:
            eval_split = "val"
            eval_image_dirs = _get_split_image_dirs("val")

    if not eval_image_dirs:
        raise FileNotFoundError(f"No non-empty evaluation image directories found for split '{eval_split}' in {yaml_path}")

    print(f"\nLoading detection model for testing: {resolved_weights}")
    model = YOLO(str(resolved_weights))

    # 1. Compute box-level Precision, Recall, F1, and mAP50
    print(f"Running box-level validation metrics on '{eval_split}' split...")
    metrics = model.val(
        data=str(yaml_path),
        split=eval_split,
        imgsz=imgsz,
        conf=conf_threshold,
        plots=False,
        save=False,
        verbose=False,
    )

    box_precision = float(metrics.box.mp)
    box_recall = float(metrics.box.mr)
    box_f1 = (2 * box_precision * box_recall) / (box_precision + box_recall) if (box_precision + box_recall) > 0 else 0.0
    box_map50 = float(metrics.box.map50)

    # 2. Compute image-level binary Accuracy, Precision, Recall, F1 & Confusion Matrix
    all_eval_images = sorted(
        img
        for d in eval_image_dirs
        for img in d.glob("*.*")
        if img.is_file() and img.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    y_true: list[int] = []
    y_pred: list[int] = []

    for img_path in all_eval_images:
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        has_insect_gt = 1 if (lbl_path.exists() and lbl_path.stat().st_size > 0) else 0
        y_true.append(has_insect_gt)

    for start in tqdm(range(0, len(all_eval_images), batch_size), desc=f"Testing DET [{eval_split}]", unit="batch"):
        batch_paths = all_eval_images[start : start + batch_size]
        batch_imgs = [read_image_bgr(p) for p in batch_paths]

        results = model.predict(
            source=batch_imgs,
            imgsz=imgsz,
            conf=conf_threshold,
            batch=batch_size,
            save=False,
            verbose=False,
            stream=True,
        )

        for res in results:
            y_pred.append(1 if len(res.boxes) > 0 else 0)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    img_acc = accuracy_score(y_true_arr, y_pred_arr)
    img_prec, img_rec, img_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, pos_label=1, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()

    footprint = get_pytorch_footprint(model.model, resolved_weights, imgsz=imgsz)
    perf = benchmark_yolo_inference_time(model, all_eval_images[:20], imgsz=imgsz)

    print("\n" + "=" * 60)
    print("DETECTION MODEL FOOTPRINT")
    print("=" * 60)
    print(f"Weights File Size:      {footprint['weights_mb']:.2f} MB")
    print(f"Total Layers:           {footprint['layers']}")
    print(f"Total Parameters:       {footprint['parameters']:,}")
    print(f"FLOPs (@ {imgsz}x{imgsz}):       {footprint['gflops']:.3f} GFLOPs")

    print("\n" + "=" * 60)
    print(f"INFERENCE TIME (Device: {perf['device']})")
    print("=" * 60)
    print(f"Single-Image Latency:   {perf['mean_latency_ms']:.2f} +/- {perf['std_latency_ms']:.2f} ms")
    print(f"Throughput:             {perf['fps']:.1f} FPS")

    print("\n" + "=" * 60)
    print(f"DETECTION [{eval_split.upper()}] BOX-LEVEL METRICS")
    print("=" * 60)
    print(f"Box Precision:          {box_precision * 100:.2f}%")
    print(f"Box Recall:             {box_recall * 100:.2f}%")
    print(f"Box F1 Score:           {box_f1 * 100:.2f}%")
    print(f"Box mAP@50:             {box_map50 * 100:.2f}%")

    print("\n" + "=" * 60)
    print(f"DETECTION [{eval_split.upper()}] IMAGE-LEVEL BINARY METRICS ({len(y_true_arr):,} tiles)")
    print("=" * 60)
    print(f"Image Accuracy:         {img_acc * 100:.2f}%")
    print(f"Image Precision:        {img_prec * 100:.2f}%")
    print(f"Image Recall:           {img_rec * 100:.2f}%")
    print(f"Image F1 Score:         {img_f1 * 100:.2f}%")
    print("-" * 60)
    print(f"Confusion Matrix -> TP: {tp:,} | FP: {fp:,} | TN: {tn:,} | FN: {fn:,}")
    print("=" * 60)


# ==========================================
# 6. MAIN EVALUATION RUNNER
# Usage:
#   python test_models.py --mode cls --model all --stage main --imgsz 96
#   python test_models.py --mode cls --model mobilenetv2 --stage both --imgsz 96
#   python test_models.py --mode det
# ==========================================
if __name__ == "__main__":
    args = parse_args()

    if args.mode in ("cls", "all"):
        models_to_eval = ["yolo11", "yolov8", "mobilenetv2"] if args.model == "all" else [args.model]
        stages_to_eval = ["main", "pretrain"] if args.stage == "both" else [args.stage]

        summary_rows: list[tuple[str, dict]] = []

        for m_name in models_to_eval:
            for stg in stages_to_eval:
                w_path = CLS_WEIGHTS_MAP[m_name][stg]
                if not w_path.exists():
                    print(f"\n[SKIP] Weights not found for {m_name} ({stg}): {w_path}")
                    continue

                ds_dir = (
                    BINARY_PRETRAIN_DIR
                    if (stg == "pretrain" and args.cls_dataset == COMBINED_BINARY_DIR)
                    else args.cls_dataset
                )
                res = test_classifier(
                    weights_path=w_path,
                    dataset_dir=ds_dir,
                    imgsz=args.imgsz,
                    batch_size=args.batch,
                    positive_label=args.positive_label,
                )
                summary_rows.append((f"{m_name} ({stg})", res))

        if len(summary_rows) > 1:
            print("\n" + "=" * 78)
            print("CLASSIFICATION COMPARISON SUMMARY")
            print("=" * 78)
            print(f"{'Model':<24} | {'Acc':>7} | {'Prec':>7} | {'Rec':>7} | {'F1':>7} | {'FPS':>7}")
            print("-" * 78)
            for label, r in summary_rows:
                print(
                    f"{label:<24} | {r['acc']*100:>6.2f}% | {r['precision']*100:>6.2f}% | "
                    f"{r['recall']*100:>6.2f}% | {r['f1']*100:>6.2f}% | {r['fps']:>7.1f}"
                )
            print("=" * 78)

    if args.mode in ("det", "all"):
        test_detector(
            weights_path=DEFAULT_DET_WEIGHTS,
            data_yaml=COMBINED_DET_YAML,
            imgsz=DEFAULT_DET_IMG_SIZE,
            batch_size=args.batch,
        )