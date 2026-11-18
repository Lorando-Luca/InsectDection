import time
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from dataset_preparator import PROCESSED_BASE_DIR

# ==========================================
# 1. CONFIGURATION & DEFAULT PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_RUNS_DIR = SCRIPT_DIR / "runs"

# --- Default Trained Weights ---
DEFAULT_BINARY_CLS_WEIGHTS = PROJECT_RUNS_DIR / "classify" / "yolo11n_cls_binary_finetune" / "weights" / "best.pt"
DEFAULT_DET_WEIGHTS = PROJECT_RUNS_DIR / "detect" / "yolov5nu_ecostack_ami" / "weights" / "best.pt"

# --- Dataset Paths ---
BINARY_CLS_DIR = PROCESSED_BASE_DIR / "inat_cls_binary"
COMBINED_DET_YAML = PROCESSED_BASE_DIR / "combined_ecostack_ami" / "data.yaml"
ECOSTACK_DET_YAML = PROCESSED_BASE_DIR / "ecostack" / "data.yaml"
AMI_DET_YAML = PROCESSED_BASE_DIR / "ami_trap" / "data.yaml"

# --- Evaluation Hyperparameters ---
CLS_IMG_SIZE = 128
CLS_BATCH_SIZE = 64

DET_IMG_SIZE = 160
DET_BATCH_SIZE = 64
DET_CONF_THRESHOLD = 0.25


# ==========================================
# 2. HELPERS & BENCHMARKING UTILITIES
# ==========================================
def read_image(path: Path) -> np.ndarray:
    """Reads an image safely from disk into a BGR NumPy array."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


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


def get_model_footprint(model: YOLO, weights_path: Path, imgsz: int) -> dict:
    """Computes model file size, layers, parameters, and GFLOPs."""
    disk_size_mb = weights_path.stat().st_size / (1024 ** 2)
    pytorch_model = model.model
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


def benchmark_inference_time(
    model: YOLO,
    sample_images: list[Path],
    imgsz: int,
    warmup_runs: int = 10,
    bench_runs: int = 100,
) -> dict:
    """Measures single-image inference latency (ms) and throughput (FPS)."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded_samples = [read_image(p) for p in sample_images[: min(20, len(sample_images))]]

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


# ==========================================
# 3. CLASSIFICATION EVALUATION
# ==========================================
def test_classifier(
    weights_path: str | Path = DEFAULT_BINARY_CLS_WEIGHTS,
    dataset_dir: Path = BINARY_CLS_DIR,
    imgsz: int = CLS_IMG_SIZE,
    batch_size: int = CLS_BATCH_SIZE,
    positive_label: str = "insect",
    split: str | None = None,
) -> None:
    """
    Evaluates binary Accuracy, Precision, Recall, F1, Confusion Matrix, Model Footprint,
    and Inference Latency (falls back to 'val' if 'test' is empty).
    """
    resolved_weights = resolve_weights_file(weights_path)

    if split is not None:
        eval_split = split
    else:
        eval_split = "test" if dir_has_images(dataset_dir / "test") else "val"

    eval_dir = dataset_dir / eval_split
    if not dir_has_images(eval_dir):
        raise FileNotFoundError(f"No images found for split '{eval_split}' in {dataset_dir}")

    print(f"\nLoading classification model for testing: {resolved_weights}")
    model = YOLO(str(resolved_weights))
    print(f"Model class names: {model.names}")

    insect_idx = next(idx for idx, name in model.names.items() if name == positive_label)

    image_paths: list[Path] = []
    y_true: list[int] = []  # 1 = insect, 0 = not_insect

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

    for start in tqdm(range(0, len(image_paths), batch_size), desc=f"Testing CLS [{eval_split}]", unit="batch"):
        batch_paths = image_paths[start : start + batch_size]
        batch_imgs = [read_image(p) for p in batch_paths]

        results = model.predict(
            source=batch_imgs,
            imgsz=imgsz,
            batch=batch_size,
            stream=True,
            verbose=False,
        )

        for res in results:
            pred_idx = int(res.probs.top1)
            y_pred.append(1 if pred_idx == insect_idx else 0)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    acc = accuracy_score(y_true_arr, y_pred_arr)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, pos_label=1, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()

    footprint = get_model_footprint(model, resolved_weights, imgsz=imgsz)
    perf = benchmark_inference_time(model, image_paths[:20], imgsz=imgsz)

    print("\n" + "=" * 55)
    print(f"CLASSIFICATION MODEL FOOTPRINT ({len(model.names)} CLASSES)")
    print("=" * 55)
    print(f"Weights File Size:      {footprint['weights_mb']:.2f} MB")
    print(f"Total Layers:           {footprint['layers']}")
    print(f"Total Parameters:       {footprint['parameters']:,}")
    print(f"FLOPs (@ {imgsz}x{imgsz}):     {footprint['gflops']:.3f} GFLOPs")

    print("\n" + "=" * 55)
    print(f"INFERENCE TIME (Device: {perf['device']})")
    print("=" * 55)
    print(f"Single-Image Latency:   {perf['mean_latency_ms']:.2f} ± {perf['std_latency_ms']:.2f} ms")
    print(f"Throughput:             {perf['fps']:.1f} FPS")

    print("\n" + "=" * 55)
    print(f"CLASSIFICATION [{eval_split.upper()}] METRICS ({len(y_true_arr):,} images | 1=Insect, 0=Not Insect)")
    print("=" * 55)
    print(f"Accuracy:               {acc * 100:.2f}%")
    print(f"Precision (Insect):     {precision * 100:.2f}%")
    print(f"Recall (Insect):        {recall * 100:.2f}%")
    print(f"F1 Score (Insect):      {f1 * 100:.2f}%")
    print("-" * 55)
    print(f"Confusion Matrix -> TP: {tp:,} | FP: {fp:,} | TN: {tn:,} | FN: {fn:,}")
    print("=" * 55)


# ==========================================
# 4. OBJECT DETECTION (BOX) EVALUATION
# ==========================================
def test_detector(
    weights_path: str | Path = DEFAULT_DET_WEIGHTS,
    data_yaml: str | Path = COMBINED_DET_YAML,
    imgsz: int = DET_IMG_SIZE,
    batch_size: int = DET_BATCH_SIZE,
    conf_threshold: float = DET_CONF_THRESHOLD,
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
        batch_imgs = [read_image(p) for p in batch_paths]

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

    footprint = get_model_footprint(model, resolved_weights, imgsz=imgsz)
    perf = benchmark_inference_time(model, all_eval_images[:20], imgsz=imgsz)

    print("\n" + "=" * 55)
    print("DETECTION MODEL FOOTPRINT")
    print("=" * 55)
    print(f"Weights File Size:      {footprint['weights_mb']:.2f} MB")
    print(f"Total Layers:           {footprint['layers']}")
    print(f"Total Parameters:       {footprint['parameters']:,}")
    print(f"FLOPs (@ {imgsz}x{imgsz}):     {footprint['gflops']:.3f} GFLOPs")

    print("\n" + "=" * 55)
    print(f"INFERENCE TIME (Device: {perf['device']})")
    print("=" * 55)
    print(f"Single-Image Latency:   {perf['mean_latency_ms']:.2f} ± {perf['std_latency_ms']:.2f} ms")
    print(f"Throughput:             {perf['fps']:.1f} FPS")

    print("\n" + "=" * 55)
    print(f"DETECTION [{eval_split.upper()}] BOX-LEVEL METRICS")
    print("=" * 55)
    print(f"Box Precision:          {box_precision * 100:.2f}%")
    print(f"Box Recall:             {box_recall * 100:.2f}%")
    print(f"Box F1 Score:           {box_f1 * 100:.2f}%")
    print(f"Box mAP@50:             {box_map50 * 100:.2f}%")

    print("\n" + "=" * 55)
    print(f"DETECTION [{eval_split.upper()}] IMAGE-LEVEL BINARY METRICS ({len(y_true_arr):,} tiles)")
    print("=" * 55)
    print(f"Image Accuracy:         {img_acc * 100:.2f}%")
    print(f"Image Precision:        {img_prec * 100:.2f}%")
    print(f"Image Recall:           {img_rec * 100:.2f}%")
    print(f"Image F1 Score:         {img_f1 * 100:.2f}%")
    print("-" * 55)
    print(f"Confusion Matrix -> TP: {tp:,} | FP: {fp:,} | TN: {tn:,} | FN: {fn:,}")
    print("=" * 55)


# ==========================================
# 5. MAIN EVALUATION RUNNER
# ==========================================
if __name__ == "__main__":
    # 1. Test Binary Classifier (uses 'test' if available, else 'val')
    test_classifier(
        weights_path=DEFAULT_BINARY_CLS_WEIGHTS,
        dataset_dir=BINARY_CLS_DIR,
        imgsz=CLS_IMG_SIZE,
    )

    # 2. Test Object Detector (uses 'test' if available, else 'val')
    test_detector(
        weights_path=DEFAULT_DET_WEIGHTS,
        data_yaml=COMBINED_DET_YAML,
        imgsz=DET_IMG_SIZE,
    )