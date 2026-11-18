from pathlib import Path
import yaml
from ultralytics import YOLO, settings

from dataset_preparator import (
    PROCESSED_BASE_DIR,
    DEFAULT_SEED,
    prepare_multiclass_cls_split,
    prepare_binary_cls_split,
    prepare_bounding_box,
)

# ==========================================
# 1. GLOBAL CONFIGURATION & ULTRALYTICS PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_RUNS_DIR = SCRIPT_DIR / "runs"
PROJECT_WEIGHTS_DIR = SCRIPT_DIR / "weights"

# Override global Ultralytics paths so all artifacts stay inside the project folder
settings.update({
    "runs_dir": str(PROJECT_RUNS_DIR),
    "weights_dir": str(PROJECT_WEIGHTS_DIR),
})

# --- Raw Source Dataset Paths ---
RAW_CLS_DIR = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\iNatmini_10perclass")
RAW_ECOSTACK_DIR = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\EcoStack")
RAW_AMI_DIR = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\AMI traps")

# --- Prepared Dataset Directories ---
MULTICLASS_CLS_DIR = PROCESSED_BASE_DIR / "inat_cls_multiclass"
BINARY_CLS_DIR = PROCESSED_BASE_DIR / "inat_cls_binary"
ECOSTACK_DET_DIR = PROCESSED_BASE_DIR / "ecostack"
AMI_DET_DIR = PROCESSED_BASE_DIR / "ami_trap"
COMBINED_DET_DIR = PROCESSED_BASE_DIR / "combined_ecostack_ami"

# --- Part A: YOLO Classification Hyperparameters ---
CLS_MODEL_CONFIG = "yolo11n-cls.yaml"
CLS_IMG_SIZE = 128
CLS_BATCH_SIZE = 64
CLS_EPOCHS = 5

# --- Part B: YOLO Object Detection (Box) Hyperparameters ---
DET_MODEL_WEIGHTS = PROJECT_WEIGHTS_DIR / "yolov5nu.pt"
DET_IMG_SIZE = 160
DET_BATCH_SIZE = 64
DET_EPOCHS = 5


# ==========================================
# 2. HELPERS
# ==========================================
def _dir_has_images(directory: Path) -> bool:
    """Returns True if directory exists and contains at least one image file."""
    if not directory.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        for p in directory.rglob("*")
    )


def create_combined_detection_yaml(
    dataset_dirs: list[Path],
    output_dir: Path = COMBINED_DET_DIR,
    class_names: list[str] | None = None,
) -> Path:
    """
    Creates a unified data.yaml combining train/val/test image paths from multiple
    prepared YOLO bounding-box datasets without copying or duplicating files.
    """
    if class_names is None:
        class_names = ["insect"]

    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / "data.yaml"

    train_paths = []
    val_paths = []
    test_paths = []

    for ds_dir in dataset_dirs:
        if _dir_has_images(ds_dir / "train" / "images"):
            train_paths.append(str((ds_dir / "train" / "images").resolve()))
        if _dir_has_images(ds_dir / "val" / "images"):
            val_paths.append(str((ds_dir / "val" / "images").resolve()))
        if _dir_has_images(ds_dir / "test" / "images"):
            test_paths.append(str((ds_dir / "test" / "images").resolve()))

    if not train_paths or not val_paths:
        raise ValueError("Combined dataset requires at least one non-empty 'train/images' and 'val/images' directory.")

    data_config: dict = {
        "train": train_paths,
        "val": val_paths,
    }
    if test_paths:
        data_config["test"] = test_paths
    data_config["nc"] = len(class_names)
    data_config["names"] = class_names

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_config, f, sort_keys=False)

    print(f"Created combined detection config at: {yaml_path}")
    return yaml_path


# ==========================================
# 3. YOLO CLASSIFICATION TRAINING
# ==========================================
def train_classifier(
    dataset_dir: Path,
    model_source: str | Path = CLS_MODEL_CONFIG,
    epochs: int = CLS_EPOCHS,
    imgsz: int = CLS_IMG_SIZE,
    batch: int = CLS_BATCH_SIZE,
    dropout: float = 0.5,
    lr0: float = 0.001,
    freeze: int | list[int] | None = None,
    run_name: str = "yolo11n_cls",
) -> Path:
    """
    Trains a YOLO classification model.
    When `model_source` is a pretrained .pt checkpoint with a different number of classes,
    Ultralytics automatically replaces the classification head while keeping backbone weights.
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Classification dataset not found at: {dataset_dir}")

    PROJECT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_source))
    project_dir = PROJECT_RUNS_DIR / "classify"

    print(f"\n--- STARTING CLASSIFICATION TRAINING ({run_name} | dropout={dropout} | freeze={freeze}) ---")
    model.train(
        data=str(dataset_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        optimizer="Adam",
        flipud=0.5,
        fliplr=0.0,
        dropout=dropout,
        freeze=freeze,
        workers=4,
        seed=DEFAULT_SEED,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    best_weights = project_dir / run_name / "weights" / "best.pt"
    print(f"\nClassifier training complete. Best weights saved at: {best_weights}")
    return best_weights


# ==========================================
# 4. YOLO OBJECT DETECTION (BOX) TRAINING
# ==========================================
def train_object_detector(
    data_yaml: str | Path,
    model_weights: str | Path = DET_MODEL_WEIGHTS,
    epochs: int = DET_EPOCHS,
    imgsz: int = DET_IMG_SIZE,
    batch: int = DET_BATCH_SIZE,
    run_name: str = "insect_detector",
) -> Path:
    """Trains a YOLO bounding-box detector using data.yaml."""
    yaml_path = Path(data_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found at: {yaml_path}")

    PROJECT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_weights))
    project_dir = PROJECT_RUNS_DIR / "detect"

    print(f"\n--- STARTING DETECTION TRAINING ({run_name}) ---")
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=DEFAULT_SEED,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    best_weights = project_dir / run_name / "weights" / "best.pt"
    print(f"\nDetection training complete. Best weights saved at: {best_weights}")
    return best_weights


# ==========================================
# 5. MAIN TRAINING PIPELINE
# ==========================================
if __name__ == "__main__":
    # ------------------------------------------
    # TRAIN 1: YOLO CLASSIFICATION
    # Step 1A: Pretrain on Multi-Class (with dropout)
    # Step 1B: Replace head with Binary, unfreeze all layers, remove dropout (dropout=0.0)
    # ------------------------------------------
    prepare_multiclass_cls_split(
        src_dir=RAW_CLS_DIR,
        dst_dir=MULTICLASS_CLS_DIR,
        val_per_class=1,
        test_per_class=1,
    )

    prepare_binary_cls_split(
        src_dir=MULTICLASS_CLS_DIR,
        dst_dir=BINARY_CLS_DIR,
        positive_keyword="_Insecta_",
        positive_label="insect",
        negative_label="not_insect",
    )

    multiclass_weights = train_classifier(
        dataset_dir=MULTICLASS_CLS_DIR,
        model_source=CLS_MODEL_CONFIG,
        epochs=CLS_EPOCHS,
        imgsz=CLS_IMG_SIZE,
        batch=CLS_BATCH_SIZE,
        dropout=0.5,
        lr0=0.001,
        freeze=None,
        run_name="yolo11n_cls_multiclass_pretrain",
    )

    binary_cls_weights = train_classifier(
        dataset_dir=BINARY_CLS_DIR,
        model_source=multiclass_weights,
        epochs=CLS_EPOCHS,
        imgsz=CLS_IMG_SIZE,
        batch=CLS_BATCH_SIZE,
        dropout=0.0,
        lr0=0.0005,
        freeze=None,
        run_name="yolo11n_cls_binary_finetune",
    )

    # ------------------------------------------
    # TRAIN 2: YOLO OBJECT DETECTION (yolov5nu on EcoStack + AMI)
    # ------------------------------------------
    prepare_bounding_box(
        src_dir=RAW_ECOSTACK_DIR,
        dst_dir=ECOSTACK_DET_DIR,
        class_names=["insect"],
        tile_n=(2, 3),
        prefix="ecostack",
        grayscale=True,
        downscale=160,
        num_previews=5,
    )

    prepare_bounding_box(
        src_dir=RAW_AMI_DIR,
        dst_dir=AMI_DET_DIR,
        class_names=["insect"],
        val_ratio=0.2,
        test_ratio=0.0,
        tile_n=(2, 3),
        prefix="ami",
        grayscale=True,
        downscale=160,
        num_previews=5,
    )

    combined_yaml = create_combined_detection_yaml(
        dataset_dirs=[ECOSTACK_DET_DIR, AMI_DET_DIR],
        output_dir=COMBINED_DET_DIR,
        class_names=["insect"],
    )

    det_weights = train_object_detector(
        data_yaml=combined_yaml,
        model_weights=DET_MODEL_WEIGHTS,
        epochs=DET_EPOCHS,
        imgsz=DET_IMG_SIZE,
        batch=DET_BATCH_SIZE,
        run_name="yolov5nu_ecostack_ami",
    )

    print("\nAll training stages finished!")
    print(f"  Binary Classifier weights: {binary_cls_weights}")
    print(f"  Object Detector weights:   {det_weights}")