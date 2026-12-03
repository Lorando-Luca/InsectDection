import argparse
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm
from ultralytics import YOLO, settings

from dataset_preparator import (
    PROCESSED_BASE_DIR,
    DEFAULT_SEED,
)

# ==========================================
# 1. GLOBAL CONFIGURATION & PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_RUNS_DIR = SCRIPT_DIR / "runs"
PROJECT_WEIGHTS_DIR = SCRIPT_DIR / "weights"

settings.update({
    "runs_dir": str(PROJECT_RUNS_DIR),
    "weights_dir": str(PROJECT_WEIGHTS_DIR),
})

# --- Prepared Dataset Directories ---
MULTICLASS_PRETRAIN_DIR = PROCESSED_BASE_DIR / "inat_pretrain_cls_multiclass"
BINARY_PRETRAIN_DIR = PROCESSED_BASE_DIR / "inat_pretrain_cls_binary"
COMBINED_BINARY_DIR = PROCESSED_BASE_DIR / "combined_cls_binary"

# --- Default Pretrained Checkpoints (Used ONLY in --main-only mode) ---
DEFAULT_MOBILENETV2_PRETRAIN_PATH = Path(
    r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\Code\InsectDection\DatesetPreparator\runs\classify\mobilenetv2_cls_binary_pretrain\weights\best.pt"
)

# --- Default Hyperparameters ---
YOLO11_MODEL_CONFIG = "yolo11n-cls.yaml"
# YOLOV8_MODEL_CONFIG = "yolov8n-cls.yaml"
DEFAULT_PRETRAIN_EPOCHS = 50
DEFAULT_BINARY_PRETRAIN_EPOCHS = 100
DEFAULT_MAIN_TRAIN_EPOCHS = 100
DEFAULT_IMG_SIZE = 96
DEFAULT_BATCH_SIZE = 64


# ==========================================
# 2. CLI ARGUMENT PARSER
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train multi-stage YOLO11, YOLOv8, and/or MobileNetV2 classification models for insect detection."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["yolo11", "yolov8", "yolo", "mobilenetv2", "all"],
        default="mobilenetv2",
        help="Model architecture(s) to train: 'yolo11', 'yolov8', 'yolo' (both YOLOs), 'mobilenetv2', or 'all' (default: mobilenetv2)",
    )
    parser.add_argument(
        "--full-pipeline",
        action="store_true",
        help="Run all 3 training stages (Stages 1, 2, and 3) instead of defaulting to Stage 3 main-only training.",
    )
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=DEFAULT_PRETRAIN_EPOCHS,
        help=f"Epochs for Stage 1 multi-class pretraining (default: {DEFAULT_PRETRAIN_EPOCHS})",
    )
    parser.add_argument(
        "--binary-pretrain-epochs",
        type=int,
        default=DEFAULT_BINARY_PRETRAIN_EPOCHS,
        help=f"Epochs for Stage 2 binary pretraining (default: {DEFAULT_BINARY_PRETRAIN_EPOCHS})",
    )
    parser.add_argument(
        "--main-epochs",
        type=int,
        default=DEFAULT_MAIN_TRAIN_EPOCHS,
        help=f"Epochs for Stage 3 main combined training (default: {DEFAULT_MAIN_TRAIN_EPOCHS})",
    )
    parser.add_argument(
        "--imgsz", "--img-size",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Input image size for training (default: {DEFAULT_IMG_SIZE})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for training (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--pretrained-imagenet",
        action="store_true",
        help="Initialize MobileNetV2 Stage 1 with ImageNet weights instead of training from scratch.",
    )
    args = parser.parse_args()
    args.main_only = not args.full_pipeline
    return args

# ==========================================
# 3. SHARED UTILITIES
# ==========================================
def set_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_duration(seconds: float) -> str:
    """Formats seconds into a readable string (e.g., 1m 23.4s or 1h 05m 12s)."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {secs:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02d}m {int(secs):02d}s"


def verify_datasets_exist(dataset_dirs: list[Path]) -> None:
    """Verifies that all required prepared training datasets exist."""
    missing = [
        d for d in dataset_dirs
        if not (d.exists() and (d / "train").exists() and (d / "val").exists())
    ]
    if missing:
        missing_str = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing or incomplete prepared dataset(s):\n  - {missing_str}"
        )


def cleanup_intermediate_run(weights_path: Path) -> None:
    """Deletes the parent run folder of an intermediate checkpoint to save disk space."""
    run_dir = weights_path.parent.parent
    if run_dir.exists() and run_dir.parent == (PROJECT_RUNS_DIR / "classify"):
        shutil.rmtree(run_dir, ignore_errors=True)
        print(f"Cleaned up intermediate run directory: {run_dir}")


# ==========================================
# 4. YOLO CLASSIFIER TRAINER (YOLO11 & YOLOv8)
# ==========================================
def train_yolo_classifier(
    dataset_dir: Path,
    model_source: str | Path,
    epochs: int = DEFAULT_PRETRAIN_EPOCHS,
    imgsz: int = DEFAULT_IMG_SIZE,
    batch: int = DEFAULT_BATCH_SIZE,
    dropout: float = 0.5,
    lr0: float = 0.001,
    freeze: int | list[int] | None = None,
    flipud: float = 0.5,
    fliplr: float = 0.5,
    run_name: str = "yolo_cls",
) -> Path:
    """
    Trains an Ultralytics YOLO classification model (YOLO11 or YOLOv8) with flip augmentations.
    """
    PROJECT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_source))
    project_dir = PROJECT_RUNS_DIR / "classify"

    print(
        f"\n--- STARTING YOLO TRAINING ({run_name} | source={model_source} | epochs={epochs} "
        f"| imgsz={imgsz} | dropout={dropout} | freeze={freeze}) ---"
    )
    model.train(
        data=str(dataset_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        optimizer="Adam",
        flipud=flipud,
        fliplr=fliplr,
        dropout=dropout,
        freeze=freeze,
        workers=4,
        seed=DEFAULT_SEED,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    best_weights = project_dir / run_name / "weights" / "best.pt"
    print(f"\nYOLO training complete. Best weights saved at: {best_weights}")
    return best_weights


def run_yolo_pipeline(
    args: argparse.Namespace,
    model_config: str,
    model_prefix: str,
    display_name: str,
) -> dict[str, Path]:
    if args.main_only:
        print("\n==========================================")
        print(f"RUNNING MAIN-ONLY {display_name} STAGE 3")
        print("==========================================")

        pretrained_weights = (
            PROJECT_RUNS_DIR / "classify" / f"{model_prefix}_binary_pretrain" / "weights" / "best.pt"
        )
        if not pretrained_weights.exists():
            raise FileNotFoundError(
                f"Pretrained YOLO checkpoint not found at: {pretrained_weights}\n"
                f"Run full pipeline first without --main-only."
            )

        main_binary_weights = train_yolo_classifier(
            dataset_dir=COMBINED_BINARY_DIR,
            model_source=pretrained_weights,
            epochs=args.main_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            dropout=0.0,
            lr0=0.0003,
            freeze=None,
            run_name=f"{model_prefix}_main_combined",
        )
        return {
            "binary_pretrain": pretrained_weights,
            "main_combined": main_binary_weights,
        }

    print("\n==========================================")
    print(f"RUNNING 3-STAGE {display_name} PIPELINE")
    print("==========================================")

    # Stage 1: Multi-class pretrain (temporary)
    multiclass_weights = train_yolo_classifier(
        dataset_dir=MULTICLASS_PRETRAIN_DIR,
        model_source=model_config,
        epochs=args.pretrain_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        dropout=0.5,
        lr0=0.001,
        freeze=None,
        run_name=f"{model_prefix}_multiclass_pretrain_tmp",
    )

    # Stage 2: Binary pretrain (kept)
    binary_pretrain_weights = train_yolo_classifier(
        dataset_dir=BINARY_PRETRAIN_DIR,
        model_source=multiclass_weights,
        epochs=args.binary_pretrain_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        dropout=0.5,
        lr0=0.0005,
        freeze=None,
        run_name=f"{model_prefix}_binary_pretrain",
    )
    cleanup_intermediate_run(multiclass_weights)

    # Stage 3: Final combined model (kept)
    main_binary_weights = train_yolo_classifier(
        dataset_dir=COMBINED_BINARY_DIR,
        model_source=binary_pretrain_weights,
        epochs=args.main_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        dropout=0.0,
        lr0=0.0003,
        freeze=None,
        run_name=f"{model_prefix}_main_combined",
    )

    return {
        "binary_pretrain": binary_pretrain_weights,
        "main_combined": main_binary_weights,
    }


# ==========================================
# 5. MOBILENETV2 CLASSIFIER TRAINER
# ==========================================
def load_mobilenetv2_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Loads a saved MobileNetV2 checkpoint from a .pt file or run directory."""
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "weights" / "best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Pretrained MobileNetV2 checkpoint not found at: {checkpoint_path}\n"
            f"Run full pipeline first without --main-only."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def build_mobilenetv2(
    num_classes: int,
    dropout: float = 0.2,
    init_state_dict: dict[str, torch.Tensor] | None = None,
    use_imagenet: bool = False,
) -> nn.Module:
    """
    Creates a MobileNetV2 model with `num_classes` outputs.
    If `init_state_dict` is provided, loads backbone weights in memory and replaces
    the classifier head if the number of classes differs.
    """
    imagenet_weights = models.MobileNet_V2_Weights.DEFAULT if (use_imagenet and init_state_dict is None) else None
    model = models.mobilenet_v2(weights=imagenet_weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )

    if init_state_dict is not None:
        state_dict = dict(init_state_dict)
        head_weight_key = "classifier.1.weight"
        if head_weight_key in state_dict and state_dict[head_weight_key].shape[0] != num_classes:
            state_dict = {
                k: v for k, v in state_dict.items()
                if not k.startswith("classifier.")
            }
            print(f"Replaced classification head -> {num_classes} classes (transferred backbone weights in memory).")

        model.load_state_dict(state_dict, strict=False)

    return model


def train_mobilenetv2_classifier(
    dataset_dir: Path,
    init_state_dict: dict[str, torch.Tensor] | None = None,
    use_imagenet: bool = False,
    epochs: int = DEFAULT_PRETRAIN_EPOCHS,
    imgsz: int = DEFAULT_IMG_SIZE,
    batch: int = DEFAULT_BATCH_SIZE,
    dropout: float = 0.5,
    lr0: float = 0.001,
    freeze_backbone: bool = False,
    flipud: float = 0.5,
    fliplr: float = 0.5,
    run_name: str = "mobilenetv2_cls",
    save_checkpoint: bool = True,
) -> tuple[Path | None, dict[str, torch.Tensor]]:
    """
    Trains a MobileNetV2 classification model.
    Returns `(best_weights_path_or_None, best_state_dict)`. When `save_checkpoint=False`,
    weights are only kept in memory and not written to disk.
    """
    stage_start_time = time.perf_counter()
    set_seed(DEFAULT_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if save_checkpoint:
        PROJECT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        run_weights_dir = PROJECT_RUNS_DIR / "classify" / run_name / "weights"
        run_weights_dir.mkdir(parents=True, exist_ok=True)
        best_weights = run_weights_dir / "best.pt"
        last_weights = run_weights_dir / "last.pt"
    else:
        best_weights = None
        last_weights = None

    train_transform = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.RandomHorizontalFlip(p=fliplr),
        transforms.RandomVerticalFlip(p=flipud),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(root=str(dataset_dir / "train"), transform=train_transform)
    val_dataset = datasets.ImageFolder(root=str(dataset_dir / "val"), transform=val_transform)
    num_classes = len(train_dataset.classes)

    print(
        f"[{run_name}] Dataset loaded from {dataset_dir.name}: "
        f"{len(train_dataset):,} train imgs | {len(val_dataset):,} val imgs "
        f"(total per epoch: {len(train_dataset) + len(val_dataset):,} imgs)"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_mobilenetv2(
        num_classes=num_classes,
        dropout=dropout,
        init_state_dict=init_state_dict,
        use_imagenet=use_imagenet,
    ).to(device)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_val_acc = -1.0
    best_state_dict: dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }

    print(
        f"\n--- STARTING MOBILENETV2 TRAINING ({run_name} | save={save_checkpoint} | device={device} "
        f"| classes={num_classes} | epochs={epochs} | imgsz={imgsz} | dropout={dropout}) ---"
    )

    for epoch in range(1, epochs + 1):
        epoch_start_time = time.perf_counter()

        # --- Train ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", unit="batch", leave=False)
        for images, labels in train_pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            train_pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [Val]", unit="batch", leave=False):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        avg_train_loss = train_loss / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        avg_val_loss = val_loss / max(1, val_total)
        val_acc = val_correct / max(1, val_total)
        epoch_elapsed = time.perf_counter() - epoch_start_time

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({format_duration(epoch_elapsed)}) | "
            f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        if save_checkpoint and last_weights is not None and best_weights is not None:
            checkpoint_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "classes": train_dataset.classes,
                "class_to_idx": train_dataset.class_to_idx,
                "imgsz": imgsz,
                "val_acc": val_acc,
            }
            torch.save(checkpoint_payload, last_weights)
            if val_acc == best_val_acc:
                torch.save(checkpoint_payload, best_weights)

    stage_elapsed = time.perf_counter() - stage_start_time
    if save_checkpoint:
        print(
            f"\nMobileNetV2 stage complete in {format_duration(stage_elapsed)} "
            f"(Best Val Acc: {best_val_acc:.4f}). Best weights saved at: {best_weights}"
        )
    else:
        print(
            f"\nMobileNetV2 pretrain stage complete in {format_duration(stage_elapsed)} "
            f"(Best Val Acc: {best_val_acc:.4f}). Kept weights in memory."
        )

    return best_weights, best_state_dict


def run_mobilenetv2_pipeline(args: argparse.Namespace) -> dict[str, Path]:
    pipeline_start_time = time.perf_counter()

    # Load existing pretrained model ONLY when --main-only is enabled
    if args.main_only:
        print("\n==========================================")
        print("RUNNING MAIN-ONLY MOBILENETV2 STAGE 3")
        print("==========================================")

        pretrained_weights = DEFAULT_MOBILENETV2_PRETRAIN_PATH
        print(f"Loading pretrained weights from: {pretrained_weights}")
        binary_pretrain_state = load_mobilenetv2_state_dict(pretrained_weights)

        main_binary_weights, _ = train_mobilenetv2_classifier(
            dataset_dir=COMBINED_BINARY_DIR,
            init_state_dict=binary_pretrain_state,
            epochs=args.main_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            dropout=0.0,
            lr0=0.0003,
            freeze_backbone=False,
            run_name="mobilenetv2_cls_main_combined",
            save_checkpoint=True,
        )

        total_pipeline_elapsed = time.perf_counter() - pipeline_start_time
        print(f"\nTotal MobileNetV2 main-only training time: {format_duration(total_pipeline_elapsed)}")

        assert main_binary_weights is not None
        return {
            "binary_pretrain": pretrained_weights,
            "main_combined": main_binary_weights,
        }

    # Full 3-stage training (does NOT touch DEFAULT_MOBILENETV2_PRETRAIN_PATH)
    print("\n==========================================")
    print("RUNNING 3-STAGE MOBILENETV2 PIPELINE")
    print("==========================================")

    # Stage 1: Multi-class pretrain (in-memory only, not saved to disk)
    _, multiclass_state = train_mobilenetv2_classifier(
        dataset_dir=MULTICLASS_PRETRAIN_DIR,
        init_state_dict=None,
        use_imagenet=args.pretrained_imagenet,
        epochs=args.pretrain_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        dropout=0.5,
        lr0=0.001,
        freeze_backbone=False,
        run_name="mobilenetv2_cls_multiclass_pretrain",
        save_checkpoint=False,
    )

    # Stage 2: Binary pretrain (saved to disk)
    binary_pretrain_weights, binary_pretrain_state = train_mobilenetv2_classifier(
        dataset_dir=BINARY_PRETRAIN_DIR,
        init_state_dict=multiclass_state,
        epochs=args.binary_pretrain_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        dropout=0.5,
        lr0=0.0005,
        freeze_backbone=False,
        run_name="mobilenetv2_cls_binary_pretrain",
        save_checkpoint=True,
    )

    # Stage 3: Main training on combined dataset (saved to disk)
    main_binary_weights, _ = train_mobilenetv2_classifier(
        dataset_dir=COMBINED_BINARY_DIR,
        init_state_dict=binary_pretrain_state,
        epochs=args.main_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        dropout=0.5,
        lr0=0.0003,
        freeze_backbone=False,
        run_name="mobilenetv2_cls_main_combined",
        save_checkpoint=True,
    )

    total_pipeline_elapsed = time.perf_counter() - pipeline_start_time
    print(f"\nTotal MobileNetV2 3-stage pipeline time: {format_duration(total_pipeline_elapsed)}")

    assert binary_pretrain_weights is not None and main_binary_weights is not None
    return {
        "binary_pretrain": binary_pretrain_weights,
        "main_combined": main_binary_weights,
    }


# ==========================================
# 6. MAIN CLASSIFICATION PIPELINE
# ==========================================
if __name__ == "__main__":
    args = parse_args()

    # Verify only the required datasets exist
    if args.main_only:
        verify_datasets_exist([COMBINED_BINARY_DIR])
    else:
        verify_datasets_exist([
            MULTICLASS_PRETRAIN_DIR,
            BINARY_PRETRAIN_DIR,
            COMBINED_BINARY_DIR,
        ])

    saved_weights: dict[str, dict[str, Path]] = {}

    if args.model in ("yolo11", "yolo", "all"):
        saved_weights["YOLO11-cls"] = run_yolo_pipeline(
            args=args,
            model_config=YOLO11_MODEL_CONFIG,
            model_prefix="yolo11n_cls",
            display_name="YOLO11-CLS",
        )

    if args.model in ("yolov8", "yolo", "all"):
        saved_weights["YOLOv8-cls"] = run_yolo_pipeline(
            args=args,
            model_config=YOLOV8_MODEL_CONFIG,
            model_prefix="yolov8n_cls",
            display_name="YOLOV8-CLS",
        )

    if args.model in ("mobilenetv2", "all"):
        saved_weights["MobileNetV2"] = run_mobilenetv2_pipeline(args)

    print("\n==========================================")
    print("ALL REQUESTED TRAINING PIPELINES FINISHED!")
    print("==========================================")
    for model_name, paths in saved_weights.items():
        print(f"\n[{model_name}]")
        print(f"  1. Pretrained weights used: {paths['binary_pretrain']}")
        print(f"  2. Main Combined weights:   {paths['main_combined']}")