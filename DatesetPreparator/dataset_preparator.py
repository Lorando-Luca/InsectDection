import os
import re
import random
import shutil
from collections import defaultdict
from pathlib import Path
import cv2
import yaml
from tqdm import tqdm

# ==========================================
# 1. BASE CONFIGURATION
# ==========================================
SCRIPT_DIR = Path(__file__).parent
PROCESSED_BASE_DIR = SCRIPT_DIR / "Processed_dataset"
DEFAULT_SEED = 42
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ==========================================
# 2. HELPER & CLEANUP UTILITIES
# ==========================================
def to_win_long_path(path: Path) -> str:
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def _link_or_copy(src: Path, dst: Path) -> None:
    src_long = to_win_long_path(src)
    dst_long = to_win_long_path(dst)
    if not os.path.exists(dst_long):
        try:
            os.link(src_long, dst_long)
        except OSError:
            shutil.copy2(src_long, dst_long)


# ==========================================
# 3. CLASSIFICATION DATASET PREPARATION
# ==========================================
def prepare_multiclass_cls_split(
    src_dir: Path | str,
    dst_dir: Path | str,
    val_per_class: int = 1,
    test_per_class: int = 0,
    seed: int = DEFAULT_SEED,
) -> Path:
    """
    Organizes class subfolders from src_dir into YOLO's train/, val/, and optional test/ layout[cite: 3].
    """
    src_root = Path(src_dir)
    dst_root = Path(dst_dir)

    if not src_root.exists():
        raise FileNotFoundError(f"Source directory not found: {src_root}")

    required_splits = ["train"]
    if val_per_class > 0:
        required_splits.append("val")
    if test_per_class > 0:
        required_splits.append("test")

    if dst_root.exists() and all((dst_root / s).exists() for s in required_splits):
        print(f"Multi-class split already exists at {dst_root}. Skipping.")
        return dst_root

    if dst_root.exists():
        print(f"Found incomplete split at {dst_root}. Rebuilding...")
        shutil.rmtree(to_win_long_path(dst_root))

    rng = random.Random(seed)
    print(f"Preparing multi-class split ({'/'.join(required_splits)}) at:\n  {dst_root}")

    class_folders = sorted([d for d in src_root.iterdir() if d.is_dir()])

    for class_dir in tqdm(class_folders, desc="Multi-class split", unit="class"):
        images = sorted(class_dir.glob("*.jpg"))
        if not images:
            continue

        rng.shuffle(images)
        val_imgs = images[:val_per_class]
        test_imgs = images[val_per_class : val_per_class + test_per_class]
        train_imgs = images[val_per_class + test_per_class :]

        splits = [
            ("train", train_imgs),
            ("val", val_imgs),
            ("test", test_imgs),
        ]

        for split_name, split_imgs in splits:
            if not split_imgs:
                continue

            target_dir = dst_root / split_name / class_dir.name
            os.makedirs(to_win_long_path(target_dir), exist_ok=True)

            for img_path in split_imgs:
                _link_or_copy(img_path, target_dir / img_path.name)

    print("Multi-class dataset preparation complete!\n")
    return dst_root


def prepare_binary_cls_split(
    src_dir: Path | str,
    dst_dir: Path | str,
    positive_keyword: str = "_Insecta_",
    positive_label: str = "positive",
    negative_label: str = "negative",
    seed: int = DEFAULT_SEED,
) -> Path:
    """
    Builds a 50/50 class-balanced binary dataset from an existing multi-class split directory[cite: 3].
    """
    src_multiclass_root = Path(src_dir)
    dst_binary_root = Path(dst_dir)

    available_splits = [s for s in ["train", "val", "test"] if (src_multiclass_root / s).exists()]
    if not available_splits:
        raise FileNotFoundError(f"No train/val/test splits found in {src_multiclass_root}.")

    if dst_binary_root.exists() and all((dst_binary_root / s).exists() for s in available_splits):
        print(f"Binary split already exists at {dst_binary_root}. Skipping.")
        return dst_binary_root

    if dst_binary_root.exists():
        print(f"Found incomplete binary split at {dst_binary_root}. Rebuilding...")
        shutil.rmtree(to_win_long_path(dst_binary_root))

    rng = random.Random(seed)
    print(f"Preparing balanced binary split ({positive_label} vs. {negative_label}) at:\n  {dst_binary_root}")

    for split_name in available_splits:
        split_src = src_multiclass_root / split_name

        pos_imgs = []
        neg_imgs = []

        class_dirs = [d for d in split_src.iterdir() if d.is_dir()]
        for class_dir in tqdm(class_dirs, desc=f"Scanning {split_name}", unit="class", leave=False):
            imgs = sorted(class_dir.glob("*.jpg"))
            if positive_keyword in class_dir.name:
                pos_imgs.extend(imgs)
            else:
                neg_imgs.extend(imgs)

        min_count = min(len(pos_imgs), len(neg_imgs))
        rng.shuffle(pos_imgs)
        rng.shuffle(neg_imgs)

        balanced_classes = {
            positive_label: pos_imgs[:min_count],
            negative_label: neg_imgs[:min_count],
        }

        for class_name, img_list in balanced_classes.items():
            out_dir = dst_binary_root / split_name / class_name
            os.makedirs(to_win_long_path(out_dir), exist_ok=True)

            for idx, img_path in enumerate(
                tqdm(img_list, desc=f"Binary {split_name} ({class_name})", unit="img", leave=False)
            ):
                _link_or_copy(img_path, out_dir / f"{idx:06d}_{img_path.name}")

        print(f"  [{split_name.upper()}] Balanced -> {positive_label}: {min_count:,} | {negative_label}: {min_count:,}")

    print("Binary dataset preparation complete!\n")
    return dst_binary_root

def prepare_binary_train(
    src_dir: Path | str,
    dst_dir: Path | str,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    positive_keyword: str = "_Insecta_",
    negative_keyword: str = "_Plantae_",
    positive_label: str = "positive",
    negative_label: str = "negative",
    seed: int = DEFAULT_SEED,
) -> Path:
    """
    Builds a 50/50 class-balanced binary classification dataset directly from a raw
    class-subfolder dataset using percentage split ratios (e.g., 0.8 train / 0.2 val):
      - Positive pool: all folders matching `positive_keyword` (e.g., '_Insecta_').
      - Negative pool: all folders matching `negative_keyword` (e.g., '_Plantae_').
      - Splits each species subfolder proportionally first so species representation stays
        stratified, then balances each split so `negative` has the exact same image count
        as `positive`.
    """
    src_root = Path(src_dir)
    dst_binary_root = Path(dst_dir)

    if not src_root.exists():
        raise FileNotFoundError(f"Source directory not found: {src_root}")

    train_ratio = 1.0 - val_ratio - test_ratio
    if train_ratio <= 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError(
            "Invalid split ratios: require val_ratio >= 0, test_ratio >= 0, and val_ratio + test_ratio < 1."
        )

    required_splits = ["train"]
    if val_ratio > 0:
        required_splits.append("val")
    if test_ratio > 0:
        required_splits.append("test")

    if dst_binary_root.exists() and all((dst_binary_root / s).exists() for s in required_splits):
        print(f"Binary split already exists at {dst_binary_root}. Skipping.")
        return dst_binary_root

    if dst_binary_root.exists():
        print(f"Found incomplete binary split at {dst_binary_root}. Rebuilding...")
        shutil.rmtree(to_win_long_path(dst_binary_root))

    rng = random.Random(seed)
    print(
        f"Preparing balanced binary split ({train_ratio:.0%} train / {val_ratio:.0%} val"
        + (f" / {test_ratio:.0%} test" if test_ratio > 0 else "")
        + f") at:\n  {dst_binary_root}"
    )

    split_pools: dict[str, dict[str, list[Path]]] = {
        s: {positive_label: [], negative_label: []} for s in required_splits
    }

    class_folders = sorted([d for d in src_root.iterdir() if d.is_dir()])

    for class_dir in tqdm(class_folders, desc="Scanning raw classes", unit="class"):
        if positive_keyword in class_dir.name:
            target_bucket = positive_label
        elif negative_keyword in class_dir.name:
            target_bucket = negative_label
        else:
            continue  # Skip taxa outside Insecta and Plantae

        images = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            continue

        rng.shuffle(images)
        total = len(images)
        n_test = int(round(total * test_ratio)) if test_ratio > 0 else 0
        n_val = int(round(total * val_ratio)) if val_ratio > 0 else 0
        n_train = max(0, total - n_val - n_test)

        val_imgs = images[:n_val]
        test_imgs = images[n_val : n_val + n_test]
        train_imgs = images[n_val + n_test : n_val + n_test + n_train]

        if "train" in split_pools:
            split_pools["train"][target_bucket].extend(train_imgs)
        if "val" in split_pools:
            split_pools["val"][target_bucket].extend(val_imgs)
        if "test" in split_pools:
            split_pools["test"][target_bucket].extend(test_imgs)

    for split_name in required_splits:
        pos_imgs = split_pools[split_name][positive_label]
        neg_imgs = split_pools[split_name][negative_label]

        total_pos = len(pos_imgs)
        total_neg = len(neg_imgs)
        target_count = min(total_pos, total_neg)

        if total_neg < total_pos:
            print(
                f"  [WARNING] [{split_name.upper()}] {negative_keyword} ({total_neg:,}) has fewer images than "
                f"{positive_keyword} ({total_pos:,}). Capping both at {target_count:,}."
            )

        rng.shuffle(pos_imgs)
        rng.shuffle(neg_imgs)

        balanced_classes = {
            positive_label: pos_imgs[:target_count],
            negative_label: neg_imgs[:target_count],
        }

        for class_name, img_list in balanced_classes.items():
            out_dir = dst_binary_root / split_name / class_name
            os.makedirs(to_win_long_path(out_dir), exist_ok=True)

            for idx, img_path in enumerate(
                tqdm(img_list, desc=f"Binary {split_name} ({class_name})", unit="img", leave=False)
            ):
                _link_or_copy(img_path, out_dir / f"{idx:06d}_{img_path.name}")

        print(
            f"  [{split_name.upper()}] Total Insecta: {total_pos:,} | Total Plantae: {total_neg:,} "
            f"-> Saved {target_count:,} {positive_label} & {target_count:,} {negative_label}"
        )

    print("Direct binary dataset preparation complete!\n")
    return dst_binary_root

# ==========================================
# 4. TILING & GEOMETRY HELPERS
# ==========================================
def _convert_box(tile_w: int, tile_h: int, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    dw = 1.0 / tile_w
    dh = 1.0 / tile_h
    x_center = (box[0] + box[2]) / 2.0 * dw
    y_center = (box[1] + box[3]) / 2.0 * dh
    width = (box[2] - box[0]) * dw
    height = (box[3] - box[1]) * dh
    return x_center, y_center, width, height


def _yolo_to_pixel_box(
    img_w: int, img_h: int, x_center: float, y_center: float, width: float, height: float
) -> tuple[float, float, float, float]:
    box_w = width * img_w
    box_h = height * img_h
    xmin = max(0.0, (x_center * img_w) - (box_w / 2.0))
    ymin = max(0.0, (y_center * img_h) - (box_h / 2.0))
    xmax = min(float(img_w), xmin + box_w)
    ymax = min(float(img_h), ymin + box_h)
    return xmin, ymin, xmax, ymax


def _parse_yolo_txt(
    txt_path: Path, img_w: int, img_h: int, single_class: bool = True
) -> list[tuple[int, float, float, float, float]]:
    """Parses a YOLO .txt file. Empty file returns [] (background / no objects)[cite: 4]."""
    boxes = []
    if not txt_path.exists():
        return boxes

    with open(to_win_long_path(txt_path), "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = 0 if single_class else int(parts[0])
            xc, yc, w, h = map(float, parts[1:5])
            xmin, ymin, xmax, ymax = _yolo_to_pixel_box(img_w, img_h, xc, yc, w, h)
            if xmax > xmin and ymax > ymin:
                boxes.append((cls_id, xmin, ymin, xmax, ymax))
    return boxes


def _compute_intersection(
    boxA: tuple[float, float, float, float], boxB: tuple[float, float, float, float]
) -> tuple[float, float, float, float] | None:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    if xB <= xA or yB <= yA:
        return None
    return (xA, yA, xB, yB)


def _resize_tile(tile_crop, downscale: int | tuple[int, int] | float | None):
    if downscale is None:
        return tile_crop

    h, w = tile_crop.shape[:2]

    if isinstance(downscale, (tuple, list)):
        if len(downscale) != 2:
            raise ValueError("downscale tuple must have 2 elements: (width, height).")
        new_w, new_h = int(downscale[0]), int(downscale[1])
    elif isinstance(downscale, int):
        if downscale <= 0:
            raise ValueError("downscale pixel size must be positive.")
        new_w, new_h = downscale, downscale
    elif isinstance(downscale, float):
        if not (0.0 < downscale <= 1.0):
            raise ValueError("float downscale factor must be in (0.0, 1.0].")
        if downscale == 1.0:
            return tile_crop
        new_w = max(1, int(round(w * downscale)))
        new_h = max(1, int(round(h * downscale)))
    else:
        raise ValueError("downscale must be None, a pixel int, a (width, height) tuple, or a float in (0, 1].")

    if (new_w, new_h) == (w, h):
        return tile_crop

    return cv2.resize(tile_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _index_yolo_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[str, Path, Path]]:
    """Pairs images with matching YOLO .txt labels (supports flat or separate images/ & labels/ folders)[cite: 4]."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: '{images_dir}'")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: '{labels_dir}'")

    image_lookup: dict[str, Path] = {}
    txt_lookup: dict[str, Path] = {}

    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            image_lookup[p.stem] = p

    for p in sorted(labels_dir.iterdir()):
        if p.is_file() and p.suffix.lower() == ".txt" and p.name.lower() != "classes.txt":
            txt_lookup[p.stem] = p

    paired_items = [
        (base_name, img_path, txt_lookup[base_name])
        for base_name, img_path in sorted(image_lookup.items())
        if base_name in txt_lookup
    ]

    if not paired_items:
        raise FileNotFoundError(
            f"No paired image + YOLO .txt files found in '{images_dir}' and '{labels_dir}'."
        )

    return paired_items


def _collect_bbox_splits(
    src_root: Path,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[str, Path, Path]]]:
    """
    Detects dataset layout and returns {'train': [...], 'val': [...], ...} of (stem, img_path, txt_path).
    Supports:
      1. Numbered or standard split folders: train1201/, val1201/, test1201/, train/, valid/, test/[cite: 1, 3, 4]
      2. Standard YOLO split subfolders: images/{train,val,test} + labels/{train,val,test}[cite: 3]
      3. Unsplit YOLO folder: images/ + labels/ (split at source-image level before tiling)[cite: 2, 3, 4]
    """
    # 1. Check for <split>[digits] directories (e.g., train1201, val1201, test1201, train, valid, test)
    split_folders: dict[str, list[Path]] = {}
    for entry in sorted(src_root.iterdir()):
        if not entry.is_dir():
            continue
        match = re.fullmatch(r"(train|val|valid|test)\d*", entry.name.lower())
        if match:
            raw_key = match.group(1)
            canonical = "val" if raw_key == "valid" else raw_key
            split_folders.setdefault(canonical, []).append(entry)

    if split_folders:
        split_pairs: dict[str, list[tuple[str, Path, Path]]] = {}
        for split_name in ("train", "val", "test"):
            if split_name not in split_folders:
                continue
            combined: list[tuple[str, Path, Path]] = []
            for sub_path in split_folders[split_name]:
                if (sub_path / "images").is_dir() and (sub_path / "labels").is_dir():
                    combined.extend(_index_yolo_pairs(sub_path / "images", sub_path / "labels"))
                else:
                    combined.extend(_index_yolo_pairs(sub_path, sub_path))
            split_pairs[split_name] = combined
        return split_pairs

    # 2. Check for images/<split> + labels/<split>
    if (src_root / "images").is_dir() and any(
        (src_root / "images" / s).is_dir() for s in ("train", "val", "valid", "test")
    ):
        split_pairs = {}
        for split_name, aliases in (("train", ["train"]), ("val", ["val", "valid"]), ("test", ["test"])):
            for alias in aliases:
                img_dir = src_root / "images" / alias
                lbl_dir = src_root / "labels" / alias
                if img_dir.is_dir() and lbl_dir.is_dir():
                    split_pairs[split_name] = _index_yolo_pairs(img_dir, lbl_dir)
                    break
        if split_pairs:
            return split_pairs

    # 3. Unsplit flat YOLO directory (images/ + labels/)
    if (src_root / "images").is_dir() and (src_root / "labels").is_dir():
        train_ratio = 1.0 - val_ratio - test_ratio
        if train_ratio <= 0 or val_ratio <= 0 or test_ratio < 0:
            raise ValueError(
                "Invalid split ratios: require val_ratio > 0, test_ratio >= 0, and val_ratio + test_ratio < 1."
            )

        paired_items = _index_yolo_pairs(src_root / "images", src_root / "labels")
        rng = random.Random(seed)
        shuffled = list(paired_items)
        rng.shuffle(shuffled)

        total = len(shuffled)
        n_test = int(round(total * test_ratio)) if test_ratio > 0 else 0
        n_val = int(round(total * val_ratio))
        n_train = total - n_val - n_test

        if n_train <= 0 or n_val <= 0:
            raise ValueError(f"Dataset too small ({total} images) for the requested split ratios.")

        split_pairs = {
            "train": shuffled[:n_train],
            "val": shuffled[n_train : n_train + n_val],
        }
        if n_test > 0:
            split_pairs["test"] = shuffled[n_train + n_val :]
        return split_pairs

    raise ValueError(f"Unrecognized dataset layout inside {src_root}.")


def _tile_split_items(
    paired_items: list[tuple[str, Path, Path]],
    split_out_dir: Path,
    tile_n: tuple[int, ...],
    prefix: str,
    class_names: list[str],
    grayscale: bool,
    downscale: int | tuple[int, int] | float | None,
    single_class: bool,
    min_area_ratio: float,
    balance_background: bool,
    num_previews: int,
    seed: int,
    overall_pbar: tqdm | None = None,
) -> None:
    """Memory-safe two-pass tiling engine: collects crop coordinates first, then streams writes per image."""
    images_out_dir = split_out_dir / "images"
    labels_out_dir = split_out_dir / "labels"
    preview_dir = split_out_dir / "preview_boxes"

    images_out_dir.mkdir(parents=True, exist_ok=True)
    labels_out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    summary_lines: list[str] = []

    for n in tile_n:
        grid_divisions = 2 ** n
        positive_meta: list[
            tuple[str, Path, tuple[int, int, int, int], list[tuple[int, tuple[float, float, float, float]]]]
        ] = []
        background_meta: list[
            tuple[str, Path, tuple[int, int, int, int], list[tuple[int, tuple[float, float, float, float]]]]
        ] = []
        discarded_partial_tiles = 0

        # --- PASS 1: Compute tile coordinates & discard partial cuts ---
        for base_name, img_path, txt_path in tqdm(
            paired_items, desc=f"[{prefix} | n={n}] Indexing", unit="img", leave=False
        ):
            img = cv2.imread(to_win_long_path(img_path))
            if img is None:
                if overall_pbar is not None:
                    overall_pbar.update(1)
                continue

            img_h, img_w = img.shape[:2]
            del img

            tile_w = img_w // grid_divisions
            tile_h = img_h // grid_divisions

            orig_boxes = _parse_yolo_txt(txt_path, img_w, img_h, single_class=single_class)

            for row in range(grid_divisions):
                for col in range(grid_divisions):
                    tx1 = col * tile_w
                    ty1 = row * tile_h
                    tx2 = tx1 + tile_w
                    ty2 = ty1 + tile_h
                    tile_rect = (tx1, ty1, tx2, ty2)

                    kept_boxes = []
                    has_partial_cut_box = False

                    for cls_id, bxmin, bymin, bxmax, bymax in orig_boxes:
                        orig_area = (bxmax - bxmin) * (bymax - bymin)
                        inter = _compute_intersection(tile_rect, (bxmin, bymin, bxmax, bymax))
                        if inter is not None:
                            inter_area = (inter[2] - inter[0]) * (inter[3] - inter[1])
                            if (inter_area / orig_area) > min_area_ratio:
                                local_box = (
                                    inter[0] - tx1,
                                    inter[1] - ty1,
                                    inter[2] - tx1,
                                    inter[3] - ty1,
                                )
                                kept_boxes.append((cls_id, local_box))
                            else:
                                has_partial_cut_box = True

                    tile_name = f"{prefix}_n{n}_{base_name}_r{row}_c{col}"

                    if kept_boxes:
                        positive_meta.append((tile_name, img_path, tile_rect, kept_boxes))
                    elif has_partial_cut_box:
                        discarded_partial_tiles += 1
                    else:
                        background_meta.append((tile_name, img_path, tile_rect, []))

            if overall_pbar is not None:
                overall_pbar.update(1)

        # Balance background tiles against insect count 
        total_insects = sum(len(boxes) for _, _, _, boxes in positive_meta)
        if balance_background and len(background_meta) > total_insects:
            rng.shuffle(background_meta)
            background_meta = background_meta[:total_insects]

        # Group selected tiles by source image path so each image is loaded once
        tiles_by_image: dict[Path, list[tuple[str, tuple[int, int, int, int], list]]] = defaultdict(list)
        for tile_name, img_path, tile_rect, boxes in positive_meta + background_meta:
            tiles_by_image[img_path].append((tile_name, tile_rect, boxes))

        # --- PASS 2: Stream crops to disk image-by-image ---
        previews_saved = 0
        total_selected = len(positive_meta) + len(background_meta)

        with tqdm(total=total_selected, desc=f"[{prefix} | n={n}] Saving", unit="tile", leave=False) as save_pbar:
            for img_path, tile_specs in tiles_by_image.items():
                img = cv2.imread(to_win_long_path(img_path))
                if img is None:
                    save_pbar.update(len(tile_specs))
                    continue

                if grayscale:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                for tile_name, (tx1, ty1, tx2, ty2), boxes in tile_specs:
                    tile_crop = img[ty1:ty2, tx1:tx2]
                    orig_th, orig_tw = tile_crop.shape[:2]

                    norm_boxes = [
                        (cls_id, _convert_box(orig_tw, orig_th, local_box))
                        for cls_id, local_box in boxes
                    ]

                    tile_to_save = _resize_tile(tile_crop, downscale)
                    cv2.imwrite(to_win_long_path(images_out_dir / f"{tile_name}.jpg"), tile_to_save)

                    yolo_lines = [
                        f"{cls_id} {bb[0]:.6f} {bb[1]:.6f} {bb[2]:.6f} {bb[3]:.6f}"
                        for cls_id, bb in norm_boxes
                    ]
                    (labels_out_dir / f"{tile_name}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

                    if num_previews > 0 and previews_saved < num_previews and norm_boxes:
                        preview_dir.mkdir(parents=True, exist_ok=True)
                        vis = cv2.cvtColor(tile_to_save, cv2.COLOR_GRAY2BGR) if grayscale else tile_to_save.copy()
                        vis_h, vis_w = vis.shape[:2]
                        for cls_id, (xc, yc, bw, bh) in norm_boxes:
                            x1, y1, x2, y2 = _yolo_to_pixel_box(vis_w, vis_h, xc, yc, bw, bh)
                            label_txt = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
                            cv2.putText(
                                vis,
                                label_txt,
                                (int(x1), max(int(y1) - 4, 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.35,
                                (0, 255, 0),
                                1,
                            )
                        cv2.imwrite(to_win_long_path(preview_dir / f"{tile_name}.jpg"), vis)
                        previews_saved += 1

                    save_pbar.update(1)

                del img

        mode_str = "Grayscale" if grayscale else "RGB"
        scale_str = (
            f"{downscale}x{downscale}px"
            if isinstance(downscale, int)
            else (f"downscale={downscale}" if downscale is not None else "original size")
        )
        stat_line = (
            f"[{prefix} | n={n} ({grid_divisions}x{grid_divisions}) | {mode_str} | {scale_str}] "
            f"Sources (txt: {len(paired_items)}) | "
            f"Insects Box: {total_insects} | Insect tiles: {len(positive_meta)} | Background: {len(background_meta)} | "
            f"Discarded partial: {discarded_partial_tiles} | Previews: {previews_saved}"
        )
        summary_lines.append(stat_line)
        tqdm.write(stat_line)

    if num_previews > 0 and summary_lines:
        preview_dir.mkdir(parents=True, exist_ok=True)
        info_path = preview_dir / "tiling_info.txt"
        info_path.write_text(
            f"Source images: {len(paired_items)}\n" + "\n".join(summary_lines) + "\n",
            encoding="utf-8",
        )


# ==========================================
# 5. BOUNDING BOX DATASET PREPARATION
# ==========================================
def prepare_bounding_box(
    src_dir: Path | str,
    dst_dir: Path | str,
    class_names: list[str] | None = None,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    single_class: bool = True,
    seed: int = DEFAULT_SEED,
    tile_n: int | tuple[int, ...] | None = None,
    prefix: str | None = None,
    grayscale: bool = True,
    downscale: int | tuple[int, int] | float | None = 160,
    min_area_ratio: float = 0.50,
    balance_background: bool = True,
    num_previews: int = 5,
) -> Path:
    """
    Prepares a YOLO bounding-box dataset at dst_dir and generates a 'data.yaml' config file.
    - If `tile_n` is None (default): copies/links full images and labels directly[cite: 3].
    - If `tile_n` is set (e.g. `(2, 3)`): tiles each split across 2^n grids, downscales,
      balances background tiles against total surviving insects, and saves optional preview
      images + `tiling_info.txt`[cite: 4].
    - Skips automatically if dst_dir already exists and contains a valid 'data.yaml'[cite: 3].
    """
    if class_names is None:
        class_names = ["insect"]

    src_root = Path(src_dir)
    dst_root = Path(dst_dir)
    yaml_path = dst_root / "data.yaml"

    if dst_root.exists() and yaml_path.exists():
        print(f"Bounding box dataset already exists at {dst_root}. Skipping.")
        return yaml_path

    if dst_root.exists():
        print(f"Found incomplete bounding box dataset at {dst_root}. Rebuilding...")
        shutil.rmtree(to_win_long_path(dst_root))

    if not src_root.exists():
        raise FileNotFoundError(f"Source dataset folder not found at: {src_root}")

    split_pairs = _collect_bbox_splits(
        src_root=src_root,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    dst_root.mkdir(parents=True, exist_ok=True)
    ds_prefix = prefix or dst_root.name

    # --- MODE A: TILED PREPARATION ---
    if tile_n is not None:
        tile_n_tuple = (tile_n,) if isinstance(tile_n, int) else tuple(tile_n)
        if not tile_n_tuple or any(not isinstance(n, int) or n < 1 for n in tile_n_tuple):
            raise ValueError("tile_n must be a positive integer or a tuple of positive integers (e.g., (2, 3)).")

        print(f"Preparing TILED bounding box dataset (tile_n={tile_n_tuple}) at:\n  {dst_root}")
        total_steps = sum(len(items) for items in split_pairs.values()) * len(tile_n_tuple)

        with tqdm(total=total_steps, desc=f"Overall [{ds_prefix}]", unit="img") as overall_pbar:
            for split_name, paired_items in split_pairs.items():
                overall_pbar.set_postfix_str(f"split={split_name}")
                tqdm.write(f"--- Processing split: {split_name} ({len(paired_items)} source images) ---")
                _tile_split_items(
                    paired_items=paired_items,
                    split_out_dir=dst_root / split_name,
                    tile_n=tile_n_tuple,
                    prefix=f"{ds_prefix}_{split_name}",
                    class_names=class_names,
                    grayscale=grayscale,
                    downscale=downscale,
                    single_class=single_class,
                    min_area_ratio=min_area_ratio,
                    balance_background=balance_background,
                    num_previews=num_previews,
                    seed=seed,
                    overall_pbar=overall_pbar,
                )

    # --- MODE B: FULL-IMAGE PREPARATION (NO TILING) ---
    else:
        print(f"Preparing FULL-IMAGE bounding box dataset at:\n  {dst_root}")

        def _copy_or_link_label(src_lbl: Path, dst_lbl: Path) -> None:
            if not src_lbl.exists():
                dst_lbl.write_text("", encoding="utf-8")
                return

            if single_class:
                lines = src_lbl.read_text(encoding="utf-8").splitlines()
                remapped = []
                for line in lines:
                    parts = line.strip().split()
                    if parts:
                        parts[0] = "0"
                        remapped.append(" ".join(parts))
                dst_lbl.write_text("\n".join(remapped) + ("\n" if remapped else ""), encoding="utf-8")
            else:
                _link_or_copy(src_lbl, dst_lbl)

        for target_split, paired_items in split_pairs.items():
            dst_img_dir = dst_root / target_split / "images"
            dst_lbl_dir = dst_root / target_split / "labels"
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            dst_lbl_dir.mkdir(parents=True, exist_ok=True)

            for _, img_path, txt_path in tqdm(paired_items, desc=f"BBox {target_split}", unit="img", leave=False):
                _link_or_copy(img_path, dst_img_dir / img_path.name)
                dst_lbl = dst_lbl_dir / f"{img_path.stem}.txt"
                if not dst_lbl.exists():
                    _copy_or_link_label(txt_path, dst_lbl)

            images = list(dst_img_dir.iterdir())
            labels = list(dst_lbl_dir.glob("*.txt"))
            empty_labels = sum(1 for f in labels if f.stat().st_size == 0)
            print(
                f"  [{target_split.upper()}] Images: {len(images)} | Labels: {len(labels)} | Empty (background): {empty_labels}"
            )

    data_config: dict = {
        "path": str(dst_root.resolve()),
    }
    if "train" in split_pairs:
        data_config["train"] = "train/images"
    if "val" in split_pairs:
        data_config["val"] = "val/images"
    if "test" in split_pairs:
        data_config["test"] = "test/images"
    data_config["nc"] = len(class_names)
    data_config["names"] = class_names

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_config, f, sort_keys=False)

    print(f"\nSaved dataset config to: {yaml_path}\n")
    return yaml_path


# ==========================================
# 6. EXAMPLE USAGE FOR MULTIPLE DATASETS
# ==========================================
if __name__ == "__main__":
    # --- 1. Multi-Class & Binary Classification Datasets ---
    raw_cls_dir = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\iNatmini_10perclass")
    multiclass_out = PROCESSED_BASE_DIR / "inat_cls_multiclass"
    binary_out = PROCESSED_BASE_DIR / "inat_cls_binary"

    prepare_multiclass_cls_split(
        src_dir=raw_cls_dir,
        dst_dir=multiclass_out,
        val_per_class=1,
        test_per_class=0,
    )

    prepare_binary_cls_split(
        src_dir=multiclass_out,
        dst_dir=binary_out,
        positive_keyword="_Insecta_",
        positive_label="positive",
        negative_label="negative",
    )

    raw_cls_dir = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\iNatmini")
    binary_out = PROCESSED_BASE_DIR / "inat_train_cls_binary"

    prepare_binary_train(
        src_dir=raw_cls_dir,
        dst_dir=binary_out,
        val_ratio=0.2,
        test_ratio=0.0,
        positive_keyword="_Insecta_",
        negative_keyword="_Plantae_",
        positive_label="positive",
        negative_label="negative",
    )
    
    # --- 2. Bounding Box Datasets (Optional Tiling via tile_n) ---
    bbox_datasets = [
        {
            "src": Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\AMI traps"),
            "dst": PROCESSED_BASE_DIR / "ami_trap",
            "prefix": "ami",
            "classes": ["insect"],
            "tile_n": (2, 3),  # Set to None to skip tiling and keep full-size images
            "val_ratio": 0.2,
            "test_ratio": 0.0,
        },
        {
            "src": Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\EcoStack"),
            "dst": PROCESSED_BASE_DIR / "ecostack",
            "prefix": "ecostack",
            "classes": ["insect"],
            "tile_n": (2, 3),  # Set to None to skip tiling and keep full-size images
        },
    ]

    for ds in bbox_datasets:
        prepare_bounding_box(
            src_dir=ds["src"],
            dst_dir=ds["dst"],
            class_names=ds["classes"],
            val_ratio=ds.get("val_ratio", 0.2),
            test_ratio=ds.get("test_ratio", 0.0),
            tile_n=ds.get("tile_n", None),
            prefix=ds["prefix"],
            grayscale=True,
            downscale=160,
            num_previews=5,
        )