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


def _center_crop_square(img):
    """Center-crops an image to a square of side min(height, width)."""
    h, w = img.shape[:2]
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return img[y1 : y1 + side, x1 : x1 + side]


def _save_cls_image(src: Path, dst: Path, grayscale: bool = True, center_crop: bool = True) -> None:
    """Saves an image for classification with optional square center-crop and grayscale conversion."""
    dst_long = to_win_long_path(dst)
    if os.path.exists(dst_long):
        return

    if not grayscale and not center_crop:
        _link_or_copy(src, dst)
        return

    img = cv2.imread(to_win_long_path(src))
    if img is None:
        return

    if center_crop:
        img = _center_crop_square(img)
    if grayscale:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    cv2.imwrite(dst_long, img)


# ==========================================
# 3. CLASSIFICATION DATASET PREPARATION
# ==========================================
def _shorten_class_name(raw_name: str, used_names: set[str]) -> str:
    """
    Shortens long iNaturalist taxonomic folder names (e.g.,
    '09998_Plantae_..._Salvinia_minima' -> '09998_Salvinia_minima')
    and guarantees uniqueness so paths stay well under Windows' 260-char MAX_PATH limit.
    """
    parts = raw_name.split("_")
    if len(parts) >= 3 and parts[0].isdigit():
        base = f"{parts[0]}_{parts[-2]}_{parts[-1]}"
    else:
        base = raw_name[:40]

    candidate = base
    suffix = 1
    while candidate in used_names:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_names.add(candidate)
    return candidate


def _process_cls_image(src: Path, grayscale: bool = True, center_crop: bool = True):
    """Loads and applies optional square center-crop and grayscale conversion in memory."""
    img = cv2.imread(to_win_long_path(src))
    if img is None:
        return None
    if center_crop:
        img = _center_crop_square(img)
    if grayscale:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def prepare_cls_datasets(
    src_dir: Path | str,
    binary_dst_dir: Path | str | None = None,
    multiclass_dst_dir: Path | str | None = None,
    max_per_class: int | None = None,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    positive_keyword: str = "_Insecta_",
    positive_label: str = "positive",
    negative_label: str = "negative",
    grayscale: bool = True,
    center_crop: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path]:
    """
    Indexes `src_dir` once and generates:
      - A balanced binary classification split at `binary_dst_dir` (if provided)
      - An optional multi-class split at `multiclass_dst_dir` with short folder names
        and a `class_mapping.yaml` lookup file (if provided)
    """
    if binary_dst_dir is None and multiclass_dst_dir is None:
        raise ValueError("At least one of `binary_dst_dir` or `multiclass_dst_dir` must be provided.")
    if max_per_class is not None and max_per_class <= 0:
        raise ValueError("`max_per_class` must be a positive integer or None.")
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("Require val_ratio >= 0, test_ratio >= 0, and val_ratio + test_ratio < 1.")

    src_root = Path(src_dir)
    if not src_root.exists():
        raise FileNotFoundError(f"Source directory not found: {src_root}")

    mc_root = Path(multiclass_dst_dir) if multiclass_dst_dir is not None else None
    bin_root = Path(binary_dst_dir) if binary_dst_dir is not None else None

    required_splits = ["train"]
    if val_ratio > 0.0:
        required_splits.append("val")
    if test_ratio > 0.0:
        required_splits.append("test")

    mc_ready = (
        mc_root is not None
        and mc_root.exists()
        and all((mc_root / s).exists() for s in required_splits)
    )
    bin_ready = (
        bin_root is not None
        and bin_root.exists()
        and all(
            (bin_root / s / positive_label).exists() and (bin_root / s / negative_label).exists()
            for s in required_splits
        )
    )

    if (mc_root is None or mc_ready) and (bin_root is None or bin_ready):
        print(f"Requested classification dataset of {src_root} already exist. Skipping.")
        out = {}
        if mc_root is not None:
            out["multiclass"] = mc_root
        if bin_root is not None:
            out["binary"] = bin_root
        return out

    save_mc = mc_root is not None and not mc_ready
    save_bin = bin_root is not None and not bin_ready

    if save_mc and mc_root.exists():
        print(f"Found incomplete multi-class split at {mc_root}. Rebuilding...")
        shutil.rmtree(to_win_long_path(mc_root))
    if save_bin and bin_root.exists():
        print(f"Found incomplete binary split at {bin_root}. Rebuilding...")
        shutil.rmtree(to_win_long_path(bin_root))

    # --- 1. SINGLE-PASS INDEXING, SHORT NAME MAPPING & RATIO SPLIT ASSIGNMENT ---
    rng = random.Random(seed)
    class_folders = sorted([d for d in src_root.iterdir() if d.is_dir()])

    used_short_names: set[str] = set()
    class_name_map: dict[str, str] = {}  # short_name -> full_raw_name
    split_records: dict[str, list[tuple[str, str, Path]]] = {s: [] for s in required_splits}

    for class_dir in tqdm(class_folders, desc="Indexing classes", unit="class"):
        images = sorted(
            [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        if not images:
            continue

        short_name = _shorten_class_name(class_dir.name, used_short_names)
        class_name_map[short_name] = class_dir.name

        rng.shuffle(images)
        if max_per_class is not None:
            images = images[:max_per_class]

        total = len(images)
        n_test = int(round(total * test_ratio)) if test_ratio > 0.0 else 0
        n_val = int(round(total * val_ratio)) if val_ratio > 0.0 else 0
        if val_ratio > 0.0 and n_val == 0 and total >= 2:
            n_val = 1
        if test_ratio > 0.0 and n_test == 0 and (total - n_val) >= 2:
            n_test = 1
        if (n_val + n_test) >= total:
            n_val = max(0, min(n_val, total - 1))
            n_test = max(0, min(n_test, total - 1 - n_val))

        val_imgs = images[:n_val]
        test_imgs = images[n_val : n_val + n_test]
        train_imgs = images[n_val + n_test :]

        split_records["train"].extend((class_dir.name, short_name, p) for p in train_imgs)
        if "val" in split_records:
            split_records["val"].extend((class_dir.name, short_name, p) for p in val_imgs)
        if "test" in split_records:
            split_records["test"].extend((class_dir.name, short_name, p) for p in test_imgs)

    if save_mc:
        os.makedirs(to_win_long_path(mc_root), exist_ok=True)
        with open(to_win_long_path(mc_root / "class_mapping.yaml"), "w", encoding="utf-8") as f:
            yaml.dump(class_name_map, f, sort_keys=True)

    # --- 2. PLAN BINARY SELECTION (IF ENABLED) ---
    binary_targets: dict[Path, Path] = {}
    if save_bin:
        for split_name in required_splits:
            pos_items: list[Path] = []
            neg_items: list[Path] = []
            for raw_cls_name, _, img_path in split_records[split_name]:
                if positive_keyword in raw_cls_name:
                    pos_items.append(img_path)
                else:
                    neg_items.append(img_path)

            min_count = min(len(pos_items), len(neg_items))
            rng.shuffle(pos_items)
            rng.shuffle(neg_items)

            for label, selected in (
                (positive_label, pos_items[:min_count]),
                (negative_label, neg_items[:min_count]),
            ):
                out_dir = bin_root / split_name / label
                os.makedirs(to_win_long_path(out_dir), exist_ok=True)
                for idx, img_path in enumerate(selected):
                    binary_targets[img_path] = out_dir / f"{idx:06d}.jpg"

            print(
                f"  [{split_name.upper()}] Binary balanced -> "
                f"{positive_label}: {min_count:,} | {negative_label}: {min_count:,}"
            )

    # --- 3. SINGLE IMAGE PROCESSING & WRITE LOOP ---
    for split_name in required_splits:
        records = split_records[split_name]
        needed_records = [
            (raw_cls, short_cls, img_path)
            for raw_cls, short_cls, img_path in records
            if save_mc or (save_bin and img_path in binary_targets)
        ]

        for idx, (_, short_cls, img_path) in enumerate(
            tqdm(needed_records, desc=f"Saving {split_name}", unit="img", leave=False)
        ):
            mc_dst = (mc_root / split_name / short_cls / f"{idx:06d}.jpg") if save_mc else None
            bin_dst = binary_targets.get(img_path) if save_bin else None

            if mc_dst is not None:
                os.makedirs(to_win_long_path(mc_dst.parent), exist_ok=True)

            if not grayscale and not center_crop:
                if mc_dst is not None:
                    _link_or_copy(img_path, mc_dst)
                if bin_dst is not None:
                    _link_or_copy(img_path, bin_dst)
                continue

            processed = _process_cls_image(img_path, grayscale=grayscale, center_crop=center_crop)
            if processed is None:
                continue

            if mc_dst is not None:
                cv2.imwrite(to_win_long_path(mc_dst), processed)
            if bin_dst is not None:
                cv2.imwrite(to_win_long_path(bin_dst), processed)

    print("Classification dataset preparation complete!\n")
    result: dict[str, Path] = {}
    if mc_root is not None:
        result["multiclass"] = mc_root
    if bin_root is not None:
        result["binary"] = bin_root
    return result


# ==========================================
# 4. TILING & GEOMETRY HELPERS
# ==========================================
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
    """Parses a YOLO .txt file. Empty file returns [] (background / no objects)."""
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


def _draw_boxes_on_image(
    img,
    boxes: list[tuple[float, float, float, float]],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
):
    """Draws bounding boxes onto a BGR color image copy."""
    if not boxes:
        return img
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(vis, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), color, thickness)
    return vis


def _save_color_full_box_previews(
    split_pairs: dict[str, list[tuple[str, Path, Path]]],
    preview_dir: Path,
    preview_count: int,
    prefix: str,
    seed: int,
) -> None:
    """
    Saves `preview_count` uncropped, full-color (RGB) images with bounding boxes drawn
    into a dedicated preview folder for visual inspection.
    """
    if preview_count <= 0:
        return

    all_items: list[tuple[str, str, Path, Path]] = []
    for split_name, items in split_pairs.items():
        for base_name, img_path, txt_path in items:
            all_items.append((split_name, base_name, img_path, txt_path))

    if not all_items:
        return

    rng = random.Random(seed)
    rng.shuffle(all_items)

    boxed_items = [
        item for item in all_items
        if item[3].exists() and len(item[3].read_text(encoding="utf-8").strip()) > 0
    ]
    empty_items = [item for item in all_items if item not in boxed_items]
    candidates = (boxed_items + empty_items)[:preview_count]

    preview_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for split_name, base_name, img_path, txt_path in candidates:
        img_color = cv2.imread(to_win_long_path(img_path), cv2.IMREAD_COLOR)
        if img_color is None:
            continue
        img_h, img_w = img_color.shape[:2]
        parsed = _parse_yolo_txt(txt_path, img_w, img_h, single_class=True)
        pixel_boxes = [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in parsed]
        vis = _draw_boxes_on_image(img_color, pixel_boxes, color=(0, 255, 0), thickness=2)
        out_name = f"{prefix}_{split_name}_{base_name}.jpg"
        cv2.imwrite(to_win_long_path(preview_dir / out_name), vis)
        saved += 1

    print(f"  [PREVIEW] Saved {saved} color, uncropped boxed images to: {preview_dir}")


def _index_yolo_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[str, Path, Path]]:
    """Pairs images with matching YOLO .txt labels (supports flat or separate images/ & labels/ folders)."""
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
    """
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


# ==========================================
# 5. BOUNDING BOX TO BINARY CLASSIFICATION
# ==========================================
def _tile_split_to_binary_cls(
    paired_items: list[tuple[str, Path, Path]],
    split_out_dir: Path,
    tile_n: tuple[int, ...],
    prefix: str,
    positive_label: str,
    negative_label: str,
    grayscale: bool,
    downscale: int | tuple[int, int] | float | None,
    min_area_ratio: float,
    balance_negative: bool,
    draw_boxes: bool,
    seed: int,
    overall_pbar: tqdm | None = None,
) -> None:
    """Tiles detection images into grayscale/clean positive and negative crops across the full split."""
    pos_out_dir = split_out_dir / positive_label
    neg_out_dir = split_out_dir / negative_label
    pos_out_dir.mkdir(parents=True, exist_ok=True)
    neg_out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    for n in tile_n:
        grid_divisions = 2 ** n
        positive_meta: list[
            tuple[str, Path, tuple[int, int, int, int], str, list[tuple[float, float, float, float]]]
        ] = []
        negative_meta: list[
            tuple[str, Path, tuple[int, int, int, int], str, list[tuple[float, float, float, float]]]
        ] = []
        discarded_partial_tiles = 0

        # --- PASS 1: Classify all tiles across all images ---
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
            orig_boxes = _parse_yolo_txt(txt_path, img_w, img_h, single_class=True)

            for row in range(grid_divisions):
                for col in range(grid_divisions):
                    tx1 = col * tile_w
                    ty1 = row * tile_h
                    tx2 = tx1 + tile_w
                    ty2 = ty1 + tile_h
                    tile_rect = (tx1, ty1, tx2, ty2)

                    kept_local_boxes: list[tuple[float, float, float, float]] = []
                    has_partial_cut_box = False

                    for _, bxmin, bymin, bxmax, bymax in orig_boxes:
                        orig_area = (bxmax - bxmin) * (bymax - bymin)
                        inter = _compute_intersection(tile_rect, (bxmin, bymin, bxmax, bymax))
                        if inter is not None:
                            inter_area = (inter[2] - inter[0]) * (inter[3] - inter[1])
                            if (inter_area / orig_area) > min_area_ratio:
                                kept_local_boxes.append((
                                    inter[0] - tx1,
                                    inter[1] - ty1,
                                    inter[2] - tx1,
                                    inter[3] - ty1,
                                ))
                            else:
                                has_partial_cut_box = True

                    tile_name = f"{prefix}_n{n}_{base_name}_r{row}_c{col}"

                    if kept_local_boxes:
                        positive_meta.append((tile_name, img_path, tile_rect, positive_label, kept_local_boxes))
                    elif has_partial_cut_box:
                        discarded_partial_tiles += 1
                    else:
                        negative_meta.append((tile_name, img_path, tile_rect, negative_label, []))

            if overall_pbar is not None:
                overall_pbar.update(1)

        # Balance positive and negative tiles strictly 1:1
        if balance_negative:
            min_count = min(len(positive_meta), len(negative_meta))
            rng.shuffle(positive_meta)
            rng.shuffle(negative_meta)
            positive_meta = positive_meta[:min_count]
            negative_meta = negative_meta[:min_count]

        tiles_by_image: dict[
            Path, list[tuple[str, tuple[int, int, int, int], str, list[tuple[float, float, float, float]]]]
        ] = defaultdict(list)
        for tile_name, img_path, tile_rect, label, local_boxes in positive_meta + negative_meta:
            tiles_by_image[img_path].append((tile_name, tile_rect, label, local_boxes))

        # --- PASS 2: Stream crops into positive/ and negative/ folders ---
        total_selected = len(positive_meta) + len(negative_meta)
        with tqdm(total=total_selected, desc=f"[{prefix} | n={n}] Saving", unit="tile", leave=False) as save_pbar:
            for img_path, tile_specs in tiles_by_image.items():
                img = cv2.imread(to_win_long_path(img_path))
                if img is None:
                    save_pbar.update(len(tile_specs))
                    continue

                if grayscale:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                for tile_name, (tx1, ty1, tx2, ty2), label, local_boxes in tile_specs:
                    tile_crop = img[ty1:ty2, tx1:tx2]
                    if draw_boxes and label == positive_label and local_boxes:
                        tile_crop = _draw_boxes_on_image(tile_crop, local_boxes)
                    tile_to_save = _resize_tile(tile_crop, downscale)
                    target_dir = pos_out_dir if label == positive_label else neg_out_dir
                    cv2.imwrite(to_win_long_path(target_dir / f"{tile_name}.jpg"), tile_to_save)
                    save_pbar.update(1)

                del img

        tqdm.write(
            f"[{prefix} | n={n} ({grid_divisions}x{grid_divisions})] "
            f"{positive_label}: {len(positive_meta)} | {negative_label}: {len(negative_meta)} | "
            f"Discarded partial: {discarded_partial_tiles}"
        )


def prepare_bbox_to_binary_cls(
    src_dir: Path | str,
    dst_dir: Path | str,
    positive_label: str = "positive",
    negative_label: str = "negative",
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = DEFAULT_SEED,
    tile_n: int | tuple[int, ...] | None = (2, 3),
    prefix: str | None = None,
    grayscale: bool = True,
    downscale: int | tuple[int, int] | float | None = None,
    min_area_ratio: float = 0.50,
    balance_negative: bool = True,
    draw_boxes: bool = False,
    preview_count: int = 10,
) -> Path:
    """
    Converts a YOLO bounding-box dataset into a YOLO binary classification dataset
    (<dst_dir>/{train,val,test}/{positive,negative}) using grayscale, unboxed crops,
    plus a small <dst_dir>/preview_box_color/ folder containing `preview_count`
    full-color, uncropped images with bounding boxes drawn.
    """
    src_root = Path(src_dir)
    dst_root = Path(dst_dir)

    if not src_root.exists():
        raise FileNotFoundError(f"Source dataset folder not found at: {src_root}")

    split_pairs = _collect_bbox_splits(
        src_root=src_root,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    expected_splits = list(split_pairs.keys())
    if dst_root.exists() and all(
        (dst_root / s / positive_label).exists() and (dst_root / s / negative_label).exists()
        for s in expected_splits
    ):
        print(f"Binary classification dataset already exists at {dst_root}. Skipping.")
        return dst_root

    if dst_root.exists():
        print(f"Found incomplete binary dataset at {dst_root}. Rebuilding...")
        shutil.rmtree(to_win_long_path(dst_root))

    dst_root.mkdir(parents=True, exist_ok=True)
    ds_prefix = prefix or dst_root.name
    rng = random.Random(seed)

    # --- 1. SAVE SMALL PREVIEW FOLDER (COLOR, UNCROPPED, WITH BOXES) ---
    _save_color_full_box_previews(
        split_pairs=split_pairs,
        preview_dir=dst_root / "preview_box_color",
        preview_count=preview_count,
        prefix=ds_prefix,
        seed=seed,
    )

    # --- 2A. TILED BINARY CLASSIFICATION (GRAYSCALE, CROPPED, NO BOXES) ---
    if tile_n is not None:
        tile_n_tuple = (tile_n,) if isinstance(tile_n, int) else tuple(tile_n)
        if not tile_n_tuple or any(not isinstance(n, int) or n < 1 for n in tile_n_tuple):
            raise ValueError("tile_n must be a positive integer or a tuple of positive integers (e.g., (2, 3)).")

        print(f"Preparing TILED binary classification dataset (tile_n={tile_n_tuple}, grayscale={grayscale}) at:\n  {dst_root}")
        total_steps = sum(len(items) for items in split_pairs.values()) * len(tile_n_tuple)

        with tqdm(total=total_steps, desc=f"Overall [{ds_prefix}]", unit="img") as overall_pbar:
            for split_name, paired_items in split_pairs.items():
                overall_pbar.set_postfix_str(f"split={split_name}")
                tqdm.write(f"--- Processing split: {split_name} ({len(paired_items)} source images) ---")
                _tile_split_to_binary_cls(
                    paired_items=paired_items,
                    split_out_dir=dst_root / split_name,
                    tile_n=tile_n_tuple,
                    prefix=f"{ds_prefix}_{split_name}",
                    positive_label=positive_label,
                    negative_label=negative_label,
                    grayscale=grayscale,
                    downscale=downscale,
                    min_area_ratio=min_area_ratio,
                    balance_negative=balance_negative,
                    draw_boxes=draw_boxes,
                    seed=seed,
                    overall_pbar=overall_pbar,
                )

    # --- 2B. FULL-IMAGE BINARY CLASSIFICATION ---
    else:
        print(f"Preparing FULL-IMAGE binary classification dataset at:\n  {dst_root}")
        for split_name, paired_items in split_pairs.items():
            pos_items: list[tuple[str, Path, Path]] = []
            neg_items: list[tuple[str, Path, Path]] = []

            for base_name, img_path, txt_path in paired_items:
                has_boxes = txt_path.exists() and len(txt_path.read_text(encoding="utf-8").strip()) > 0
                if has_boxes:
                    pos_items.append((base_name, img_path, txt_path))
                else:
                    neg_items.append((base_name, img_path, txt_path))

            if balance_negative:
                min_count = min(len(pos_items), len(neg_items))
                rng.shuffle(pos_items)
                rng.shuffle(neg_items)
                pos_items = pos_items[:min_count]
                neg_items = neg_items[:min_count]

            for label, items in ((positive_label, pos_items), (negative_label, neg_items)):
                out_dir = dst_root / split_name / label
                out_dir.mkdir(parents=True, exist_ok=True)
                for base_name, img_path, txt_path in tqdm(items, desc=f"{split_name} ({label})", unit="img", leave=False):
                    img = cv2.imread(to_win_long_path(img_path))
                    if img is None:
                        continue
                    img_h, img_w = img.shape[:2]
                    if grayscale:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    if draw_boxes and label == positive_label:
                        parsed = _parse_yolo_txt(txt_path, img_w, img_h, single_class=True)
                        pixel_boxes = [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in parsed]
                        img = _draw_boxes_on_image(img, pixel_boxes)
                    img = _resize_tile(img, downscale)
                    cv2.imwrite(to_win_long_path(out_dir / f"{ds_prefix}_{split_name}_{base_name}.jpg"), img)

            print(f"  [{split_name.upper()}] {positive_label}: {len(pos_items)} | {negative_label}: {len(neg_items)}")

    print(f"\nBinary classification dataset complete at: {dst_root}\n")
    return dst_root


# ==========================================
# 6. DATASET COMBINER
# ==========================================
def build_combined_cls_dataset(
    dataset_dirs: dict[str, Path],
    output_dir: Path = PROCESSED_BASE_DIR / "combined_cls_binary",
    class_names: tuple[str, ...] = ("positive", "negative"),
) -> Path:
    """
    Combines multiple prepared binary classification datasets (train/val/test)
    into a single YOLO classification folder using hard-links (zero extra disk usage).
    """
    if output_dir.exists() and (output_dir / "train").exists() and (output_dir / "val").exists():
        print(f"Combined binary dataset already exists at {output_dir}. Skipping.")
        return output_dir

    if output_dir.exists():
        print(f"Found incomplete combined dataset at {output_dir}. Rebuilding...")
        shutil.rmtree(to_win_long_path(output_dir))

    print(f"Building combined binary dataset from {list(dataset_dirs.keys())} at:\n  {output_dir}")
    for split_name in ("train", "val", "test"):
        for cls_name in class_names:
            target_dir = output_dir / split_name / cls_name
            total_linked = 0

            for ds_prefix, ds_root in dataset_dirs.items():
                src_cls_dir = ds_root / split_name / cls_name
                if not src_cls_dir.is_dir():
                    continue

                os.makedirs(to_win_long_path(target_dir), exist_ok=True)
                imgs = sorted(
                    p for p in src_cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
                for img_path in tqdm(
                    imgs,
                    desc=f"Linking {ds_prefix}/{split_name}/{cls_name}",
                    unit="img",
                    leave=False,
                ):
                    dst_path = target_dir / f"{ds_prefix}_{img_path.name}"
                    _link_or_copy(img_path, dst_path)
                    total_linked += 1

            if total_linked > 0:
                print(f"  [{split_name.upper()} | {cls_name}] {total_linked:,} images")

    print("Combined binary classification dataset complete!\n")
    return output_dir


# ==========================================
# 7. EXAMPLE USAGE FOR MULTIPLE DATASETS
# ==========================================
if __name__ == "__main__":
    # --- 1. iNaturalist Multi-Class & Binary Classification (Grayscale + Square Center-Crop, NO Tiling) ---
    raw_cls_dir = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\iNatmini")

    # 1A. Pretrain: 10 images per class from iNatmini (e.g., 10% val = 1 img, 90% train = 9 imgs) -> saves BOTH
    multiclass_pretrain_out = PROCESSED_BASE_DIR / "inat_pretrain_cls_multiclass"
    binary_pretrain_out = PROCESSED_BASE_DIR / "inat_pretrain_cls_binary"

    #prepare_cls_datasets(
    #    src_dir=raw_cls_dir,
    #    binary_dst_dir=binary_pretrain_out,
    #    multiclass_dst_dir=multiclass_pretrain_out,
    #    max_per_class=10,
    #    val_ratio=0.1,
    #    test_ratio=0.0,
    #    positive_keyword="_Insecta_",
    #    positive_label="positive",
    #    negative_label="negative",
    #    grayscale=True,
    #    center_crop=True,
    #)
#
    ## 1B. Full dataset: all images from iNatmini (e.g., 20% val, 80% train) -> saves ONLY binary
    #binary_out = PROCESSED_BASE_DIR / "inat_cls_binary"
#
    #prepare_cls_datasets(
    #    src_dir=raw_cls_dir,
    #    binary_dst_dir=binary_out,
    #    multiclass_dst_dir=None,
    #    max_per_class=None,
    #    val_ratio=0.2,
    #    test_ratio=0.0,
    #    positive_keyword="_Insecta_",
    #    positive_label="positive",
    #    negative_label="negative",
    #    grayscale=True,
    #    center_crop=True,
    #)

    # --- 2. AMI Traps & EcoStack -> Binary Classification (Grayscale + Grid Tiling, NO Boxes) ---
    # Preview folder (<dst>/preview_box_color): `preview_count` images in Color, Uncropped, WITH boxes
    ami_binary_out = PROCESSED_BASE_DIR / "ami_trap_cls_binary"
    ecostack_binary_out = PROCESSED_BASE_DIR / "ecostack_cls_binary"

    trap_cls_datasets = [
        #{
        #    "src": Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\AMI traps"),
        #    "dst": ami_binary_out,
        #    "prefix": "ami",
        #    "tile_n": (2, 3),
        #    "val_ratio": 0.2,
        #    "test_ratio": 0.0,
        #    "preview_count": 10,
        #},
        {
            "src": Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\EcoStack"),
            "dst": ecostack_binary_out,
            "prefix": "ecostack",
            "tile_n": (2, 3),
            "val_ratio": 0.2,
            "test_ratio": 0.0,
            "preview_count": 10,
        },
    ]

    for ds in trap_cls_datasets:
        prepare_bbox_to_binary_cls(
            src_dir=ds["src"],
            dst_dir=ds["dst"],
            positive_label="positive",
            negative_label="negative",
            val_ratio=ds.get("val_ratio", 0.2),
            test_ratio=ds.get("test_ratio", 0.0),
            tile_n=ds.get("tile_n", (2, 3)),
            prefix=ds["prefix"],
            grayscale=True,
            downscale=None,
            balance_negative=True,
            draw_boxes=False,
            preview_count=ds.get("preview_count", 10),
        )

    # --- 3. Combine AMI Traps + EcoStack + full iNatmini into one binary dataset ---
    #combined_binary_out = PROCESSED_BASE_DIR / "combined_cls_binary"
    #build_combined_cls_dataset(
    #    dataset_dirs={
    #        "ami": ami_binary_out,
    #        "ecostack": ecostack_binary_out,
    #        "inat": binary_out,
    #    },
    #    output_dir=combined_binary_out,
    #)