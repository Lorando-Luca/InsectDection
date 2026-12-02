import random
import shutil
from collections import Counter
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent / "Processed_dataset" / "combined_cls_binary"
SEED = 42       # Fixed seed for reproducible splits
DRY_RUN = True  # Set to False to actually move files

SPLITS = ["train", "val", "test"]
CLASSES = ["negative", "positive"]
DATASETS = ["inat", "ami", "ecostack"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def is_image_file(file_path: Path) -> bool:
    return file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS


def count_datasets(title: str) -> None:
    """Print image counts per dataset across all splits and classes."""
    print(f"\n=== {title} ===")
    header = (
        f"{'Folder':<18} | {'inat':>7} | {'ami':>7} | "
        f"{'ecostack':>8} | {'other':>6} | {'Total':>7}"
    )
    print(header)
    print("-" * len(header))

    grand_totals = Counter()
    grand_total_all = 0

    for split in SPLITS:
        for cls in CLASSES:
            folder_path = BASE_DIR / split / cls
            if not folder_path.exists():
                print(f"{f'{split}/{cls}':<18} | [Folder not found]")
                continue

            counts = Counter()
            folder_total = 0

            for f in folder_path.iterdir():
                if not is_image_file(f):
                    continue
                folder_total += 1
                name_lower = f.name.lower()
                matched = next((ds for ds in DATASETS if name_lower.startswith(ds)), "other")
                counts[matched] += 1

            for k, v in counts.items():
                grand_totals[k] += v
            grand_total_all += folder_total

            print(
                f"{f'{split}/{cls}':<18} | "
                f"{counts['inat']:>7} | "
                f"{counts['ami']:>7} | "
                f"{counts['ecostack']:>8} | "
                f"{counts['other']:>6} | "
                f"{folder_total:>7}"
            )

    print("-" * len(header))
    print(
        f"{'TOTAL':<18} | "
        f"{grand_totals['inat']:>7} | "
        f"{grand_totals['ami']:>7} | "
        f"{grand_totals['ecostack']:>8} | "
        f"{grand_totals['other']:>6} | "
        f"{grand_total_all:>7}"
    )
    print("-" * len(header))


def move_files(files_to_move: list[Path], dest_dir: Path) -> None:
    """Safely move files to destination directory without overwriting."""
    for src_path in files_to_move:
        dest_path = dest_dir / src_path.name
        if dest_path.exists():
            raise FileExistsError(f"Filename collision detected: {dest_path}")
        shutil.move(str(src_path), str(dest_path))


def rebalance_scenario_a() -> None:
    """Balance val and test to 50/50 for each dataset source while keeping train intact."""
    random.seed(SEED)
    print("\n=== REBALANCING VAL & TEST (SCENARIO A) ===")

    for cls in CLASSES:
        val_dir = BASE_DIR / "val" / cls
        test_dir = BASE_DIR / "test" / cls

        if not val_dir.exists() or not test_dir.exists():
            print(f"[ERROR] Missing val or test directory for class '{cls}'")
            continue

        print(f"\nClass: {cls}")
        for ds in DATASETS:
            val_files = sorted([
                f for f in val_dir.iterdir()
                if is_image_file(f) and f.name.lower().startswith(ds)
            ])
            test_files = sorted([
                f for f in test_dir.iterdir()
                if is_image_file(f) and f.name.lower().startswith(ds)
            ])

            total_eval = len(val_files) + len(test_files)
            target_val = total_eval // 2
            target_test = total_eval - target_val

            if len(val_files) > target_val:
                num_to_move = len(val_files) - target_val
                selected = random.sample(val_files, num_to_move)
                action = "Would move" if DRY_RUN else "Moving"
                print(
                    f"  [{ds:<8}] {action} {num_to_move:>5} files: val -> test "
                    f"(final: val={target_val}, test={target_test})"
                )
                if not DRY_RUN:
                    move_files(selected, test_dir)

            elif len(test_files) > target_test:
                num_to_move = len(test_files) - target_test
                selected = random.sample(test_files, num_to_move)
                action = "Would move" if DRY_RUN else "Moving"
                print(
                    f"  [{ds:<8}] {action} {num_to_move:>5} files: test -> val "
                    f"(final: val={target_val}, test={target_test})"
                )
                if not DRY_RUN:
                    move_files(selected, val_dir)
            else:
                print(f"  [{ds:<8}] Already balanced (val={len(val_files)}, test={len(test_files)})")


def main() -> None:
    if not BASE_DIR.exists():
        print(f"[ERROR] Dataset directory not found: {BASE_DIR}")
        return

    count_datasets("COUNTS BEFORE REBALANCE")
    rebalance_scenario_a()

    if not DRY_RUN:
        count_datasets("COUNTS AFTER REBALANCE")
    else:
        print("\n[INFO] DRY_RUN is True — no files were moved.")
        print("       Change DRY_RUN = False and run again to execute.")


if __name__ == "__main__":
    main()