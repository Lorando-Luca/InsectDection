import os
import glob
import random
import shutil
import cv2
import xml.etree.ElementTree as ET
from tqdm import tqdm


def convert_box(tile_w, tile_h, box):
    dw = 1.0 / tile_w
    dh = 1.0 / tile_h
    x_center = (box[0] + box[2]) / 2.0 * dw
    y_center = (box[1] + box[3]) / 2.0 * dh
    width = (box[2] - box[0]) * dw
    height = (box[3] - box[1]) * dh
    return x_center, y_center, width, height


def compute_intersection(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    if xB <= xA or yB <= yA:
        return None
    return (xA, yA, xB, yB)


def validate_dataset_paths(dataset_paths, images_subdir="Images", annotations_subdir="Annotations"):
    """Validates that every dataset path exists and contains Images and Annotations folders."""
    if isinstance(dataset_paths, (str, os.PathLike)):
        dataset_paths = [dataset_paths]

    if not dataset_paths:
        raise ValueError("dataset_paths cannot be empty.")

    for path in dataset_paths:
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Dataset directory not found: '{path}'")
        images_dir = os.path.join(path, images_subdir)
        annotations_dir = os.path.join(path, annotations_subdir)
        if not os.path.isdir(images_dir):
            raise FileNotFoundError(f"Missing '{images_subdir}' folder inside: '{path}'")
        if not os.path.isdir(annotations_dir):
            raise FileNotFoundError(f"Missing '{annotations_subdir}' folder inside: '{path}'")

    return list(dataset_paths)


def clear_and_init_output(output_dir, target_class_name="insect"):
    """Clears the output folder if it exists, recreates subfolders, and writes data.yaml."""
    if not output_dir or not str(output_dir).strip():
        raise ValueError("output_dir must be a valid non-empty path.")

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "preview_boxes"), exist_ok=True)

    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(output_dir)}\n")
        f.write("train: images\n")
        f.write("val: images\n\n")
        f.write("names:\n")
        f.write(f"  0: {target_class_name}\n")

    print(f"Cleared and initialized '{output_dir}/'.")


def convert_tiled_dataset(
    dataset_path,
    output_dir,
    tile_n=(2, 3),
    prefix="ds",
    grayscale=True,
    xml_to_class_id=None,
    target_class_name="insect",
    min_area_ratio=0.50,
    balance_background=True,
    num_previews=5,
):
    """
    Tiles a Pascal VOC dataset across one or multiple 2^n grids in a single call,
    optionally converts tiles to grayscale via cv2.cvtColor, and writes the resulting
    YOLO images, labels, and preview boxes into output_dir.
    """
    validate_dataset_paths(dataset_path)
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Output directory '{output_dir}' does not exist. Run clear_and_init_output() first.")

    tile_n_list = [tile_n] if isinstance(tile_n, int) else list(tile_n)
    if not tile_n_list or any(not isinstance(n, int) or n < 1 for n in tile_n_list):
        raise ValueError("tile_n must be a positive integer or a sequence of positive integers (e.g., (2, 3)).")

    if xml_to_class_id is None:
        xml_to_class_id = {"bee": 0, "insect": 0}

    images_dir = os.path.join(dataset_path, "Images")
    annotations_dir = os.path.join(dataset_path, "Annotations")

    # Index all images by base filename
    image_lookup = {}
    for root_dir, _, files in os.walk(images_dir):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                base = os.path.splitext(file)[0]
                image_lookup[base] = os.path.join(root_dir, file)

    xml_files = glob.glob(os.path.join(annotations_dir, "**", "*.xml"), recursive=True)

    images_out_dir = os.path.join(output_dir, "images")
    labels_out_dir = os.path.join(output_dir, "labels")
    preview_dir = os.path.join(output_dir, "preview_boxes")

    for n in tile_n_list:
        grid_divisions = 2 ** n
        positive_tiles = []
        background_tiles = []
        discarded_partial_tiles = 0

        for xml_path in tqdm(xml_files, desc=f"[{prefix} | n={n}] Tiling images", unit="img"):
            base_name = os.path.splitext(os.path.basename(xml_path))[0]
            img_path = image_lookup.get(base_name)
            if not img_path:
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue

            # Convert to grayscale using OpenCV cvtColor (Section 2.3 of Gardiner et al., 2026)
            if grayscale:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            img_h, img_w = img.shape[:2]
            tile_w = img_w // grid_divisions
            tile_h = img_h // grid_divisions

            tree = ET.parse(xml_path)
            root = tree.getroot()

            orig_boxes = []
            for obj in root.findall("object"):
                cls_name = obj.find("name").text.strip()
                if cls_name not in xml_to_class_id:
                    continue
                cls_id = xml_to_class_id[cls_name]
                xmlbox = obj.find("bndbox")
                xmin = float(xmlbox.find("xmin").text)
                ymin = float(xmlbox.find("ymin").text)
                xmax = float(xmlbox.find("xmax").text)
                ymax = float(xmlbox.find("ymax").text)
                if xmax > xmin and ymax > ymin:
                    orig_boxes.append((cls_id, xmin, ymin, xmax, ymax))

            for row in range(grid_divisions):
                for col in range(grid_divisions):
                    tx1 = col * tile_w
                    ty1 = row * tile_h
                    tx2 = tx1 + tile_w
                    ty2 = ty1 + tile_h
                    tile_rect = (tx1, ty1, tx2, ty2)

                    kept_boxes = []
                    has_partial_cut_box = False

                    for (cls_id, bxmin, bymin, bxmax, bymax) in orig_boxes:
                        orig_area = (bxmax - bxmin) * (bymax - bymin)
                        inter = compute_intersection(tile_rect, (bxmin, bymin, bxmax, bymax))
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
                        positive_tiles.append((tile_name, img[ty1:ty2, tx1:tx2], kept_boxes))
                    elif has_partial_cut_box:
                        discarded_partial_tiles += 1
                    else:
                        background_tiles.append((tile_name, img[ty1:ty2, tx1:tx2], []))

        if balance_background and len(background_tiles) > len(positive_tiles):
            random.shuffle(background_tiles)
            background_tiles = background_tiles[:len(positive_tiles)]

        previews_saved = 0
        selected_tiles = positive_tiles + background_tiles

        for tile_name, tile_crop, boxes in tqdm(selected_tiles, desc=f"[{prefix} | n={n}] Saving tiles ", unit="tile"):
            th, tw = tile_crop.shape[:2]
            cv2.imwrite(os.path.join(images_out_dir, tile_name + ".jpg"), tile_crop)

            yolo_lines = [
                f"{cls_id} {bb[0]:.6f} {bb[1]:.6f} {bb[2]:.6f} {bb[3]:.6f}"
                for cls_id, local_box in boxes
                for bb in [convert_box(tw, th, local_box)]
            ]
            with open(os.path.join(labels_out_dir, tile_name + ".txt"), "w") as f:
                f.write("\n".join(yolo_lines))

            if previews_saved < num_previews and boxes:
                # Convert grayscale back to BGR for the preview image so green bounding boxes render in color
                vis = cv2.cvtColor(tile_crop, cv2.COLOR_GRAY2BGR) if grayscale else tile_crop.copy()
                for _, (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(
                        vis,
                        target_class_name,
                        (int(x1), max(int(y1) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )
                cv2.imwrite(os.path.join(preview_dir, tile_name + ".jpg"), vis)
                previews_saved += 1

        mode_str = "Grayscale" if grayscale else "RGB"
        print(
            f"[{prefix} | n={n} ({grid_divisions}x{grid_divisions}) | {mode_str}] "
            f"Positive: {len(positive_tiles)} | Background: {len(background_tiles)} | "
            f"Discarded partial: {discarded_partial_tiles} | Previews: {previews_saved}\n"
        )


if __name__ == "__main__":
    OUTPUT_DIR = "combined_insect_dataset_tiled"

    DATASET_1 = r"C:\Users\lucal\Downloads\Training_Datasets(1)\Training_Datasets\Training_Datasets-Lambs_ear\Training_Dataset-Lambs_ear-Annotated_Images"
    DATASET_2 = r"C:\Users\lucal\Downloads\Training_Datasets(1)\Training_Datasets\Training_Datasets-Scaevola\Training_Dataset-Scaevola-Annotated_Images\Training_Dataset-Scaevola-Annotated_Images"

    # 1. Validate all dataset paths upfront before deleting or processing anything
    validate_dataset_paths([DATASET_1, DATASET_2])

    # 2. Clear output folder at the start of main
    clear_and_init_output(OUTPUT_DIR, target_class_name="insect")

    # 3. Convert both datasets across tiling 2 and tiling 3 in grayscale
    convert_tiled_dataset(DATASET_1, OUTPUT_DIR, tile_n=(2, 3), prefix="ds1", grayscale=True, num_previews=5)
    convert_tiled_dataset(DATASET_2, OUTPUT_DIR, tile_n=(2, 3), prefix="ds2", grayscale=True, num_previews=5)