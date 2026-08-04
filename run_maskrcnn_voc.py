from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)


VOC_ROOT = (
    Path.home()
    / "grounded-sam-project"
    / "datasets"
    / "PascalVOC2012"
    / "VOCdevkit"
    / "VOC2012"
)

VAL_FILE = VOC_ROOT / "ImageSets" / "Segmentation" / "val.txt"
IMAGE_DIR = VOC_ROOT / "JPEGImages"


# Mapping from Torchvision/COCO class names to Pascal VOC class names.
COCO_TO_VOC: Dict[str, str] = {
    "airplane": "aeroplane",
    "bicycle": "bicycle",
    "bird": "bird",
    "boat": "boat",
    "bottle": "bottle",
    "bus": "bus",
    "car": "car",
    "cat": "cat",
    "chair": "chair",
    "cow": "cow",
    "dining table": "diningtable",
    "dog": "dog",
    "horse": "horse",
    "motorcycle": "motorbike",
    "person": "person",
    "potted plant": "pottedplant",
    "sheep": "sheep",
    "couch": "sofa",
    "train": "train",
    "tv": "tvmonitor",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run COCO-pretrained Torchvision Mask R-CNN on VOC2012 val."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs_test5"),
        help="Directory in which predictions will be saved.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.5,
        help="Minimum detection confidence score.",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="Threshold used to convert mask probabilities to binary masks.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=5,
        help="Maximum number of images to process. Use 0 for all images.",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Inference device.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess images whose instances.json already exists.",
    )
    return parser.parse_args()


def load_validation_ids() -> List[str]:
    if not VAL_FILE.exists():
        raise FileNotFoundError(f"Validation list not found: {VAL_FILE}")

    return [
        line.strip()
        for line in VAL_FILE.read_text().splitlines()
        if line.strip()
    ]


def save_binary_mask(mask: np.ndarray, output_path: Path) -> None:
    mask_uint8 = (mask.astype(np.uint8) * 255)
    Image.fromarray(mask_uint8, mode="L").save(output_path)


def process_image(
    image_id: str,
    model: torch.nn.Module,
    weights: MaskRCNN_ResNet50_FPN_Weights,
    device: torch.device,
    output_root: Path,
    score_threshold: float,
    mask_threshold: float,
    categories: List[str],
    overwrite: bool,
) -> Optional[int]:
    image_path = IMAGE_DIR / f"{image_id}.jpg"
    image_output_dir = output_root / image_id
    metadata_path = image_output_dir / "instances.json"

    if metadata_path.exists() and not overwrite:
        return None

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_output_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    image_tensor = weights.transforms()(image).to(device)

    with torch.inference_mode():
        prediction = model([image_tensor])[0]

    scores = prediction["scores"].detach().cpu()
    keep_by_score = scores >= score_threshold

    boxes = prediction["boxes"].detach().cpu()[keep_by_score]
    labels = prediction["labels"].detach().cpu()[keep_by_score]
    scores = scores[keep_by_score]
    masks = prediction["masks"].detach().cpu()[keep_by_score]

    instances = []

    for index in range(len(scores)):
        coco_label_id = int(labels[index].item())
        coco_class = categories[coco_label_id]

        # Keep only classes that have a Pascal VOC equivalent.
        if coco_class not in COCO_TO_VOC:
            continue

        voc_class = COCO_TO_VOC[coco_class]
        score = float(scores[index].item())
        bbox_xyxy = [float(value) for value in boxes[index].tolist()]

        mask_probability = masks[index, 0].numpy()
        binary_mask = mask_probability >= mask_threshold

        mask_filename = f"mask_{len(instances):03d}.png"
        save_binary_mask(binary_mask, image_output_dir / mask_filename)

        instances.append(
            {
                "instance_id": len(instances),
                "voc_class": voc_class,
                "coco_class": coco_class,
                "coco_label_id": coco_label_id,
                "score": score,
                "bbox_xyxy": bbox_xyxy,
                "mask_filename": mask_filename,
                "mask_area_pixels": int(binary_mask.sum()),
            }
        )

    metadata = {
        "image_id": image_id,
        "image_path": str(image_path),
        "image_width": image.width,
        "image_height": image.height,
        "model": "torchvision_maskrcnn_resnet50_fpn",
        "weights": "MaskRCNN_ResNet50_FPN_Weights.COCO_V1",
        "training_dataset": "COCO train2017",
        "score_threshold": score_threshold,
        "mask_threshold": mask_threshold,
        "num_instances": len(instances),
        "instances": instances,
    }

    metadata_path.write_text(json.dumps(metadata, indent=2))

    return len(instances)


def main() -> None:
    args = parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")

    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    image_ids = load_validation_ids()

    if args.max_images > 0:
        image_ids = image_ids[: args.max_images]

    print(f"Device: {device}")
    print(f"Images selected: {len(image_ids)}")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Score threshold: {args.score_threshold}")
    print(f"Mask threshold: {args.mask_threshold}")

    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    categories = list(weights.meta["categories"])

    model = maskrcnn_resnet50_fpn(weights=weights)
    model.eval()
    model.to(device)

    processed = 0
    skipped = 0
    total_instances = 0

    for image_id in tqdm(image_ids, desc="Mask R-CNN inference"):
        result = process_image(
            image_id=image_id,
            model=model,
            weights=weights,
            device=device,
            output_root=args.output_dir,
            score_threshold=args.score_threshold,
            mask_threshold=args.mask_threshold,
            categories=categories,
            overwrite=args.overwrite,
        )

        if result is None:
            skipped += 1
        else:
            processed += 1
            total_instances += result

    summary = {
        "selected_images": len(image_ids),
        "processed_images": processed,
        "skipped_existing_images": skipped,
        "total_saved_instances": total_instances,
        "score_threshold": args.score_threshold,
        "mask_threshold": args.mask_threshold,
        "output_directory": str(args.output_dir.resolve()),
    }

    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print()
    print("Finished.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
