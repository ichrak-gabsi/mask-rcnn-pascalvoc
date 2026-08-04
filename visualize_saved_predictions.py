import argparse
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


VOC_IMAGE_DIR = (
    Path.home()
    / "grounded-sam-project"
    / "datasets"
    / "PascalVOC2012"
    / "VOCdevkit"
    / "VOC2012"
    / "JPEGImages"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize saved Mask R-CNN predictions."
    )
    parser.add_argument(
        "--image-id",
        default=None,
        help="Visualize one specific image ID. By default, the first five are used.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs_pascalvoc_val"),
        help="Directory containing saved prediction folders.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=5,
        help="Number of images to visualize when --image-id is not provided.",
    )
    return parser.parse_args()


def visualize_image(image_id, output_dir):
    image_path = VOC_IMAGE_DIR / "{}.jpg".format(image_id)
    prediction_dir = output_dir / image_id
    metadata_path = prediction_dir / "instances.json"

    if not image_path.exists():
        raise FileNotFoundError("Original image not found: {}".format(image_path))

    if not metadata_path.exists():
        raise FileNotFoundError(
            "Prediction metadata not found: {}".format(metadata_path)
        )

    image = np.asarray(Image.open(image_path).convert("RGB"))
    metadata = json.loads(metadata_path.read_text())

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)

    for instance in metadata["instances"]:
        mask_path = prediction_dir / instance["mask_filename"]
        mask = np.asarray(Image.open(mask_path)) > 0

        overlay = np.zeros(
            (mask.shape[0], mask.shape[1], 4),
            dtype=np.float32,
        )
        overlay[..., 0] = 1.0
        overlay[..., 3] = mask.astype(np.float32) * 0.30
        ax.imshow(overlay)

        x1, y1, x2, y2 = instance["bbox_xyxy"]

        rectangle = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=1.5,
            edgecolor="white",
            facecolor="none",
        )
        ax.add_patch(rectangle)

        label = "{} {:.2f}".format(
            instance["voc_class"],
            instance["score"],
        )

        ax.text(
            x1,
            max(0, y1 - 4),
            label,
            fontsize=8,
            bbox={
                "facecolor": "white",
                "alpha": 0.8,
                "pad": 1,
            },
        )

    ax.set_title(
        "{} — {} saved instances".format(
            image_id,
            metadata["num_instances"],
        )
    )
    ax.axis("off")

    output_path = output_dir / "{}_visualization.png".format(image_id)
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print("Saved visualization:", output_path)


def find_image_ids(output_dir, num_images):
    image_ids = sorted(
        path.name
        for path in output_dir.iterdir()
        if path.is_dir() and (path / "instances.json").exists()
    )

    return image_ids[:num_images]


def main():
    args = parse_args()

    if not args.output_dir.exists():
        raise FileNotFoundError(
            "Output directory not found: {}".format(args.output_dir)
        )

    if args.image_id:
        image_ids = [args.image_id]
    else:
        image_ids = find_image_ids(args.output_dir, args.num_images)

    if not image_ids:
        raise RuntimeError(
            "No saved prediction folders were found in {}".format(
                args.output_dir
            )
        )

    print("Visualizing {} image(s)...".format(len(image_ids)))

    for image_id in image_ids:
        visualize_image(image_id, args.output_dir)


if __name__ == "__main__":
    main()