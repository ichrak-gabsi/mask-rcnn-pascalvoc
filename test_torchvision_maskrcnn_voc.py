from pathlib import Path

import torch
from PIL import Image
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

SCORE_THRESHOLD = 0.5


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_ids = [
        line.strip()
        for line in VAL_FILE.read_text().splitlines()
        if line.strip()
    ]

    image_path = IMAGE_DIR / "{}.jpg".format(image_ids[0])

    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    model = maskrcnn_resnet50_fpn(weights=weights)
    model.eval()
    model.to(device)

    image = Image.open(image_path).convert("RGB")
    image_tensor = weights.transforms()(image).to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    keep = prediction["scores"] >= SCORE_THRESHOLD

    boxes = prediction["boxes"][keep].cpu()
    labels = prediction["labels"][keep].cpu()
    scores = prediction["scores"][keep].cpu()
    masks = prediction["masks"][keep].cpu()

    categories = weights.meta["categories"]
    class_names = [categories[label.item()] for label in labels]

    print("Device:", device)
    print("Image:", image_path)
    print("Number of predictions:", len(scores))
    print("Mask shape:", tuple(masks.shape))
    print("Classes:", class_names)
    print("Scores:", scores.tolist())
    print("Boxes shape:", tuple(boxes.shape))


if __name__ == "__main__":
    main()
