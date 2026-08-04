# Mask R-CNN Inference on Pascal VOC 2012

This repository contains a Torchvision implementation of **Mask R-CNN (ResNet-50 FPN)** for instance segmentation on the **Pascal VOC 2012 validation set**.

## Model

- **Architecture:** Mask R-CNN (ResNet-50 FPN)
- **Implementation:** Torchvision
- **Pretrained weights:** `MaskRCNN_ResNet50_FPN_Weights.COCO_V1`
- **Pretraining on:** COCO train2017

The COCO-pretrained weights are downloaded automatically by Torchvision the first time the model is loaded. No manual download is required.

---

## Environment

The implementation was tested with:

- Python 3.11.15
- PyTorch 2.9.1 + CUDA 12.8
- Torchvision 0.24.1 + CUDA 12.8

Install PyTorch:

```bash
pip install torch==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset

The code expects the standard Pascal VOC 2012 directory structure. 

The experiments were performed on the complete Pascal VOC 2012 validation split (1,449 images).

---

## Usage

Run a quick test:

```bash
python test_torchvision_maskrcnn_voc.py
```

Run inference on the full validation set:

```bash
python run_maskrcnn_voc.py --max-images 0 --output-dir outputs_pascalvoc_val
```

Visualize the first five saved predictions:

```bash
python visualize_saved_predictions.py
```

---

## Output

For each processed image, the pipeline saves:

- `instances.json` containing the predicted class, confidence score, and bounding box for each detected instance.
- One binary PNG mask for every predicted instance.
