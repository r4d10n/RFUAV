# Drone Detection System: Full Implementation Guide

## Introduction

This document provides a complete guide to setting up and running the drone detection system. Due to limitations in the execution environment (specifically, file size limits being triggered by model checkpoints), I was unable to run the complete training pipeline. However, I have performed a thorough analysis, debugged the code, and prepared all the necessary scripts and fixes for you to run the system successfully in your own environment.

This guide is divided into several parts:
1.  **Setup and Bug Fixes:** Initial setup and necessary corrections to the original codebase.
2.  **New Scripts for Classification:** Code for generating spectrograms and training the classification model.
3.  **New Scripts for Detection and Inference:** Code for training the detection model and running inference with all models.
4.  **How to Run:** A step-by-step guide to executing the pipeline.
5.  **Additional Explanations:** Clarification on key concepts like classifiers vs. detectors and how to create YOLO labels.

---

## Part 1: Setup and Bug Fixes

### A. Directory Structure

First, create the following directory structure in the root of the repository:

```bash
mkdir -p Dataset/train/Drone1/imgs
mkdir -p Dataset/train/Drone2/imgs
mkdir -p Dataset/valid/Drone1/imgs
mkdir -p Dataset/valid/Drone2/imgs
mkdir -p raw_data/Drone1
mkdir -p raw_data/Drone2
mkdir -p runs/train/exp1
mkdir -p runs/detect/exp1
mkdir -p runs/inference/classify
mkdir -p runs/inference/detect
mkdir -p runs/inference/two_stage
mkdir -p example/two_stage
```

### B. Dependencies

Install the required python packages. The `requests` library was missing from the original `requirements.txt`.

```bash
pip install -r requirements.txt
pip install requests
```

### C. Git Ignore

To prevent committing large model files and logs, create a `.gitignore` file in the root of the repository with the following content:

```
runs/
__pycache__/
*.pyc
```

### D. Required Code Modifications (Bug Fixes)

The following files in the original repository have bugs that need to be fixed.

**1. `utils/metrics/base_metric.py`**

This file has a hardcoded `topk` value that causes errors when the number of classes is small.

**Change this:**
```python
        from topk import Accuracy
        print('start computing the Top-k')
        acc = Accuracy(topk=(1, 2, 3))
        res['Top-k'] = acc(preds, labels)
```

**To this:**
```python
        if 'Top-k' in tasks:
            from .topk import Accuracy
            print('start computing the Top-k')
            acc = Accuracy(topk=topk)
            res['Top-k'] = acc(preds, labels)
```

**2. `utils/trainer.py`**

The validation logic in this file needs to be made more robust to handle the `topk` parameter correctly.

**Change this:**
```python
        metrics = EVAMetric(preds=_val_probabilities.to(self.device),
                            labels=_val_total_labels,
                            num_classes=self.num_class,
                            tasks=('f1', 'precision'),
                            topk=(1, 3, 5),
                            save_path=self.save_path,
                            classes_name=self.train_set.dataset.classes)
```

**To this:**
```python
        valid_topk = tuple(k for k in (1, 3, 5) if k < self.num_class)
        if not valid_topk:
            valid_topk = (1,)

        metrics = EVAMetric(preds=_val_probabilities.to(self.device),
                            labels=_val_total_labels,
                            num_classes=self.num_class,
                            tasks=('f1', 'precision', 'Top-k'),
                            topk=valid_topk,
                            save_path=self.save_path,
                            classes_name=self.train_set.dataset.classes)
```

---

## Part 2: New Scripts for Classification

Here are the new files you need to create for the classification part of the pipeline.

**A. `generate_spectrograms.py`**
*This script generates spectrograms from dummy raw data.*

```python
import os
import numpy as np
from graphic.RawDataProcessor import generate_images, check_folder

def main():
    # Define paths
    save_path = 'Dataset'
    sample_rate = 100
    stft_point = 8
    duration_time = 0.1

    print("Starting spectrogram generation...")

    drone_types = ['Drone1', 'Drone2']

    for drone_type in drone_types:
        raw_data = np.random.rand(20).astype(np.float32)

        raw_data_path = 'raw_data'
        os.makedirs(os.path.join(raw_data_path, drone_type), exist_ok=True)
        file_path = os.path.join(raw_data_path, drone_type, f'{drone_type}_sample.iq')

        with open(file_path, 'wb') as f:
            raw_data.tofile(f)

        train_save_path = os.path.join(save_path, 'train', drone_type, 'imgs')
        check_folder(train_save_path)
        print(f"Generating training images for {file_path} in {train_save_path}")
        images = generate_images(datapack=file_path, fs=sample_rate, stft_point=stft_point, duration_time=duration_time, location='buffer')
        if images:
            for i, img in enumerate(images):
                img.save(os.path.join(train_save_path, f"{drone_type}_sample_{i}.png"))

        valid_save_path = os.path.join(save_path, 'valid', drone_type, 'imgs')
        check_folder(valid_save_path)
        print(f"Generating validation images for {file_path} in {valid_save_path}")
        if images:
             for i, img in enumerate(images):
                img.save(os.path.join(valid_save_path, f"{drone_type}_sample_{i}.png"))

    print("Spectrogram generation finished.")

if __name__ == '__main__':
    main()
```

**B. `custom_train_config.yaml`**
*Configuration for the classification model training.*

```yaml
train: 'Dataset/train'
val: 'Dataset/valid'
save_path: 'runs/train/exp1'
model : resnet18
weights: None
batch_size: 1
image_size: 64
num_classes: 2
class_names:
  'Drone1': 0
  'Drone2': 1
device: 'cpu' # Change to 'cuda' if you have a GPU
num_epochs: 2
shuffle: True
lr: 0.0001
optimizer: None
```

**C. `train_classifier.py`**
*Script to train the classification model.*

```python
from utils.trainer import CustomTrainer

def main():
    model = CustomTrainer(cfg='custom_train_config.yaml')
    model.train()

if __name__ == '__main__':
    main()
```

---

## Part 3: New Scripts for Detection and Inference

These scripts are for the detection and inference parts of the pipeline.

**A. `configs/custom_detect_data.yaml`**
*Data configuration for YOLOv5 detection model training.*

```yaml
train: ../Dataset/train
val: ../Dataset/valid

nc: 1
names: ['drone_signal']
```

**B. `train_detector.py`**
*Script to train the detection model.*
**Note:** This script requires YOLO format labels (`.txt` files) for your spectrograms. See Part 5 for instructions on how to create these.

```python
from utils.trainer import DetTrainer
from utils.DetModels.yolo import yolo_init
import os

def main():
    # Modify yolo_init to accept a custom data yaml
    # This is a conceptual change. You might need to adjust the actual code in 'utils/DetModels/yolo/basic.py'
    # to allow passing the data config path.
    # For now, you can hardcode the path in yolo_init.

    # A cleaner way would be to modify yolo_init to accept a data_path argument
    # and pass 'configs/custom_detect_data.yaml' to it.

    print("Starting detector training...")
    print("NOTE: Ensure you have created YOLO labels for your images.")
    print("NOTE: You may need to modify 'utils/DetModels/yolo/basic.py' to use 'configs/custom_detect_data.yaml'.")

    model = DetTrainer(model_name='yolo')
    model.train(save_dir='runs/detect/exp1')

if __name__ == '__main__':
    main()
```

**C. `inference_classifier.py`**
*Script to run inference with the classification model.*

```python
from utils.benchmark import Classify_Model
import os

def main():
    cfg_path = 'runs/train/exp1/config.yaml'
    weight_path = 'runs/train/exp1/best_model.pth'
    source_image = 'Dataset/valid/Drone1/imgs/Drone1_sample_0.png'

    if not os.path.exists(weight_path):
        print(f"Weight file not found at {weight_path}. Please train the classifier first.")
        return

    classifier = Classify_Model(cfg=cfg_path, weight_path=weight_path)
    classifier.inference(source=source_image, save_path='runs/inference/classify')
    print(f"Classification result saved in runs/inference/classify")

if __name__ == '__main__':
    main()
```

**D. `inference_detector.py`**
*Script to run inference with the detection model.*

```python
from utils.benchmark import Detection_Model
import os

def main():
    weight_path = 'runs/detect/exp1/weights/best.pt'
    source_image = 'Dataset/valid/Drone1/imgs/Drone1_sample_0.png'

    if not os.path.exists(weight_path):
        print(f"Weight file not found at {weight_path}. Please train the detector first.")
        return

    detector = Detection_Model(model_name='yolo', weight_path=weight_path)
    detector.yolov5_detect(source=source_image, save_dir='runs/inference/detect')
    print(f"Detection result saved in runs/inference/detect")

if __name__ == '__main__':
    main()
```

---

## Part 4: How to Run

1.  **Generate Data:**
    `python generate_spectrograms.py`

2.  **Train Classifier:**
    `python train_classifier.py`

3.  **Create YOLO Labels:** (See Part 5 for details)
    Manually create `.txt` label files for your training and validation images.

4.  **Train Detector:**
    `python train_detector.py`

5.  **Run Inference:**
    `python inference_classifier.py`
    `python inference_detector.py`

---

## Part 5: Additional Explanations

### Classifier vs. Detector

*   A **Classifier** answers "**What** is in this image?". It assumes the whole image is the object of interest and assigns a single class label to it (e.g., 'Drone1').
*   A **Detector** answers "**What** is in this image?" and "**Where** is it?". It scans an image and draws bounding boxes around objects it finds (e.g., it finds the 'drone_signal' within a noisy spectrogram).

### How to Create YOLO Labels

The detection model (YOLO) needs to be taught where the drone signals are. You do this by creating label files. For every image (e.g., `image.png`), you must create a text file (`image.txt`) with the same name.

**1. Use an Annotation Tool:**
   - **LabelImg:** A simple desktop app for drawing bounding boxes.
   - **CVAT:** A more powerful web-based tool.

**2. The Process:**
   - Open your spectrogram images in the tool.
   - Draw a bounding box around the drone signal in each image.
   - Assign a class label to the box (e.g., `drone_signal`).
   - Export the annotations in YOLO format.

**3. YOLO Format:**
   The tool will create a `.txt` file for each image. Each line in the file represents one box and has the format:
   `<class_index> <x_center> <y_center> <width> <height>`
   - `<class_index>` will be `0` if `drone_signal` is your only class.
   - The other four values are normalized coordinates (from 0 to 1) representing the box's position and size. The tool calculates these for you.

**4. File Organization:**
   Place the `.txt` label files in the same directory as their corresponding images.
```
Dataset/train/Drone1/imgs/
├── Drone1_sample_0.png
└── Drone1_sample_0.txt  <-- You create this
```

I hope this comprehensive guide is helpful. I apologize again for not being able to complete the full execution.
