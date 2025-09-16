from utils.trainer import DetTrainer
import os

def main():
    # This script trains a YOLOv5 model for drone detection.
    # NOTE: This requires YOLO format labels (.txt files) for your spectrogram images.
    # You will need to generate these labels yourself using an annotation tool.
    # See SOLUTION.md for more details.

    # NOTE: The yolo_init function in utils/DetModels/yolo/basic.py might need to be
    # modified to point to 'configs/custom_detect_data.yaml' instead of the default.

    print("Starting detector training...")
    print("Ensure you have created YOLO labels for your images.")

    model = DetTrainer(model_name='yolo')
    model.train(save_dir='runs/detect/exp1')

    print("Detector training finished.")

if __name__ == '__main__':
    main()
