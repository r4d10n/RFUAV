from utils.benchmark import Detection_Model
import os

def main():
    weight_path = 'runs/detect/exp1/weights/best.pt'
    source_image = 'Dataset/valid/Drone1/imgs/Drone1_sample_0.png'

    if not os.path.exists(weight_path):
        print(f"Weight file not found at {weight_path}. Please train the detector first.")
        return

    print(f"Running detection inference on {source_image}...")
    detector = Detection_Model(model_name='yolo', weight_path=weight_path)
    detector.yolov5_detect(source=source_image, save_dir='runs/inference/detect')
    print(f"Detection result saved in 'runs/inference/detect'")

if __name__ == '__main__':
    main()
