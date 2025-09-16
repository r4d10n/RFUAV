from utils.benchmark import Classify_Model
import os

def main():
    cfg_path = 'runs/train/exp1/config.yaml'
    weight_path = 'runs/train/exp1/best_model.pth'
    source_image = 'Dataset/valid/Drone1/imgs/Drone1_sample_0.png'

    if not os.path.exists(weight_path):
        print(f"Weight file not found at {weight_path}. Please train the classifier first.")
        return

    print(f"Running classification inference on {source_image}...")
    classifier = Classify_Model(cfg=cfg_path, weight_path=weight_path)
    classifier.inference(source=source_image, save_path='runs/inference/classify')
    print(f"Classification result saved in 'runs/inference/classify'")

if __name__ == '__main__':
    main()
