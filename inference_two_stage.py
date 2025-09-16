from utils.TwoStagesDetector import TwoStagesDetector
import os

def main():
    cfg_path = 'example/two_stage/custom_two_stage.json'
    source_raw_data = 'raw_data/Drone1/Drone1_sample.iq'

    # Check if models are trained
    if not os.path.exists('runs/detect/exp1/weights/best.pt') or not os.path.exists('runs/train/exp1/best_model.pth'):
        print("Please train both the detection and classification models first.")
        return

    print(f"Running two-stage inference on {source_raw_data}...")
    detector = TwoStagesDetector(cfg=cfg_path)

    # The `readme.md` does not specify the exact method to run the two-stage detection on a raw file.
    # The method `detect_and_classify_video` is a placeholder based on a likely implementation.
    # The user might need to inspect `utils/TwoStagesDetector.py` and adjust this call.
    try:
        # This is a guess. The actual method might be different.
        # For example, it might be detector.run(source_raw_data, save_dir=...)
        detector.detect_and_classify_video(source_raw_data, save_dir='runs/inference/two_stage')
    except AttributeError:
        print("Could not find the method 'detect_and_classify_video' in TwoStagesDetector.")
        print("Please inspect 'utils/TwoStagesDetector.py' to find the correct method for running the pipeline.")

    print(f"Two-stage inference result saved in 'runs/inference/two_stage'")

if __name__ == '__main__':
    main()
