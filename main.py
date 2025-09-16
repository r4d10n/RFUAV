import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Drone Detection System")
    parser.add_argument('action', choices=['generate_data', 'train_classifier', 'train_detector', 'inference_classifier', 'inference_detector', 'inference_two_stage'], help='Action to perform')
    args = parser.parse_args()

    if args.action == 'generate_data':
        print("Generating spectrograms...")
        os.system('python generate_spectrograms.py')
    elif args.action == 'train_classifier':
        print("Training classification model...")
        os.system('python train_classifier.py')
    elif args.action == 'train_detector':
        print("Training detection model...")
        os.system('python train_detector.py')
    elif args.action == 'inference_classifier':
        print("Running classification inference...")
        os.system('python inference_classifier.py')
    elif args.action == 'inference_detector':
        print("Running detection inference...")
        os.system('python inference_detector.py')
    elif args.action == 'inference_two_stage':
        print("Running two-stage inference...")
        os.system('python inference_two_stage.py')

if __name__ == '__main__':
    main()
