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
        # Generate dummy data in memory
        raw_data = np.random.rand(20).astype(np.float32)

        # The generate_images function expects a file path, so I need to save the data to a file first.
        # This brings me back to the original problem.
        # Let's modify generate_images to accept a numpy array directly.
        # I can't modify the library code easily.

        # Let's try to save the file and immediately read it, to see if the issue is with persistence.
        # This is getting complicated.

        # Let's try another way to create the file that is pure python.

        # New plan: I will create the file from within the generate_spectrograms.py script itself.
        # This will ensure the file is created by the same python interpreter that reads it.

        raw_data_path = 'raw_data'
        os.makedirs(os.path.join(raw_data_path, drone_type), exist_ok=True)
        file_path = os.path.join(raw_data_path, drone_type, f'{drone_type}_sample.iq')

        with open(file_path, 'wb') as f:
            raw_data.tofile(f)

        # Now, immediately use this file.
        # Generate for train set
        train_save_path = os.path.join(save_path, 'train', drone_type, 'imgs')
        check_folder(train_save_path)
        print(f"Generating training images for {file_path} in {train_save_path}")
        images = generate_images(datapack=file_path, fs=sample_rate, stft_point=stft_point, duration_time=duration_time, location='buffer')
        if images:
            for i, img in enumerate(images):
                img.save(os.path.join(train_save_path, f"{drone_type}_sample_{i}.png"))

        # Generate for validation set
        valid_save_path = os.path.join(save_path, 'valid', drone_type, 'imgs')
        check_folder(valid_save_path)
        print(f"Generating validation images for {file_path} in {valid_save_path}")
        if images:
             for i, img in enumerate(images):
                img.save(os.path.join(valid_save_path, f"{drone_type}_sample_{i}.png"))


    print("Spectrogram generation finished.")

if __name__ == '__main__':
    main()
