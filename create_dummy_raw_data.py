import numpy as np
import os

def main():
    # Ensure raw_data directories exist
    os.makedirs('raw_data/Drone1', exist_ok=True)
    os.makedirs('raw_data/Drone2', exist_ok=True)

    # Create identical dummy data
    data = np.random.rand(20).astype(np.float32)

    # Define file paths
    file1 = 'raw_data/Drone1/drone1_sample.iq'
    file2 = 'raw_data/Drone2/drone2_sample.iq'

    # Write data to files, ensuring overwrite
    with open(file1, 'wb') as f:
        data.tofile(f)
    print(f"Created {file1} with size {os.path.getsize(file1)} bytes.")

    with open(file2, 'wb') as f:
        data.tofile(f)
    print(f"Created {file2} with size {os.path.getsize(file2)} bytes.")

if __name__ == '__main__':
    main()
