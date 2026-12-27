import os
import shutil
import random

# Source dataset directory containing class folders
SOURCE_DIR = "Dataset"

# Output directory for split dataset
OUTPUT_DIR = "split_dataset"

# Define split ratios: 70% Train, 15% Validation, 15% Test
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Validate that ratios sum to 1.0
assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-5, "Ratios must sum to 1.0"

# Get all class subdirectories
class_names = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]

print(f"Found {len(class_names)} classes in '{SOURCE_DIR}'. Starting split...\n")

for class_name in class_names:
    class_path = os.path.join(SOURCE_DIR, class_name)
    
    # Get list of all files/images in the class folder
    images = [f for f in os.listdir(class_path) if not f.startswith('.')]
    
    # Shuffle randomly for unbiased split
    random.seed(42)
    random.shuffle(images)
    
    total_count = len(images)
    train_end = int(total_count * TRAIN_RATIO)
    val_end = train_end + int(total_count * VAL_RATIO)
    
    train_files = images[:train_end]
    val_files = images[train_end:val_end]
    test_files = images[val_end:]
    
    # Destination directory paths
    train_dest = os.path.join(OUTPUT_DIR, "train", class_name)
    val_dest = os.path.join(OUTPUT_DIR, "validate", class_name)
    test_dest = os.path.join(OUTPUT_DIR, "test", class_name)
    
    # Create output directories if they don't exist
    os.makedirs(train_dest, exist_ok=True)
    os.makedirs(val_dest, exist_ok=True)
    os.makedirs(test_dest, exist_ok=True)
    
    # Copy files to respective directories
    for img in train_files:
        shutil.copy(os.path.join(class_path, img), os.path.join(train_dest, img))
        
    for img in val_files:
        shutil.copy(os.path.join(class_path, img), os.path.join(val_dest, img))
        
    for img in test_files:
        shutil.copy(os.path.join(class_path, img), os.path.join(test_dest, img))
        
    print(f"[{class_name}] Total: {total_count} | Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

print(f"\n✅ Dataset successfully split and saved in '{OUTPUT_DIR}'!")
