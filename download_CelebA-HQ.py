import kagglehub
import os
import shutil

# Download CelebA-HQ 256x256 from Kaggle
path = kagglehub.dataset_download("badasstechie/celebahq-resized-256x256")
print("Downloaded dataset to:", path)

# Target directory
target_dir = "datasets/celeba_hq_256"
os.makedirs(target_dir, exist_ok=True)

# Copy files into target directory
for root, _, files in os.walk(path):
    for fname in files:
        src_path = os.path.join(root, fname)
        dst_path = os.path.join(target_dir, fname)
        if not os.path.exists(dst_path):  # avoid overwriting
            shutil.copy2(src_path, dst_path)

print(f"Dataset copied to: {target_dir}")
