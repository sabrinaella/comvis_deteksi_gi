import os
import shutil
from sklearn.model_selection import train_test_split

dataset_dir = "Dataset"
output_dir = "Dataset_split"

train_dir = os.path.join(output_dir, "train")
test_dir = os.path.join(output_dir, "test")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

classes = os.listdir(dataset_dir)

print("Classes:", classes)

for cls in classes:

    class_path = os.path.join(dataset_dir, cls)
    images = os.listdir(class_path)

    train_imgs, test_imgs = train_test_split(
        images,
        test_size=0.2,
        random_state=42
    )

    train_class_dir = os.path.join(train_dir, cls)
    test_class_dir = os.path.join(test_dir, cls)

    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(test_class_dir, exist_ok=True)

    for img in train_imgs:
        src = os.path.join(class_path, img)
        dst = os.path.join(train_class_dir, img)
        shutil.copy(src, dst)

    for img in test_imgs:
        src = os.path.join(class_path, img)
        dst = os.path.join(test_class_dir, img)
        shutil.copy(src, dst)

    print(f"{cls} → train:{len(train_imgs)} test:{len(test_imgs)}")

print("\nDataset split selesai!")