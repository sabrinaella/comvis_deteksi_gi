import os

dataset_path = "Dataset"

classes = sorted(os.listdir(dataset_path))

class_to_idx = {cls: i for i, cls in enumerate(classes)}

print(class_to_idx)