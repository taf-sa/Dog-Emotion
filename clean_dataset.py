import os

dataset_path = "dataset"
deleted = 0

for split in ["train", "val", "test"]:
    split_path = os.path.join(dataset_path, split)
    for label in os.listdir(split_path):
        label_path = os.path.join(split_path, label)
        if not os.path.isdir(label_path):
            continue

        for filename in os.listdir(label_path):
            if filename.lower().endswith(".gif"):
                file_path = os.path.join(label_path, filename)
                print(f" Supprimé (GIF) : {file_path}")
                os.remove(file_path)
                deleted += 1

print(f"\n Suppression des GIF terminée. {deleted} fichiers supprimés.")
