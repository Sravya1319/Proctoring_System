import os
import fiftyone as fo
import fiftyone.zoo as foz
from fiftyone import ViewField as F

# Load or download the dataset
dataset = foz.load_zoo_dataset('open-images-v7', split='validation')

# Define your electronics categories
electronics_categories = ['Laptop', 'Mobile phone']

# Check if the detections field exists
if "detections" not in dataset.get_field_schema():
    raise ValueError("'detections' field not found in the dataset. Please check the dataset schema.")

# Count the total number of samples in the original dataset
total_images = len(dataset)
print(f"Total images in the original dataset: {total_images}")


# Filter the dataset for the specified categories
electronics_view = dataset.filter_labels("detections", F("label").is_in(electronics_categories))
filtered_images = len(electronics_view)
print(f"Total images in the filtered view: {filtered_images}")


# Calculate the percentage
percentage = (filtered_images / total_images) * 100
print(f"Filtered images are {percentage:.2f}% of the total dataset.")

# Directory where the exported dataset will be saved
export_dir = os.path.join('.', 'dataset')

# Export the dataset in YOLO format
electronics_view.export(
    export_dir=export_dir,
    dataset_type=fo.types.YOLOv5Dataset,
    label_field="detections",
    classes=electronics_categories,
)

print("Dataset exported successfully to:", export_dir)
