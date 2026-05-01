import os

# Change these paths
image_dir = "images//train"
label_dir = "labels//train"

# Loop through all image files
for img_file in os.listdir(image_dir):
    if img_file.lower().endswith(".jpg"):
        # Get base filename (without extension)
        base_name = os.path.splitext(img_file)[0]

        txt_path = os.path.join(label_dir, base_name + ".txt")
        img_path = os.path.join(image_dir, img_file)

        # If corresponding .txt does not exist, delete image
        if not os.path.exists(txt_path):
            os.remove(img_path)
            print(f"Deleted: {img_file}")

print("Cleanup completed.")
