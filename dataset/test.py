from ultralytics import YOLO
import cv2
import os
from sklearn.cluster import KMeans
import numpy as np
# ----------------------------
# Load your trained segmentation model
# ----------------------------
model = YOLO("prabin/best.pt")  # Path to your best.pt file

# ----------------------------
# Load the image
# ----------------------------
image_path = fr"test_image/test7.jpg"  # Replace with your image path
image = cv2.imread(image_path)

# ----------------------------
# Perform segmentation inference
# ----------------------------
results = model.predict(
    source=image_path, # can be a file path or a numpy image
    imgsz=640,           
    save=False,           # saves output in 'runs/predict' folder
    save_txt=False,# save mask info in txt if needed
    conf = 0.2 , # confidence threshold   
)

# ----------------------------
# Display results using OpenCV
# ----------------------------
# results[0].plot() returns image with masks drawn
output_image = results[0].plot( conf = False , labels = True ,
    boxes =True  )


scaled_output = cv2.resize(
    output_image,
    None,
    fx=5,
    fy=5,
    interpolation=cv2.INTER_LINEAR
)

# ----------------------------
# Extract predicted classes
# ----------------------------
result = results[0]  
boxes = result.boxes.xyxy.cpu().numpy()
classes = result.boxes.cls.cpu().numpy().astype(int)

def sort_plate_chars(chars):
    ys = np.array([c["cy"] for c in chars])
    heights = np.array([c["box"][3] - c["box"][1] for c in chars])

    y_spread = ys.max() - ys.min()

    # ---------- SINGLE LINE ----------
    if y_spread < 0.6 * heights.mean():
        chars_sorted = sorted(chars, key=lambda c: c["cx"])
        return ["".join(c["class"] for c in chars_sorted)]

    # ---------- MULTI LINE ----------
    kmeans = KMeans(n_clusters=2, n_init=10).fit(ys.reshape(-1, 1))
    labels = kmeans.labels_

    line1, line2 = [], []
    for c, lbl in zip(chars, labels):
        (line1 if lbl == 0 else line2).append(c)

    # ensure top line first
    if np.mean([c["cy"] for c in line1]) > np.mean([c["cy"] for c in line2]):
        line1, line2 = line2, line1

    line1 = sorted(line1, key=lambda c: c["cx"])
    line2 = sorted(line2, key=lambda c: c["cx"])

    return [
        "".join(c["class"] for c in line1),
        "".join(c["class"] for c in line2),
    ]
    
    
# compute center points
chars = []
for box, cls in zip(boxes, classes):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    chars.append({
        "box": box,
        "class": model.names[cls],
        "cx": cx,
        "cy": cy
    })
    
# calling sorting function    
print(sort_plate_chars(chars))

output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# Find next available number
i = 1
while os.path.exists(os.path.join(output_dir, f"{i}.jpg")):
    i += 1

save_path = os.path.join(output_dir, f"{i}.jpg")
cv2.imwrite(save_path, scaled_output)

print(f"Saved as: {save_path}")


cv2.imshow("Segmentation Result", scaled_output)
cv2.waitKey(0)
cv2.destroyAllWindows()
