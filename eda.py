import os
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

# Path ko update kar diya hai aapki screenshot ke mutabiq
base_path = r'E:\6th sem\ANN Project\leaf disease detection\cassava leaf'

# 1. Check Classes and Counts
classes = os.listdir(base_path)
counts = []
class_names = []

print("Scanning folders...")
for cls in classes:
    path = os.path.join(base_path, cls)
    if os.path.isdir(path):
        count = len(os.listdir(path))
        counts.append(count)
        class_names.append(cls)
        print(f"{cls}: {count} images")

# 2. Visualize Class Distribution
plt.figure(figsize=(12, 6))
sns.barplot(x=class_names, y=counts, palette='magma')
plt.title('Dataset Distribution per Category')
plt.xticks(rotation=45, ha='right')
plt.ylabel('Number of Images')
plt.show()

# 3. Show one sample from each category
plt.figure(figsize=(20, 10))
for i, cls in enumerate(class_names):
    folder_path = os.path.join(base_path, cls)
    img_name = os.listdir(folder_path)[0] # Pehli image uthao
    img_path = os.path.join(folder_path, img_name)
    
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    plt.subplot(1, len(class_names), i+1)
    plt.imshow(img)
    plt.title(cls)
    plt.axis('off')

plt.tight_layout()
plt.show()