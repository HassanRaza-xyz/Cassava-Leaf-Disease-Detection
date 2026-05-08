import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Path wahi jo pehle tha
base_path = r'E:\6th sem\ANN Project\leaf disease detection\cassava leaf'

# Parameters
img_size = (224, 224)
batch_size = 32

# 1. Augmentation Strategy (Accuracy 90%+ ke liye ye lazmi hai)
train_datagen = ImageDataGenerator(
    rescale=1./255,            # Pixel values ko 0-1 ke darmiyan lana
    rotation_range=40,         # Image ko rotate karna
    width_shift_range=0.2,     # Left/Right shift
    height_shift_range=0.2,    # Up/Down shift
    shear_range=0.2,           # Stretching
    zoom_range=0.2,            # Zoom in/out
    horizontal_flip=True,      # Mirror image
    fill_mode='nearest',       # Khali jagah ko fill karna
    validation_split=0.2       # 20% data validation ke liye
)

# 2. Training Data Load karein
print("Loading Training Data...")
train_generator = train_datagen.flow_from_directory(
    base_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

# 3. Validation Data Load karein
print("Loading Validation Data...")
validation_generator = train_datagen.flow_from_directory(
    base_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

print(f"Classes found: {train_generator.class_indices}")