import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 1. Data Loading (Wahi Step 2 wala code)
base_path = r'E:\6th sem\ANN Project\leaf disease detection\cassava leaf'
img_size = (224, 224)
batch_size = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    base_path, target_size=img_size, batch_size=batch_size,
    class_mode='categorical', subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    base_path, target_size=img_size, batch_size=batch_size,
    class_mode='categorical', subset='validation'
)

# 2. Load Pre-trained MobileNetV2
# Hum iska 'top' (last layers) shamil nahi karenge kyunke humein 5 classes chahiye
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Base model ko freeze kar dein (taake pehle se seekhi hui cheezein kharab na hon)
base_model.trainable = False

# 3. Add Custom Layers on Top
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(), # Feature map ko vector mein badalne ke liye
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(5, activation='softmax') # Aapki 5 classes
])

# 4. Compile & Train
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks
early_stop = EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)

print("Transfer Learning shuru ho rahi hai...")
history = model.fit(
    train_generator,
    epochs=10, # MobileNet 10 epochs mein hi boht achi accuracy de dega
    validation_data=validation_generator,
    callbacks=[early_stop]
)

model.save('cassava_mobilenet_model.h5')
print("MobileNet Model Save ho gaya!")