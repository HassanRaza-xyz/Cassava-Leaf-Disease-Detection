import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Define Custom CNN Architecture
def build_custom_cnn(input_shape, num_classes):
    model = models.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Fourth Convolutional Block
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Flattening and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5), # Overfitting se bachne ke liye 50% neurons drop
        layers.Dense(num_classes, activation='softmax') # Multi-class classification
    ])
    
    return model

# Model Parameters
input_shape = (224, 224, 3)
num_classes = 5 # Aapke 5 folders hain

model = build_custom_cnn(input_shape, num_classes)

# 2. Compile Model
# Accuracy 90%+ ke liye 'Adam' optimizer aur learning rate control zaroori hai
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 1. Callbacks define karein (Accuracy 90% target ke liye)
early_stop = EarlyStopping(
    monitor='val_accuracy', 
    patience=5,             # Agar 5 epochs tak accuracy na barhi to stop
    restore_best_weights=True
)

lr_reduction = ReduceLROnPlateau(
    monitor='val_accuracy', 
    patience=3, 
    factor=0.5,             # Learning rate ko half kar do agar stuck ho
    min_lr=0.00001
)

# 2. Start Training
print("Training shuru ho rahi hai... Dil thaam ke bethein!")
history = model.fit(
    train_generator,
    epochs=25,               # Hum 25 epochs rakhte hain, early stopping khud sambhaal lega
    validation_data=validation_generator,
    callbacks=[early_stop, lr_reduction]
)

# 3. Model ko save karein
model.save('cassava_custom_cnn.h5')
print("Model Save ho gaya: cassava_custom_cnn.h5")