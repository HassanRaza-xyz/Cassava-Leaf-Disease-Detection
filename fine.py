import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Load the saved model
print("Pichla model load ho raha hai...")
model = tf.keras.models.load_model('cassava_mobilenet_model.h5')

# 2. Base Model ko Unfreeze karein (Taake bariki se seekh sakay)
# MobileNetV2 is model ke andar pehli layer hai
base_model = model.layers[0]
base_model.trainable = True

# Sirf last 20-30 layers ko unfreeze rakhte hain taake training fast aur stable rahay
for layer in base_model.layers[:-30]:
    layer.trainable = False

# 3. Re-compile with a VERY LOW Learning Rate
# Accuracy 90% ke liye ye sabse important hai. 1e-5 = 0.00001
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 4. Data Generators (Wahi purana setup)
base_path = r'E:\6th sem\ANN Project\leaf disease detection\cassava leaf'
train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=30, zoom_range=0.2, horizontal_flip=True, validation_split=0.2)

train_generator = train_datagen.flow_from_directory(base_path, target_size=(224, 224), batch_size=32, class_mode='categorical', subset='training')
validation_generator = train_datagen.flow_from_directory(base_path, target_size=(224, 224), batch_size=32, class_mode='categorical', subset='validation')

# 5. Fine-Tuning Start
print("Ab asli training (Fine-tuning) shuru ho rahi hai...")
history_fine = model.fit(
    train_generator,
    epochs=10, 
    validation_data=validation_generator
)

# 6. Save Final Model
model.save('cassava_final_90plus.h5')
print(" Final Fine-tuned Model Saved")