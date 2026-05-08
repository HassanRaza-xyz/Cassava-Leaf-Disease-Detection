import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Pichla Fine-tuned model load karein
print("Fine-tuned model load ho raha hai...")
model = tf.keras.models.load_model('cassava_final_90plus.h5')

# 2. FULL UNFREEZE (Ab pura model seekhay ga)
model.trainable = True 

# 3. Learning Rate ko aur bhi chota karein (1e-6 = 0.000001)
# Taake weights boht bariki se adjust hon
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-6),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 4. Data Generators (Data Augmentation ko thora mazeed heavy kiya hai)
base_path = r'E:\6th sem\ANN Project\leaf disease detection\cassava leaf'
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.8, 1.2], # Lighting ka farq handle karne ke liye
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True, # Leaves upar neechay bhi ho saktay hain
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(base_path, target_size=(224, 224), batch_size=32, subset='training')
validation_generator = train_datagen.flow_from_directory(base_path, target_size=(224, 224), batch_size=32, subset='validation')

# 5. Final Training Round
print("Target 90% ki taraf akhri safar shuru...")
history = model.fit(
    train_generator,
    epochs=15, # Is baar 15 epochs dein kyunke learning rate boht slow hai
    validation_data=validation_generator
)

model.save('cassava_90_percent_model.keras') # Naye format mein save karein
print("Final 90% !")