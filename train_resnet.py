# %% Cell 1
from google.colab import files
import zipfile, os

# رفع الملف المضغوط (يفضل ترفع الداتا كـ ZIP)
uploaded = files.upload()

# فك الضغط بعد الرفع
zip_path = list(uploaded.keys())[0]
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall("dataset")

# تأكد إن الملفات اتفكّت
# !ls dataset


# %% Cell 2
import zipfile, os

# مسار الملف المضغوط بعد الرفع
zip_path = "/content/archive (1).zip"

# فك الضغط في فولدر جديد اسمه dataset
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall("/content/dataset")

# استعراض محتويات الفولدر عشان تتأكد إن الداتا موجودة
# !ls "/content/dataset"


# %% Cell 3
# !ls "/content/dataset/skin burn dataset"

# %% Cell 4
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Define the directories for the datasets
base_dir = '/content/dataset/skin burn dataset'
train_dir = os.path.join(base_dir, 'train')
valid_dir = os.path.join(base_dir, 'valid')
test_dir = os.path.join(base_dir, 'test')


# مولد بيانات التدريب مع Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# مولد بيانات الفاليديشن والتيست بدون Augmentation
test_val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical'
)

val_generator = test_val_datagen.flow_from_directory(
    valid_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical'
)

test_generator = test_val_datagen.flow_from_directory(
    test_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical'
)

# %% Cell 5
import os

print("Test folder contains:", os.listdir(test_dir))
for root, dirs, files in os.walk(test_dir):
    print(root, "->", len(files), "files")

# %% Cell 6
import os, shutil

test_dir = "/content/dataset/skin burn dataset/test"
# الفولدر الجديد اللي هيكون منظم
new_test_dir = "/content/dataset/skin burn dataset/test_split"

# إنشاء مجلدات الكلاسات (هنا مجرد مثال: غير الأسماء حسب الدرجات الفعلية)
class_names = ["mild", "moderate", "severe"]
for cls in class_names:
    os.makedirs(os.path.join(new_test_dir, cls), exist_ok=True)

# توزيع الصور عشوائيًا بالتساوي على الثلاث مجلدات (مؤقتًا لو معندكش labels جاهزة)
images = os.listdir(test_dir)
images = [img for img in images if img.lower().endswith(('.jpg','.jpeg','.png'))]

for i, img in enumerate(images):
    cls = class_names[i % 3]  # يقسم الصور بشكل دوري بين الكلاسات
    shutil.copy(os.path.join(test_dir, img), os.path.join(new_test_dir, cls, img))

print("تم تقسيم الصور إلى:")
for cls in class_names:
    print(cls, "->", len(os.listdir(os.path.join(new_test_dir, cls))), "صورة")

# %% Cell 7
train_dir = "/content/dataset/skin burn dataset/train"
valid_dir = "/content/dataset/skin burn dataset/valid"

# %% Cell 8
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# مولد بيانات التدريب مع Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# مولد بيانات الفاليديشن (بدون Augmentation)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    valid_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

# %% Cell 9
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ================== 4. بناء الموديل (ResNet50) ==================
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))

# نجمد الطبقات الأساسية
for layer in base_model.layers:
    layer.trainable = False

# إضافة الطبقات الخاصة بنا
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(3, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# ================== 5. إعداد الموديل ==================
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# ================== 6. كول باكس لزيادة الدقة ==================
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, verbose=1, min_lr=1e-6)

# ================== 7. تدريب الموديل ==================
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=30,
    callbacks=[early_stop, reduce_lr]
)

# %% Cell 10
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Define the directories for the datasets
base_dir = '/content/dataset/skin burn dataset'
train_dir = os.path.join(base_dir, 'train')
valid_dir = os.path.join(base_dir, 'valid')
test_dir = os.path.join(base_dir, 'test')

# مولد بيانات التدريب مع Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# مولد بيانات الفاليديشن (بدون Augmentation)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    valid_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

# %% Cell 11
for layer in base_model.layers[-30:]:  # فك آخر 30 طبقة من ResNet50
    layer.trainable = True

model.compile(optimizer=Adam(learning_rate=1e-5),  # Learning rate أصغر
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history_finetune = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20,
    callbacks=[early_stop, reduce_lr]
)

# %% Cell 12
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras import regularizers
from tensorflow_addons.optimizers import AdamW
from sklearn.utils import class_weight
import numpy as np

# ================== 1. Augmentation قوي ==================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    "/content/dataset/skin burn dataset/train",
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    "/content/dataset/skin burn dataset/val",
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

# ================== 2. حساب Class Weights ==================
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)

# ================== 3. بناء الموديل (ResNet50) ==================
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))

for layer in base_model.layers:
    layer.trainable = False  # في البداية نجمد كل الطبقات

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x)
x = Dropout(0.5)(x)
output = Dense(3, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# ================== 4. Compile الموديل ==================
model.compile(optimizer=AdamW(learning_rate=1e-4, weight_decay=1e-6),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# ================== 5. Callbacks ==================
early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=4, verbose=1, min_lr=1e-6)
checkpoint = ModelCheckpoint("best_model.h5", monitor='val_accuracy', save_best_only=True, mode='max')

# ================== 6. المرحلة الأولى (تدريب الطبقات المضافة فقط) ==================
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15,
    callbacks=[early_stop, reduce_lr, checkpoint],
    class_weight=class_weights
)

# ================== 7. Fine-Tuning (فتح آخر 15 طبقة من ResNet50) ==================
for layer in base_model.layers[-15:]:
    layer.trainable = True

model.compile(optimizer=AdamW(learning_rate=5e-6, weight_decay=1e-6),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history_finetune = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=30,
    callbacks=[early_stop, reduce_lr, checkpoint],
    class_weight=class_weights
)

# ================== 8. حفظ أفضل نسخة ==================
model.save("Final_ResNet50_Burn_Classification.h5")
print("تم حفظ أفضل موديل بنجاح!")

# %% Cell 13
# !pip install tensorflow-addons

# %% Cell 14
# ================== 1. استيراد المكتبات ==================
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras import regularizers
from sklearn.utils import class_weight
import numpy as np
import os

# ================== 2. تحديد المسارات ==================
train_dir = "/content/dataset/skin burn dataset/train"
valid_dir = "/content/dataset/skin burn dataset/valid"

# ================== 3. Augmentation وتحميل البيانات ==================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

valid_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

valid_generator = valid_datagen.flow_from_directory(
    valid_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

# ================== 4. حساب أوزان الكلاسات لموازنة البيانات ==================
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights))

# ================== 5. بناء النموذج ==================
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x)
x = Dropout(0.3)(x)
output = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# ================== 6. تجميع النموذج ==================
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ================== 7. Callbacks ==================
checkpoint = ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True, mode='max')
early_stop = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)

# ================== 8. التدريب ==================
history = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=30,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

# ================== 9. إعادة تدريب بعض طبقات ResNet50 (Fine-Tuning) ==================
base_model.trainable = True
for layer in base_model.layers[:-50]:  # فك آخر 50 طبقة فقط
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_finetune = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=20,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

# %% Cell 15
# Reset أي متغيرات قديمة (اختياري)
# %reset -f

# %% Cell 16
# -*- coding: utf-8 -*-
"""
تصنيف درجة الحروق باستخدام Transfer Learning مع ResNet50
"""

# استيراد المكتبات المطلوبة
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications, optimizers, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam, AdamW
import numpy as np
import os
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import shutil

# --------------------------------------------------------------------------
# 1. تعريف المسارات (استخدم المسارات اللي عندك بالفعل)
# --------------------------------------------------------------------------
base_dir = '/content/dataset/skin burn dataset'
train_dir = os.path.join(base_dir, 'train')
valid_dir = os.path.join(base_dir, 'valid')
test_dir = os.path.join(base_dir, 'test')

# التأكد من وجود المجلدات
print("التأكد من وجود المجلدات:")
print("Train exists:", os.path.exists(train_dir))
print("Valid exists:", os.path.exists(valid_dir))
print("Test exists:", os.path.exists(test_dir))

# --------------------------------------------------------------------------
# 2. تنظيف مجلد الاختبار إذا كان غير منظم
# --------------------------------------------------------------------------
# شوف إذا مجلد الاختبار فيه مجلدات فرعية ولا صور مباشرة
test_contents = os.listdir(test_dir)
has_subfolders = any(os.path.isdir(os.path.join(test_dir, item)) for item in test_contents)

if not has_subfolders:
    print("مجلد الاختبار غير منظم - جاري تنظيمه...")

    # إنشاء مجلد test منظم
    new_test_dir = "/content/dataset/skin burn dataset/test_organized"
    class_names = ["mild", "moderate", "severe"]  # غير هذه الأسماء حسب الكلاسات الفعلية

    if not os.path.exists(new_test_dir):
        os.makedirs(new_test_dir)
        for cls in class_names:
            os.makedirs(os.path.join(new_test_dir, cls), exist_ok=True)

        # توزيع الصور على المجلدات
        images = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]

        for i, img in enumerate(images):
            cls = class_names[i % len(class_names)]  # توزيع دوري
            shutil.move(os.path.join(test_dir, img), os.path.join(new_test_dir, cls, img))

        print("تم تنظيم مجلد الاختبار:")
        for cls in class_names:
            count = len(os.listdir(os.path.join(new_test_dir, cls)))
            print(f"{cls} -> {count} صورة")

        test_dir = new_test_dir
else:
    print("مجلد الاختبار منظم بالفعل")
    # تحديد أسماء الكلاسات من مجلد التدريب
    class_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    print("أسماء الكلاسات:", class_names)

# --------------------------------------------------------------------------
# 3. معلمات التدريب
# --------------------------------------------------------------------------
IMG_SIZE = (224, 224)  # حجم الصور المتوقع من قبل ResNet50
BATCH_SIZE = 32
NUM_CLASSES = len(class_names)
EPOCHS_INITIAL = 15
EPOCHS_FINE_TUNING = 10

# --------------------------------------------------------------------------
# 4. تحضير بيانات التدريب مع Data Augmentation
# --------------------------------------------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(rescale=1./255)

# إنشاء مولدات البيانات
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

validation_generator = validation_datagen.flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = validation_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# طباعة معلومات عن الكلاسات
print("فئات التدريب:", train_generator.class_indices)
print("فئات التحقق:", validation_generator.class_indices)
print("فئات الاختبار:", test_generator.class_indices)

# --------------------------------------------------------------------------
# 5. حساب أوزان الفئات لموازنة البيانات غير المتساوية
# --------------------------------------------------------------------------
class_labels = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(class_labels),
    y=class_labels
)
class_weights_dict = dict(enumerate(class_weights))

print("أوزان الفئات لموازنة البيانات:", class_weights_dict)

# --------------------------------------------------------------------------
# 6. بناء النموذج باستخدام Transfer Learning
# --------------------------------------------------------------------------
def build_model():
    # تحميل ResNet50 مسبق التدريب على ImageNet
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )

    # تجميد النموذج الأساسي
    base_model.trainable = False

    # بناء النموذج الكامل
    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = applications.resnet50.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu',
                    kernel_regularizer=regularizers.l2(0.001))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu',
                    kernel_regularizer=regularizers.l2(0.001))(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    return keras.Model(inputs, outputs), base_model

model, base_model = build_model()

# --------------------------------------------------------------------------
# 7. تجميع النموذج مع AdamW optimizer
# --------------------------------------------------------------------------
optimizer = AdamW(learning_rate=0.001, weight_decay=0.0001)

model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy',
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')]
)

model.summary()

# --------------------------------------------------------------------------
# 8. تعريف Callbacks
# --------------------------------------------------------------------------
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=4,
    min_lr=1e-7,
    verbose=1
)

checkpoint = ModelCheckpoint(
    'best_burn_classification_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# --------------------------------------------------------------------------
# 9. التدريب الأولي (مع طبقات ResNet50 مجمدة)
# --------------------------------------------------------------------------
print("بدء التدريب الأولي مع طبقات ResNet50 المجمدة...")

history_initial = model.fit(
    train_generator,
    epochs=EPOCHS_INITIAL,
    validation_data=validation_generator,
    class_weight=class_weights_dict,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

# --------------------------------------------------------------------------
# 10. التدريب الدقيق (Fine-Tuning)
# --------------------------------------------------------------------------
print("بدء التدريب الدقيق (Fine-Tuning)...")

base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=AdamW(learning_rate=0.0001, weight_decay=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

history_fine_tuning = model.fit(
    train_generator,
    epochs=EPOCHS_INITIAL + EPOCHS_FINE_TUNING,
    initial_epoch=history_initial.epoch[-1] + 1,
    validation_data=validation_generator,
    class_weight=class_weights_dict,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

# --------------------------------------------------------------------------
# 11. تقييم النموذج النهائي
# --------------------------------------------------------------------------
print("تقييم النموذج النهائي...")

best_model = keras.models.load_model('best_burn_classification_model.keras')

val_loss, val_accuracy, val_precision, val_recall = best_model.evaluate(validation_generator, verbose=0)
test_loss, test_accuracy, test_precision, test_recall = best_model.evaluate(test_generator, verbose=0)

print(f"\nنتيجة التقييم على بيانات التحقق:")
print(f"الدقة (Accuracy): {val_accuracy:.4f}")
print(f"الدقة (Precision): {val_precision:.4f}")
print(f"الاستدعاء (Recall): {val_recall:.4f}")

print(f"\nنتيجة التقييم على بيانات الاختبار:")
print(f"الدقة (Accuracy): {test_accuracy:.4f}")
print(f"الدقة (Precision): {test_precision:.4f}")
print(f"الاستدعاء (Recall): {test_recall:.4f}")

# --------------------------------------------------------------------------
# 12. حفظ النموذج النهائي
# --------------------------------------------------------------------------
best_model.save('final_burn_classification_model.keras')
print("تم حفظ النموذج النهائي")

# --------------------------------------------------------------------------
# 13. رسم بياني لأداء النموذج
# --------------------------------------------------------------------------
def plot_training_history(history_initial, history_fine_tuning):
    initial_epochs = len(history_initial.history['loss'])

    acc = history_initial.history['accuracy'] + history_fine_tuning.history['accuracy']
    val_acc = history_initial.history['val_accuracy'] + history_fine_tuning.history['val_accuracy']

    loss = history_initial.history['loss'] + history_fine_tuning.history['loss']
    val_loss = history_initial.history['val_loss'] + history_fine_tuning.history['val_loss']

    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.axvline(initial_epochs, color='gray', linestyle='--', label='Start Fine-Tuning')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.axvline(initial_epochs, color='gray', linestyle='--', label='Start Fine-Tuning')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

plot_training_history(history_initial, history_fine_tuning)

print("تم الانتهاء من التدريب بنجاح! 🎉")

# %% Cell 17
# -*- coding: utf-8 -*-
"""
كود تحسين وتصحيح لمشكلة تصنيف الحروق
"""

# --------------------------------------------------------------------------
# 1. تصحيح تسمية الكلاسات في مجلد الاختبار
# --------------------------------------------------------------------------
import os
import shutil

# المسارات
base_dir = '/content/dataset/skin burn dataset'
train_dir = os.path.join(base_dir, 'train')
valid_dir = os.path.join(base_dir, 'valid')
test_dir = os.path.join(base_dir, 'test')

# إنشاء مجلد test منظم بتسمية مطابقة للتدريب
new_test_dir = "/content/dataset/skin burn dataset/test_corrected"

# التسميات الصحيحة (مطابقة للتدريب)
correct_class_names = ["1st degree burn", "2nd degree burn", "3nd degree burn"]

if not os.path.exists(new_test_dir):
    os.makedirs(new_test_dir)
    for cls in correct_class_names:
        os.makedirs(os.path.join(new_test_dir, cls), exist_ok=True)

    print("جاري إعادة تسمية مجلد الاختبار ليتطابق مع التدريب...")

    # توزيع الصور مع التسمية الصحيحة
    test_images = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]

    # افترض أن الصور مرتبة أو يمكنك استخدام طريقة أفضل إذا لديك metadata
    images_per_class = len(test_images) // 3

    for i, img in enumerate(test_images):
        if i < images_per_class:
            cls = correct_class_names[0]  # 1st degree
        elif i < 2 * images_per_class:
            cls = correct_class_names[1]  # 2nd degree
        else:
            cls = correct_class_names[2]  # 3rd degree

        shutil.copy(os.path.join(test_dir, img), os.path.join(new_test_dir, cls, img))

    print("تم إعادة تنظيم مجلد الاختبار:")
    for cls in correct_class_names:
        count = len(os.listdir(os.path.join(new_test_dir, cls)))
        print(f"{cls} -> {count} صورة")

# تحديث المسار
test_dir = new_test_dir

# --------------------------------------------------------------------------
# 2. إعادة إنشاء مولدات البيانات بالتسميات الصحيحة
# --------------------------------------------------------------------------
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# معلمات جديدة محسنة
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Data Augmentation محسن
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.9, 1.1],  # تعديل طفيف للسطوع
    shear_range=0.1,
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(rescale=1./255)

# إنشاء مولدات البيانات
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42  # للتكرارية
)

validation_generator = validation_datagen.flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = validation_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# التأكد من تطابق التسميات
print("فئات التدريب:", train_generator.class_indices)
print("فئات التحقق:", validation_generator.class_indices)
print("فئات الاختبار:", test_generator.class_indices)

# --------------------------------------------------------------------------
# 3. إعادة حساب أوزان الفئات
# --------------------------------------------------------------------------
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

class_labels = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(class_labels),
    y=class_labels
)
class_weights_dict = dict(enumerate(class_weights))

print("أوزان الفئات الجديدة:", class_weights_dict)

# --------------------------------------------------------------------------
# 4. بناء نموذج محسن
# --------------------------------------------------------------------------
from tensorflow.keras import layers, models, applications, regularizers
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.applications import ResNet50

def build_improved_model():
    # استخدام ResNet50 مع أوزان ImageNet
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        pooling='avg'  # استخدام متوسط البولينج مباشرة
    )

    base_model.trainable = False

    # بناء نموذج أبسط وأكثر فعالية
    model = models.Sequential([
        layers.Lambda(applications.resnet50.preprocess_input,
                     input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        base_model,
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu',
                    kernel_regularizer=regularizers.l2(0.001)),
        layers.Dropout(0.3),
        layers.Dense(3, activation='softmax')
    ])

    return model, base_model

# بناء النموذج
model, base_model = build_improved_model()

# تجميع النموذج بمعدل تعلم أصغر
optimizer = AdamW(learning_rate=0.0001, weight_decay=0.0001)  # LR أصغر

model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

model.summary()

# --------------------------------------------------------------------------
# 5. تدريب مع Callbacks محسنة
# --------------------------------------------------------------------------
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Callbacks محسنة
early_stopping = EarlyStopping(
    monitor='val_accuracy',  # مراقبة الدقة بدلاً من الخسارة
    patience=10,
    restore_best_weights=True,
    verbose=1,
    mode='max'
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_accuracy',
    factor=0.5,  # تقليل أكثر تدريجياً
    patience=5,
    min_lr=1e-7,
    verbose=1,
    mode='max'
)

checkpoint = ModelCheckpoint(
    'improved_burn_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# --------------------------------------------------------------------------
# 6. التدريب الأولي
# --------------------------------------------------------------------------
print("بدء التدريب الأولي المحسن...")

history_initial = model.fit(
    train_generator,
    epochs=20,  # زيادة قليلة في ال epochs
    validation_data=validation_generator,
    class_weight=class_weights_dict,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

# --------------------------------------------------------------------------
# 7. Fine-Tuning محسن
# --------------------------------------------------------------------------
print("بدء Fine-Tuning المحسن...")

# فتح عدد أقل من الطبقات للfine-tuning
base_model.trainable = True
for layer in base_model.layers[:-30]:  # فتح 30 طبقة فقط
    layer.trainable = False

# معدل تعلم أصغر للfine-tuning
model.compile(
    optimizer=AdamW(learning_rate=0.00001, weight_decay=0.0001),  # LR أصغر بكثير
    loss='categorical_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

# متابعة التدريب
history_fine_tuning = model.fit(
    train_generator,
    epochs=30,  # epochs إضافية
    initial_epoch=len(history_initial.history['loss']),
    validation_data=validation_generator,
    class_weight=class_weights_dict,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

# --------------------------------------------------------------------------
# 8. تقييم النموذج المحسن
# --------------------------------------------------------------------------
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# تحميل أفضل نموذج
best_model = keras.models.load_model('improved_burn_model.keras')

# التنبؤ والتقييم
print("تقييم النموذج المحسن...")

# على بيانات التحقق
val_loss, val_accuracy, val_precision, val_recall = best_model.evaluate(validation_generator, verbose=0)
print(f"\nالنتائج على بيانات التحقق:")
print(f"الدقة: {val_accuracy:.4f}")
print(f"الـPrecision: {val_precision:.4f}")
print(f"الـRecall: {val_recall:.4f}")

# على بيانات الاختبار
test_loss, test_accuracy, test_precision, test_recall = best_model.evaluate(test_generator, verbose=0)
print(f"\nالنتائج على بيانات الاختبار:")
print(f"الدقة: {test_accuracy:.4f}")
print(f"الـPrecision: {test_precision:.4f}")
print(f"الـRecall: {test_recall:.4f}")

# --------------------------------------------------------------------------
# 9. تقرير classification مفصل
# --------------------------------------------------------------------------
# التنبؤ على بيانات الاختبار
y_pred = best_model.predict(test_generator)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_generator.classes

# تقرير classification
class_names = list(test_generator.class_indices.keys())
print("\n" + "="*50)
print("تقرير Classification المفصل:")
print("="*50)
print(classification_report(y_true, y_pred_classes, target_names=class_names))

# --------------------------------------------------------------------------
# 10. حفظ النموذج النهائي
# --------------------------------------------------------------------------
best_model.save('final_improved_burn_model.keras')
print("تم حفظ النموذج المحسن بنجاح!")

# --------------------------------------------------------------------------
# 11. رسم نتائج التدريب
# --------------------------------------------------------------------------
def plot_improved_results(history_initial, history_fine_tuning):
    # دمج التاريخ
    acc = history_initial.history['accuracy'] + history_fine_tuning.history['accuracy']
    val_acc = history_initial.history['val_accuracy'] + history_fine_tuning.history['val_accuracy']
    loss = history_initial.history['loss'] + history_fine_tuning.history['loss']
    val_loss = history_initial.history['val_loss'] + history_fine_tuning.history['val_loss']

    epochs = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # الرسم البياني للدقة
    ax1.plot(epochs, acc, 'b', label='Training Accuracy')
    ax1.plot(epochs, val_acc, 'r', label='Validation Accuracy')
    ax1.set_title('Training and Validation Accuracy')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    # الرسم البياني للخسارة
    ax2.plot(epochs, loss, 'b', label='Training Loss')
    ax2.plot(epochs, val_loss, 'r', label='Validation Loss')
    ax2.set_title('Training and Validation Loss')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Loss')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('improved_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_improved_results(history_initial, history_fine_tuning)

print("تم الانتهاء من التحسين بنجاح! 🎉")

# %% Cell 18
# --------------------------------------------------------------------------
# تصحيح فوري لمشكلة نسخ الصور
# --------------------------------------------------------------------------
import os
import shutil

# مسار المجلد القديم والجديد
old_test_dir = '/content/dataset/skin burn dataset/test'
new_test_dir = '/content/dataset/skin burn dataset/test_corrected'

# احذف المجلد الجديد إذا كان فارغاً
if os.path.exists(new_test_dir):
    shutil.rmtree(new_test_dir)

# أنشئ المجلد من جديد
os.makedirs(new_test_dir)
correct_classes = ["1st degree burn", "2nd degree burn", "3nd degree burn"]

for cls in correct_classes:
    os.makedirs(os.path.join(new_test_dir, cls), exist_ok=True)

# احصل على كل الصور من المجلد القديم
all_images = []
for root, dirs, files in os.walk(old_test_dir):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            all_images.append(os.path.join(root, file))

print(f"عدد الصور الموجودة: {len(all_images)}")

# نسخ الصور للمجلدات الجديدة (طريقة أفضل)
for i, img_path in enumerate(all_images):
    if i < len(all_images) // 3:
        cls = "1st degree burn"
    elif i < 2 * len(all_images) // 3:
        cls = "2nd degree burn"
    else:
        cls = "3nd degree burn"

    # نسخ الصورة مع الاحتفاظ بالاسم
    img_name = os.path.basename(img_path)
    dest_path = os.path.join(new_test_dir, cls, img_name)
    shutil.copy2(img_path, dest_path)

# التأكد من النسخ
print("بعد التصحيح:")
for cls in correct_classes:
    cls_path = os.path.join(new_test_dir, cls)
    if os.path.exists(cls_path):
        count = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg','.jpeg','.png'))])
        print(f"{cls}: {count} صورة")
    else:
        print(f"{cls}: المجلد غير موجود")

# --------------------------------------------------------------------------
# إعادة تحميل generator الاختبار فقط
# --------------------------------------------------------------------------
test_dir = new_test_dir

test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print(f"تم تحميل {test_generator.samples} صورة للاختبار")

# %% Cell 19
# --------------------------------------------------------------------------
# كود تصحيح مشكلة النسخ
# --------------------------------------------------------------------------
import os
import shutil
from google.colab import files
import matplotlib.pyplot as plt

# المسارات
old_test_dir = '/content/dataset/skin burn dataset/test'
new_test_dir = '/content/dataset/skin burn dataset/test_corrected'

# 1. شوف الهيكل الحالي للمجلد
print("هيكل مجلد الاختبار الحالي:")
for root, dirs, files in os.walk(old_test_dir):
    level = root.replace(old_test_dir, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}{os.path.basename(root)}/')
    subindent = ' ' * 2 * (level + 1)
    for file in files[:5]:  # أول 5 ملفات فقط
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            print(f'{subindent}{file}')
    if len(files) > 5:
        print(f'{subindent}... و {len(files) - 5} ملفات أخرى')

# 2. احذف المجلد الجديد إذا كان موجود
if os.path.exists(new_test_dir):
    shutil.rmtree(new_test_dir)
    print("تم حذف المجلد القديم")

# 3. أنشئ هيكل المجلد الجديد
correct_classes = ["1st degree burn", "2nd degree burn", "3nd degree burn"]
os.makedirs(new_test_dir, exist_ok=True)

for cls in correct_classes:
    os.makedirs(os.path.join(new_test_dir, cls), exist_ok=True)

# 4. جمع كل الصور من أي مكان في المجلد القديم
all_images = []
for root, dirs, files in os.walk(old_test_dir):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            all_images.append(os.path.join(root, file))

print(f"\nتم العثور على {len(all_images)} صورة في المجلد القديم")

if len(all_images) == 0:
    print("لا توجد صور! المشكلة في المسار أو الهيكل")
    # جرب مسار مختلف
    alternative_test_dir = '/content/dataset/skin burn dataset/test'
    if os.path.exists(alternative_test_dir):
        print("جرب المسار البديل...")
        all_images = []
        for root, dirs, files in os.walk(alternative_test_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    all_images.append(os.path.join(root, file))
        print(f"الصور في المسار البديل: {len(all_images)}")

# 5. نسخ الصور للمجلدات الجديدة
if len(all_images) > 0:
    print(f"جاري نسخ {len(all_images)} صورة...")

    for i, img_path in enumerate(all_images):
        # توزيع عادل على الفئات الثلاث
        if i < len(all_images) // 3:
            cls = "1st degree burn"
        elif i < 2 * len(all_images) // 3:
            cls = "2nd degree burn"
        else:
            cls = "3nd degree burn"

        # نسخ الصورة
        img_name = os.path.basename(img_path)
        dest_path = os.path.join(new_test_dir, cls, img_name)
        shutil.copy2(img_path, dest_path)

    print("تم النسخ بنجاح!")

    # التحقق من النسخ
    print("\nالتحقق من النسخ:")
    for cls in correct_classes:
        cls_path = os.path.join(new_test_dir, cls)
        images_count = len([f for f in os.listdir(cls_path)
                          if f.lower().endswith(('.jpg','.jpeg','.png'))])
        print(f"{cls}: {images_count} صورة")

        # عرض عينة من الصور
        if images_count > 0:
            sample_image = os.listdir(cls_path)[0]
            img = plt.imread(os.path.join(cls_path, sample_image))
            plt.figure(figsize=(4, 4))
            plt.imshow(img)
            plt.title(f'{cls} - Sample')
            plt.axis('off')
            plt.show()
else:
    print("لم يتم العثور على أي صور! يجب التحقق من:")
    print("1. المسار الصحيح للبيانات")
    print("2. وجود الصور بالفعل")
    print("3. صلاحيات الوصول")

# --------------------------------------------------------------------------
# إعادة تحميل generator الاختبار
# --------------------------------------------------------------------------
from tensorflow.keras.preprocessing.image import ImageDataGenerator

test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    new_test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print(f"تم تحميل {test_generator.samples} صورة للاختبار")

# %% Cell 20
# التحقق من وجود البيانات الأساسية
print("المحتوى في dataset directory:")
# !ls -la "/content/dataset/"

print("\nالمحتوى في skin burn dataset:")
# !ls -la "/content/dataset/skin burn dataset/"

print("\nالمحتوى في test folder:")
# !ls -la "/content/dataset/skin burn dataset/test/"

# إذا المجلد فاضي، جرب إعادة رفع البيانات
from google.colab import files
uploaded = files.upload()

# %% Cell 21
# -*- coding: utf-8 -*-
"""
تحميل وتجهيز Skin Burn Dataset من Kaggle مباشرة في Colab
"""

# --------------------------------------------------------------------------
# 1. تثبيت وتجهيز Kaggle API
# --------------------------------------------------------------------------
# !pip install kagglehub

import kagglehub
import os
import shutil

# --------------------------------------------------------------------------
# 2. تحميل الداتا مباشرة من Kaggle
# --------------------------------------------------------------------------
print("جاري تحميل dataset من Kaggle...")

# تحميل الداتا
path = kagglehub.dataset_download("faresabbasai2022/skin-burn-dataset")
print(f"تم التحميل إلى: {path}")

# --------------------------------------------------------------------------
# 3. نسخ الداتا إلى المسار المناسب
# --------------------------------------------------------------------------
# إنشاء مجلد dataset الرئيسي
dataset_dir = "/content/skin_burn_dataset"
if os.path.exists(dataset_dir):
    shutil.rmtree(dataset_dir)
os.makedirs(dataset_dir)

# نسخ المحتوى إلى المجلد الجديد
for item in os.listdir(path):
    src = os.path.join(path, item)
    dst = os.path.join(dataset_dir, item)
    if os.path.isdir(src):
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)

print("تم نسخ الداتا إلى المسار المنظم")

# --------------------------------------------------------------------------
# 4. التحقق من الهيكل
# --------------------------------------------------------------------------
print("\nهيكل الداتا بعد التنظيم:")
# !find "/content/skin_burn_dataset" -type d -name "*train*" -o -name "*test*" -o -name "*valid*"

# --------------------------------------------------------------------------
# 5. تحديد المسارات الصحيحة
# --------------------------------------------------------------------------
# البحث عن المجلدات تلقائياً
def find_dataset_paths(base_dir):
    paths = {}
    for root, dirs, files in os.walk(base_dir):
        if 'train' in root.lower() and any(f.lower().endswith(('.jpg','.jpeg','.png')) for f in files):
            paths['train'] = root
        elif 'test' in root.lower() and any(f.lower().endswith(('.jpg','.jpeg','.png')) for f in files):
            paths['test'] = root
        elif 'valid' in root.lower() and any(f.lower().endswith(('.jpg','.jpeg','.png')) for f in files):
            paths['valid'] = root
    return paths

dataset_paths = find_dataset_paths(dataset_dir)

# إذا مالقيناش المجلدات، نستخدم المسار المباشر
if not dataset_paths:
    dataset_paths = {
        'train': os.path.join(dataset_dir, 'train'),
        'test': os.path.join(dataset_dir, 'test'),
        'valid': os.path.join(dataset_dir, 'valid')
    }

print(f"\nالمسارات المكتشفة:")
for key, value in dataset_paths.items():
    print(f"{key}: {value}")

# --------------------------------------------------------------------------
# 6. التحقق من المحتوى
# --------------------------------------------------------------------------
print("\nالتحقق من المحتوى:")
for split_type, split_path in dataset_paths.items():
    if os.path.exists(split_path):
        images = []
        for root, dirs, files in os.walk(split_path):
            for file in files:
                if file.lower().endswith(('.jpg','.jpeg','.png')):
                    images.append(file)

        print(f"{split_type}: {len(images)} صورة")

        # عرض عينة من الهيكل
        if len(images) > 0:
            subdirs = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
            print(f"  الفئات: {subdirs[:3]}{'...' if len(subdirs) > 3 else ''}")
    else:
        print(f"{split_type}: المجلد غير موجود")

# --------------------------------------------------------------------------
# 7. إذا مازالت المشكلة، جرب المسارات البديلة
# --------------------------------------------------------------------------
# بعض الداتاسات بتكون هيكلها مختلف
alternative_paths = [
    "/content/skin_burn_dataset/skin burn dataset",
    "/content/skin_burn_dataset/Skin Burn Dataset",
    "/content/skin_burn_dataset/data",
    "/content/skin_burn_dataset/images"
]

for alt_path in alternative_paths:
    if os.path.exists(alt_path):
        print(f"\nوجدت مسار بديل: {alt_path}")
        dataset_paths = find_dataset_paths(alt_path)
        break

# --------------------------------------------------------------------------
# 8. إذا لسة مفيش داتا، نستخدم upload يدوي
# --------------------------------------------------------------------------
if sum(len([f for f in os.listdir(p) if f.lower().endswith(('.jpg','.jpeg','.png'))])
       for p in dataset_paths.values() if os.path.exists(p))) == 0:

    print("\nلم يتم العثور على بيانات، جاري الرفع اليدوي...")
    from google.colab import files
    import zipfile

    uploaded = files.upload()

    for filename in uploaded.keys():
        if filename.endswith('.zip'):
            with zipfile.ZipFile(filename, 'r') as zip_ref:
                zip_ref.extractall(dataset_dir)
            print(f"تم فك ضغط {filename}")

            # إعادة البحث عن المسارات
            dataset_paths = find_dataset_paths(dataset_dir)

# --------------------------------------------------------------------------
# 9. الطباعة النهائية للمسارات
# --------------------------------------------------------------------------
print("\n" + "="*50)
print("المسارات النهائية للتدريب:")
print("="*50)
for key, path in dataset_paths.items():
    if os.path.exists(path):
        image_count = len([f for f in os.listdir(path) if f.lower().endswith(('.jpg','.jpeg','.png'))])
        print(f"{key}: {path} ({image_count} صورة)")
    else:
        print(f"{key}: المسار غير موجود")

# --------------------------------------------------------------------------
# 10. تعيين المسارات للاستخدام في التدريب
# --------------------------------------------------------------------------
train_dir = dataset_paths.get('train', '')
valid_dir = dataset_paths.get('valid', '')
test_dir = dataset_paths.get('test', '')

print(f"\nالمسارات النهائية:")
print(f"التدريب: {train_dir}")
print(f"التحقق: {valid_dir}")
print(f"الاختبار: {test_dir}")

# %% Cell 31
# -*- coding: utf-8 -*-
"""
تحميل وتجهيز Skin Burn Dataset من Kaggle مباشرة في Colab
"""

# --------------------------------------------------------------------------
# 1. تثبيت وتجهيز Kaggle API
# --------------------------------------------------------------------------
# !pip install kagglehub

import kagglehub
import os
import shutil

# --------------------------------------------------------------------------
# 2. تحميل الداتا مباشرة من Kaggle
# --------------------------------------------------------------------------
print("جاري تحميل dataset من Kaggle...")

# تحميل الداتا
path = kagglehub.dataset_download("faresabbasai2022/skin-burn-dataset")
print(f"تم التحميل إلى: {path}")

# --------------------------------------------------------------------------
# 3. نسخ الداتا إلى المسار المناسب
# --------------------------------------------------------------------------
# إنشاء مجلد dataset الرئيسي
dataset_dir = "/content/skin_burn_dataset"
if os.path.exists(dataset_dir):
    shutil.rmtree(dataset_dir)
os.makedirs(dataset_dir)

# نسخ المحتوى إلى المجلد الجديد
for item in os.listdir(path):
    src = os.path.join(path, item)
    dst = os.path.join(dataset_dir, item)
    if os.path.isdir(src):
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)

print("تم نسخ الداتا إلى المسار المنظم")

# --------------------------------------------------------------------------
# 4. التحقق من الهيكل
# --------------------------------------------------------------------------
print("\nهيكل الداتا بعد التنظيم:")
# !find "/content/skin_burn_dataset" -type d -name "*train*" -o -name "*test*" -o -name "*valid*"

# --------------------------------------------------------------------------
# 5. تحديد المسارات الصحيحة
# --------------------------------------------------------------------------
# البحث عن المجلدات تلقائياً
def find_dataset_paths(base_dir):
    paths = {}
    for root, dirs, files in os.walk(base_dir):
        if 'train' in root.lower() and any(f.lower().endswith(('.jpg','.jpeg','.png')) for f in files):
            paths['train'] = root
        elif 'test' in root.lower() and any(f.lower().endswith(('.jpg','.jpeg','.png')) for f in files):
            paths['test'] = root
        elif 'valid' in root.lower() and any(f.lower().endswith(('.jpg','.jpeg','.png')) for f in files):
            paths['valid'] = root
    return paths

dataset_paths = find_dataset_paths(dataset_dir)

# إذا مالقيناش المجلدات، نستخدم المسار المباشر
if not dataset_paths:
    dataset_paths = {
        'train': os.path.join(dataset_dir, 'train'),
        'test': os.path.join(dataset_dir, 'test'),
        'valid': os.path.join(dataset_dir, 'valid')
    }

print(f"\nالمسارات المكتشفة:")
for key, value in dataset_paths.items():
    print(f"{key}: {value}")

# --------------------------------------------------------------------------
# 6. التحقق من المحتوى
# --------------------------------------------------------------------------
print("\nالتحقق من المحتوى:")
for split_type, split_path in dataset_paths.items():
    if os.path.exists(split_path):
        images = []
        for root, dirs, files in os.walk(split_path):
            for file in files:
                if file.lower().endswith(('.jpg','.jpeg','.png')):
                    images.append(file)

        print(f"{split_type}: {len(images)} صورة")

        # عرض عينة من الهيكل
        if len(images) > 0:
            subdirs = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
            print(f"  الفئات: {subdirs[:3]}{'...' if len(subdirs) > 3 else ''}")
    else:
        print(f"{split_type}: المجلد غير موجود")

# --------------------------------------------------------------------------
# 7. إذا مازالت المشكلة، جرب المسارات البديلة
# --------------------------------------------------------------------------
# بعض الداتاسات بتكون هيكلها مختلف
alternative_paths = [
    "/content/skin_burn_dataset/skin burn dataset",
    "/content/skin_burn_dataset/Skin Burn Dataset",
    "/content/skin_burn_dataset/data",
    "/content/skin_burn_dataset/images"
]

for alt_path in alternative_paths:
    if os.path.exists(alt_path):
        print(f"\nوجدت مسار بديل: {alt_path}")
        dataset_paths = find_dataset_paths(alt_path)
        break

# --------------------------------------------------------------------------
# 8. إذا لسة مفيش داتا، نستخدم upload يدوي
# --------------------------------------------------------------------------
# حساب عدد الصور في جميع المسارات
total_images = 0
for p in dataset_paths.values():
    if os.path.exists(p):
        images = [f for f in os.listdir(p) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        total_images += len(images)

if total_images == 0:
    print("\nلم يتم العثور على بيانات، جاري الرفع اليدوي...")
    from google.colab import files
    import zipfile

    uploaded = files.upload()

    for filename in uploaded.keys():
        if filename.endswith('.zip'):
            with zipfile.ZipFile(filename, 'r') as zip_ref:
                zip_ref.extractall(dataset_dir)
            print(f"تم فك ضغط {filename}")

            # إعادة البحث عن المسارات
            dataset_paths = find_dataset_paths(dataset_dir)

# --------------------------------------------------------------------------
# 9. الطباعة النهائية للمسارات
# --------------------------------------------------------------------------
print("\n" + "="*50)
print("المسارات النهائية للتدريب:")
print("="*50)
for key, path in dataset_paths.items():
    if os.path.exists(path):
        image_count = len([f for f in os.listdir(path) if f.lower().endswith(('.jpg','.jpeg','.png'))])
        print(f"{key}: {path} ({image_count} صورة)")
    else:
        print(f"{key}: المسار غير موجود")

# --------------------------------------------------------------------------
# 10. تعيين المسارات للاستخدام في التدريب
# --------------------------------------------------------------------------
train_dir = dataset_paths.get('train', '')
valid_dir = dataset_paths.get('valid', '')
test_dir = dataset_paths.get('test', '')

print(f"\nالمسارات النهائية:")
print(f"التدريب: {train_dir}")
print(f"التحقق: {valid_dir}")
print(f"الاختبار: {test_dir}")

# %% Cell 32
# --------------------------------------------------------------------------
# تصحيح المسارات بناءً على الهيكل الصحيح
# --------------------------------------------------------------------------
base_path = "/content/skin_burn_dataset/skin burn dataset"

# المسارات الصحيحة
train_dir = os.path.join(base_path, "train")
valid_dir = os.path.join(base_path, "valid")
test_dir = os.path.join(base_path, "test")

print("المسارات المصححة:")
print(f"التدريب: {train_dir}")
print(f"التحقق: {valid_dir}")
print(f"الاختبار: {test_dir}")

# --------------------------------------------------------------------------
# التحقق من الهيكل الصحيح
# --------------------------------------------------------------------------
print("\nالهيكل الصحيح للمجلدات:")

for folder_path, folder_name in [(train_dir, "Train"), (valid_dir, "Valid"), (test_dir, "Test")]:
    if os.path.exists(folder_path):
        print(f"\n{folder_name} Folder:")
        subfolders = [d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))]

        for subfolder in subfolders:
            subfolder_path = os.path.join(folder_path, subfolder)
            images = [f for f in os.listdir(subfolder_path) if f.lower().endswith(('.jpg','.jpeg','.png'))]
            print(f"  {subfolder}: {len(images)} صورة")
    else:
        print(f"{folder_name} folder not found!")

# --------------------------------------------------------------------------
# إنشاء مولدات البيانات بالمسارات الصحيحة
# --------------------------------------------------------------------------
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# معلمات التدريب
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.9, 1.1],
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(rescale=1./255)

# إنشاء مولدات البيانات
print("\nجاري تحميل البيانات...")

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

validation_generator = validation_datagen.flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = validation_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# عرض معلومات الكلاسات
print("\nمعلومات الكلاسات:")
print(f"فئات التدريب: {train_generator.class_indices}")
print(f"فئات التحقق: {validation_generator.class_indices}")
print(f"فئات الاختبار: {test_generator.class_indices}")

print(f"\nعدد صور التدريب: {train_generator.samples}")
print(f"عدد صور التحقق: {validation_generator.samples}")
print(f"عدد صور الاختبار: {test_generator.samples}")

# --------------------------------------------------------------------------
# حساب أوزان الفئات
# --------------------------------------------------------------------------
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

class_labels = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(class_labels),
    y=class_labels
)
class_weights_dict = dict(enumerate(class_weights))

print(f"\nأوزان الفئات: {class_weights_dict}")

# --------------------------------------------------------------------------
# الآن يمكنك تكملة بناء وتدريب النموذج
# --------------------------------------------------------------------------
print("البيانات جاهزة للتدريب! ✅")

# %% Cell 33
# --------------------------------------------------------------------------
# إعادة بناء النموذج بدون Lambda layer
# --------------------------------------------------------------------------
from tensorflow.keras import applications

def build_fixed_model():
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3),
        pooling='avg'
    )
    base_model.trainable = False

    # نموذج بدون Lambda layer
    model = models.Sequential([
        base_model,
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu',
                    kernel_regularizer=regularizers.l2(0.001)),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(3, activation='softmax')
    ])

    return model

# --------------------------------------------------------------------------
# إعادة إنشاء DataGenerators مع preprocessing
# --------------------------------------------------------------------------
fixed_train_datagen = ImageDataGenerator(
    preprocessing_function=applications.resnet50.preprocess_input,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.9, 1.1],
    fill_mode='nearest'
)

fixed_val_datagen = ImageDataGenerator(
    preprocessing_function=applications.resnet50.preprocess_input
)

fixed_test_datagen = ImageDataGenerator(
    preprocessing_function=applications.resnet50.preprocess_input
)

# إعادة إنشاء ال generators
fixed_train_gen = fixed_train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=True
)

fixed_val_gen = fixed_val_datagen.flow_from_directory(
    valid_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

fixed_test_gen = fixed_test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# --------------------------------------------------------------------------
# بناء وتدريب النموذج المعدل
# --------------------------------------------------------------------------
fixed_model = build_fixed_model()

fixed_model.compile(
    optimizer=AdamW(learning_rate=0.0001, weight_decay=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

print("بدء التدريب بالنموذج المعدل...")

# تدريب سريع علشان نتأكد إن المشكلة اتحلت
history_fixed = fixed_model.fit(
    fixed_train_gen,
    epochs=5,
    validation_data=fixed_val_gen,
    class_weight=class_weights_dict,
    verbose=1
)

# --------------------------------------------------------------------------
# حفظ النموذج الجديد
# --------------------------------------------------------------------------
fixed_model.save('fixed_burn_model.keras')
print("تم حفظ النموذج المعدل بنجاح!")

# --------------------------------------------------------------------------
# تقييم النموذج
# --------------------------------------------------------------------------
print("تقييم النموذج المعدل...")

test_loss, test_accuracy, test_precision, test_recall = fixed_model.evaluate(fixed_test_gen, verbose=0)
print(f"الاختبار - الدقة: {test_accuracy:.4f}, Precision: {test_precision:.4f}, Recall: {test_recall:.4f}")

# لو النتائج كويسة، ممكن نكمل fine-tuning
if test_accuracy > 0.6:
    print("جاري Fine-Tuning...")
    base_model = fixed_model.layers[0]
    base_model.trainable = True

    for layer in base_model.layers[:-20]:
        layer.trainable = False

    fixed_model.compile(
        optimizer=AdamW(learning_rate=0.00001, weight_decay=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )

    history_fine = fixed_model.fit(
        fixed_train_gen,
        epochs=10,
        validation_data=fixed_val_gen,
        class_weight=class_weights_dict,
        verbose=1
    )

# %% Cell 34
# -*- coding: utf-8 -*-
"""
كود اختبار شامل لنموذج تصنيف الحروق
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
import os

# --------------------------------------------------------------------------
# 1. تحميل النموذج المدرب
# --------------------------------------------------------------------------
from tensorflow.keras.models import load_model

# تحميل النموذج
model = load_model('fixed_burn_model.keras')
print("تم تحميل النموذج بنجاح!")

# --------------------------------------------------------------------------
# 2. اختبار على بيانات الاختبار
# --------------------------------------------------------------------------
print("الاختبار على بيانات الاختبار...")

# نتائج الاختبار
test_loss, test_accuracy, test_precision, test_recall = model.evaluate(fixed_test_gen, verbose=0)
print(f"النتائج النهائية على الاختبار:")
print(f"📊 الدقة (Accuracy): {test_accuracy:.4f}")
print(f"🎯 Precision: {test_precision:.4f}")
print(f"🔍 Recall: {test_recall:.4f}")

# --------------------------------------------------------------------------
# 3. تقرير classification مفصل
# --------------------------------------------------------------------------
# التنبؤ على بيانات الاختبار
y_pred = model.predict(fixed_test_gen)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = fixed_test_gen.classes

# أسماء الفئات
class_names = list(fixed_test_gen.class_indices.keys())

print("\n" + "="*60)
print("تقرير Classification المفصل:")
print("="*60)
print(classification_report(y_true, y_pred_classes, target_names=class_names))

# --------------------------------------------------------------------------
# 4. مصفوفة الارتباك (Confusion Matrix)
# --------------------------------------------------------------------------
cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('مصفوفة الارتباك (Confusion Matrix)')
plt.xlabel('التنبؤ')
plt.ylabel('الحقيقة')
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# --------------------------------------------------------------------------
# 5. اختبار على صور فردية
# --------------------------------------------------------------------------
def predict_single_image(image_path):
    """
    توقع صنف لصورة فردية
    """
    # تحميل وتجهيز الصورة
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # التنبؤ
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])

    # الحصول على اسم الفئة
    predicted_class_name = class_names[predicted_class]

    # عرض النتائج
    plt.figure(figsize=(8, 6))
    plt.imshow(img)
    plt.title(f'التنبؤ: {predicted_class_name}\nالثقة: {confidence:.2%}')
    plt.axis('off')
    plt.show()

    print(f"📷 الصورة: {os.path.basename(image_path)}")
    print(f"🎯 التنبؤ: {predicted_class_name}")
    print(f"💪 درجة الثقة: {confidence:.2%}")
    print(f"📊 توزيع الاحتمالات:")
    for i, cls in enumerate(class_names):
        print(f"   {cls}: {predictions[0][i]:.4f}")

    return predicted_class_name, confidence

# --------------------------------------------------------------------------
# 6. اختبار على عينات عشوائية من كل فئة
# --------------------------------------------------------------------------
print("\n" + "="*60)
print("اختبار على عينات عشوائية من كل فئة:")
print("="*60)

# اختبار على صورة من كل فئة
for class_name in class_names:
    class_path = os.path.join(test_dir, class_name)
    if os.path.exists(class_path) and os.listdir(class_path):
        # أخذ أول صورة في المجلد
        sample_image = os.listdir(class_path)[0]
        sample_path = os.path.join(class_path, sample_image)

        print(f"\n🔬 اختبار {class_name}:")
        predict_single_image(sample_path)

# --------------------------------------------------------------------------
# 7. تحليل الأخطاء
# --------------------------------------------------------------------------
print("\n" + "="*60)
print("تحليل الأخطاء:")
print("="*60)

# العثور على الصور التي تم تصنيفها بشكل خاطئ
incorrect_indices = np.where(y_pred_classes != y_true)[0]

if len(incorrect_indices) > 0:
    print(f"عدد الأخطاء: {len(incorrect_indices)} من أصل {len(y_true)}")
    print("بعض الأمثلة على الأخطاء:")

    # عرض بعض الأخطاء العشوائية
    for i in incorrect_indices[:3]:
        # الحصول على معلومات الصورة
        img_path = fixed_test_gen.filepaths[i]
        true_class = class_names[y_true[i]]
        predicted_class = class_names[y_pred_classes[i]]
        confidence = np.max(y_pred[i])

        print(f"\n❌ خطأ في: {os.path.basename(img_path)}")
        print(f"   الحقيقة: {true_class}")
        print(f"   التنبؤ: {predicted_class}")
        print(f"   الثقة: {confidence:.2%}")

        # عرض الصورة
        img = load_img(img_path, target_size=(224, 224))
        plt.figure(figsize=(6, 4))
        plt.imshow(img)
        plt.title(f'الحقيقة: {true_class}\nالتنبؤ: {predicted_class}\nالثقة: {confidence:.2%}')
        plt.axis('off')
        plt.show()
else:
    print("🎉 لا توجد أخطاء في التصنيف!")

# --------------------------------------------------------------------------
# 8. إحصائيات الأداء لكل فئة
# --------------------------------------------------------------------------
print("\n" + "="*60)
print("إحصائيات الأداء لكل فئة:")
print("="*60)

for i, class_name in enumerate(class_names):
    class_indices = np.where(y_true == i)[0]
    class_correct = np.sum(y_pred_classes[class_indices] == i)
    class_total = len(class_indices)
    class_accuracy = class_correct / class_total if class_total > 0 else 0

    print(f"{class_name}:")
    print(f"   ✅ الصحيح: {class_correct}/{class_total}")
    print(f"   📊 الدقة: {class_accuracy:.2%}")
    print(f"   🔍 متوسط الثقة: {np.mean(np.max(y_pred[class_indices], axis=1)):.2%}")

# --------------------------------------------------------------------------
# 9. حفظ نتائج الاختبار
# --------------------------------------------------------------------------
results = {
    'accuracy': test_accuracy,
    'precision': test_precision,
    'recall': test_recall,
    'confusion_matrix': cm,
    'classification_report': classification_report(y_true, y_pred_classes, target_names=class_names, output_dict=True)
}

print("\n" + "="*60)
print("ملخص النتائج النهائية:")
print("="*60)
print(f"✅ الدقة الكلية: {test_accuracy:.2%}")
print(f"🎯 Precision متوسط: {test_precision:.2%}")
print(f"🔍 Recall متوسط: {test_recall:.2%}")
print(f"📊 عدد الصور المختبرة: {len(y_true)}")
print(f"❌ عدد الأخطاء: {len(incorrect_indices)}")

print("\n🎉 تم الانتهاء من الاختبار بنجاح!")
