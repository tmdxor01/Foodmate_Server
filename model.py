import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping


# python 3.10
# cuda 12.5
# cuDNN 9.3
# tensorflow 2.20

# Linux/WSL 환경
# wsl --install Ubuntu-22.04

# 가상환경 생성
# sudo apt update
# sudo apt install python3.10-venv
# cd desktop/ubuntu-venv
# python3 -m venv food
# cd food
# source bin/activate

# 라이브러리 설치
# pip install tensorflow==2.20
# pip install scipy
# pip install matplotlib

# cuda 12.5
# wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
# sudo dpkg -i cuda-keyring_1.1-1_all.deb
# sudo apt-get update  -> 버그시 sudo rm -rf /var/lib/apt/lists/*    sudo apt-get update -o Acquire::CompressionTypes::Order::=gz    sudo apt-get update
# sudo apt-get -y install cuda-toolkit-12-5

# cuDNN 9.3
# wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
# sudo dpkg -i cuda-keyring_1.1-1_all.deb
# sudo apt-get update
# sudo apt-get -y install cudnn-cuda-12

# 실행
# wsl
# cd desktop/ubuntu-venv/food
# source bin/activate
# python model.py




# gpu 확인
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"\n{len(gpus)} GPU(s) detected. CUDA is active.")
    except RuntimeError as e:
        print("GPU 설정 중 오류 발생:", e)
else:
    print("GPU를 찾을 수 없습니다.")



# MobileNetV2 모델을 pre-trained weights로 불러오기
base_model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# 모델 구조를 고정하고, 새로운 레이어 추가
base_model.trainable = True

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1024, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(90, activation='softmax')  # 클래스 수에 맞게 조정
])

# 모델 컴파일
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 데이터셋 경로 설정
train_dir = 'data_800/train'
validation_dir = 'data_800/validation'


# flow에서 image_dataset_from_directory로 바꿈 -> 속도 향상됨
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(224, 224),
    batch_size=64,
    label_mode='categorical',
)

class_names = train_dataset.class_names
class_name_dict = {i: name for i, name in enumerate(class_names)}

train_dataset = train_dataset.map(lambda x, y: (x / 255.0, y))
train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

# Validation dataset
val_dataset = tf.keras.utils.image_dataset_from_directory(
    validation_dir,
    image_size=(224, 224),
    batch_size=64,
    label_mode='categorical'
)
val_dataset = val_dataset.map(lambda x, y: (x / 255.0, y))
val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)



early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)


# 모델 학습
history = model.fit(
    train_dataset,
    epochs=100,
    # callbacks=[early_stopping],
    validation_data=val_dataset,
    shuffle=True,
)



import json
# 클래스 이름을 JSON 파일로 저장
with open('class_names.json', 'w') as f:
    json.dump(class_name_dict, f)


model.save('model/food_mobilenet_model_800.h5')

# 모델 저장
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

model_name = 'model/food_mobilenet_model_800.tflite'
with open(model_name, 'wb') as f:
    f.write(tflite_model)



# 정확도 출력
final_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
print(f"\nTraining Accuracy: {final_acc:.4f}")
print(f"Validation Accuracy: {final_val_acc:.4f}")

# 용량 출력
import os
file_size = os.path.getsize(model_name) / (1024 * 1024)  # MB 단위
print(f"TFLite 모델 파일 크기: {file_size:.2f} MB")



import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.savefig('accuracy_plot.png')  # 파일로 저장
plt.close()  # 메모리 절약을 위해 닫기

# 학습 및 검증 손실값 시각화
plt.figure(figsize=(8, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig('loss_plot.png')  # 파일로 저장
plt.close()
