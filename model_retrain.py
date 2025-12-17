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
# python model_retrain.py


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



model_path = 'model/food_mobilenet_model_500.h5'

try:

    model = models.load_model(model_path)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print("모델 로드 성공!")

    model.summary()
    
except Exception as e:
    print(f"모델 로드 중 오류 발생: {e}")



# 데이터셋 경로 설정

validation_dir = 'data_500/validation'
test_dir = 'data_retrain/wr1'

# flow에서 image_dataset_from_directory로 바꿈 -> 속도 향상됨

# Validation dataset
val_dataset = tf.keras.utils.image_dataset_from_directory(
    validation_dir,
    image_size=(224, 224),
    batch_size=64,
    label_mode='categorical'
)
val_dataset = val_dataset.map(lambda x, y: (x / 255.0, y))
val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)


# test 학습
test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(224, 224),
    batch_size=64,
    label_mode='categorical',
)

test_dataset = test_dataset.map(lambda x, y: (x / 255.0, y))
test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)



history = model.fit(
    test_dataset,
    epochs=10,
    # callbacks=[early_stopping],
    validation_data=val_dataset,
    shuffle=True,
)
model.save('model/wrong1_retrain_model.h5')
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

model_name = 'model/wrong1_retrain_model.tflite'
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
plt.savefig('accuracy_plot.png')
plt.close()

# 학습 및 검증 손실값 시각화
plt.figure(figsize=(8, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig('loss_plot.png')
plt.close()

