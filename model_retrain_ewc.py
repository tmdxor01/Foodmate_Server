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



import tensorflow as tf
from tensorflow.keras import models, losses
import numpy as np
import os
import matplotlib.pyplot as plt

# --- EWC 모델 정의 (train_step 오버라이드) ---
class EWCModel(tf.keras.Model):

    def __init__(self, base_model, lambda_ewc=10, **kwargs):
        super(EWCModel, self).__init__(**kwargs)
        
        self.base_model = base_model 
        
        self.lambda_ewc = lambda_ewc
        self.old_weights = None
        self.fisher_info = None
        self.task_loss_fn = losses.CategoricalCrossentropy(from_logits=False)
        self.optimizer = None
        
        self.loss_tracker = tf.keras.metrics.Mean(name='loss')
        self.accuracy_tracker = tf.keras.metrics.CategoricalAccuracy(name='accuracy')

    def call(self, inputs, training=False):
        return self.base_model(inputs, training=training)

    def compile(self, optimizer, metrics=None, **kwargs):
        super(EWCModel, self).compile(optimizer=optimizer, metrics=metrics, **kwargs)
        self.optimizer = optimizer

    @property
    def metrics(self):
        return [self.loss_tracker, self.accuracy_tracker]

    def set_ewc_params(self, lambda_ewc, old_weights_tensors, fisher_info):
        self.lambda_ewc = lambda_ewc
    
        self.old_weights = [tf.identity(w) for w in old_weights_tensors] 
        self.fisher_info = fisher_info

    @tf.function
    def train_step(self, data):
        x, y = data
        
        with tf.GradientTape() as tape:
            y_pred = self(x, training=True) 
            
            base_loss = self.task_loss_fn(y, y_pred)
            
            ewc_penalty = 0.0
            if self.old_weights is not None:
                for i, w in enumerate(self.trainable_weights):
                    diff = w - self.old_weights[i] 
                    ewc_penalty += tf.reduce_sum(self.fisher_info[i] * tf.square(diff))
            
            total_loss = tf.reduce_mean(base_loss) + (self.lambda_ewc / 2.0) * ewc_penalty
        
        trainable_vars = self.trainable_weights
        gradients = tape.gradient(total_loss, trainable_vars)
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))
        
        self.loss_tracker.update_state(total_loss)
        self.accuracy_tracker.update_state(y, y_pred) 

        results = {'loss': self.loss_tracker.result(), 'accuracy': self.accuracy_tracker.result()}
        return results
    
    def test_step(self, data):
        x, y = data
        
        y_pred = self(x, training=False)
        

        base_loss = self.task_loss_fn(y, y_pred)
        
        self.loss_tracker.update_state(base_loss)
        self.accuracy_tracker.update_state(y, y_pred) 

        results = {'loss': self.loss_tracker.result(), 'accuracy': self.accuracy_tracker.result()}
        return results

    def get_config(self):
        base_model_config = self.base_model.to_json()

        config = super(EWCModel, self).get_config()
        config.update({
            'lambda_ewc': self.lambda_ewc, 
            'base_model': base_model_config,  
        })
        return config

    @classmethod
    def from_config(cls, config):
        base_model_config = config.pop('base_model')
        base_model = tf.keras.models.model_from_json(base_model_config) 
        lambda_ewc = config.pop('lambda_ewc', 10) 
        return cls(base_model=base_model, lambda_ewc=lambda_ewc, **config)

def compute_fisher(model, data_loader, loss_fn):

    fisher_list = [tf.zeros_like(w) for w in model.trainable_weights]
    data_size = 0
    
    print("피셔 정보 행렬 계산 중...")
    for x_batch, y_batch in data_loader:
        data_size += tf.shape(x_batch)[0]
        with tf.GradientTape() as tape:
            y_pred = model(x_batch, training=False)
            
            loss_value = loss_fn(y_batch, y_pred)
            
        gradients = tape.gradient(loss_value, model.trainable_weights)

        for i in range(len(fisher_list)):
            if gradients[i] is not None:
                fisher_list[i] += tf.square(gradients[i])

    if data_size > 0:
        fisher_list = [f / tf.cast(data_size, tf.float32) for f in fisher_list] 
        
    print("피셔 정보 행렬 계산 완료.")
    return fisher_list

# --- 메인 실행 ---

# GPU 확인 및 설정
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

# 설정 상수
model_path = 'model/food_mobilenet_model_500.h5'
lambda_ewc = 10  # EWC 규제 강도
epochs = 10 
image_size = (224, 224)
batch_size = 32
loss_fn = losses.CategoricalCrossentropy()

try:
    base_model = models.load_model(model_path, custom_objects={'EWCModel': EWCModel})
    print("모델 로드 성공!")
    
    ewc_model = EWCModel(base_model=base_model)
    
    print("\n--- EWCModel (Base Model) Summary ---")
    base_model.summary() 
    
except Exception as e:
    print(f"모델 로드 중 오류 발생: {e}")
    exit()

# 데이터셋 경로 설정
validation_dir = 'data_500/validation'
test_dir = 'data_retrain/wr1'

# Validation dataset
val_dataset = tf.keras.utils.image_dataset_from_directory(
    validation_dir,
    image_size=image_size,
    batch_size=batch_size,
    label_mode='categorical'
)

val_dataset = val_dataset.map(lambda x, y: (x / 255.0, y))
val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=image_size,
    batch_size=batch_size,
    label_mode='categorical',
)
test_dataset = test_dataset.map(lambda x, y: (x / 255.0, y))
test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)

old_weights_tensors = ewc_model.trainable_weights
print(f"저장된 old_weights 개수: {len(old_weights_tensors)}")

fisher_info = compute_fisher(ewc_model, val_dataset, loss_fn) 

ewc_model.set_ewc_params(lambda_ewc, old_weights_tensors, fisher_info)

ewc_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4), 
    loss=losses.CategoricalCrossentropy(from_logits=False), 
    metrics=['accuracy']
)

print(f"\n--- EWC Fine-tuning 시작 (Lambda: {lambda_ewc}, Epochs: {epochs}) ---")
ewc_history = ewc_model.fit(
    test_dataset,
    epochs=epochs,
    validation_data=val_dataset,
)

# --- 결과 저장 및 출력 ---

# Keras 모델 저장
ewc_model.save('model/ewc_wrong1_retrain_model.h5')

# TFLite 변환 및 저장
converter = tf.lite.TFLiteConverter.from_keras_model(ewc_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT] 
tflite_model = converter.convert()

model_name = 'model/ewc_wrong1_retrain_model.tflite'
with open(model_name, 'wb') as f:
    f.write(tflite_model)

# 정확도 출력
final_acc = ewc_history.history['accuracy'][-1]
final_val_acc = ewc_history.history['val_accuracy'][-1]
print(f"\nTraining Accuracy (Task 2): {final_acc:.4f}")
print(f"Validation Accuracy (Task 1): {final_val_acc:.4f}")

# 용량 출력
file_size = os.path.getsize(model_name) / (1024 * 1024)  # MB 단위
print(f"TFLite 모델 파일 크기: {file_size:.2f} MB")

# 시각화
plt.figure(figsize=(8, 6))
plt.plot(ewc_history.history['accuracy'], label='Training Accuracy')
plt.plot(ewc_history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy (EWC)')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.savefig('accuracy_plot_ewc.png')
plt.close()

plt.figure(figsize=(8, 6))
plt.plot(ewc_history.history['loss'], label='Training Loss')
plt.plot(ewc_history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss (EWC)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig('loss_plot_ewc.png')
plt.close()