# Foodmate

## 졸업프로젝트
## Foodmate_Server

FoodMate 애플리케이션을 위한 서버 및 모델 학습 관련 소스 코드를 포함한다.  
음식 이미지 인식 모델의 학습, EWC(Elastic Weight Consolidation) 기반 재학습,  
오분류 이미지 수집 및 업데이트된 모델의 배포 기능을 담당한다.

---

## 주요 기능
- 음식 이미지 인식 모델 학습
- 오분류 이미지 수집 및 관리
- EWC 기반 지속학습을 통한 모델 재학습
- 업데이트된 모델의 서버 저장 및 모바일 앱 배포

---

## 개발 환경
- **Language**: Python 3.10
- **Framework**: TensorFlow 2.20
- **GPU**: CUDA 12.5, cuDNN 9.3
- **Server**: Flask
- **Environment**: Linux / WSL (Ubuntu 22.04)

---

## 주요 코드 구조

### model.py
- 기본 음식 인식 모델 학습 코드
- `data_800/` 또는 `data_500/` 폴더의 데이터를 사용하여 초기 모델을 학습

### model_new_class.py
- 새로운 음식 클래스 추가를 위한 전체 재학습 코드
- `data_added/` 폴더의 데이터를 사용하여 클래스 확장 모델 학습

### model_retrain.py
- 기존 클래스에 대한 오분류 이미지 재학습 코드
- `data_retrain/` 폴더의 오분류 데이터를 이용하여 모델 성능 개선

### model_retrain_ewc.py
- EWC(Elastic Weight Consolidation) 기반 오분류 데이터 재학습 코드
- `data_retrain/` 폴더의 데이터를 사용하여 기존 지식의 망각을 최소화하며 재학습 수행

### server.py
- 모바일 앱과 통신하는 서버 코드
- `uploads/` 폴더를 통해 사용자 업로드 이미지 수집
- `getmodel/` 폴더를 통해 학습 완료된 모델 파일 제공

---

## 실행 환경 설정

### 1. Python 및 가상환경 설정
```bash
sudo apt update
sudo apt install python3.10-venv
mkdir ~/foodmate
cd ~/foodmate
python3 -m venv food
source food/bin/activate
```

### 2. 라이브러리 설치
```bash
pip install tensorflow==2.20
pip install scipy matplotlib flask
```

### 3. CUDA 12.5 설치 (WSL / Linux)
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-5
```

### 4. cuDNN 9.3 설치
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cudnn-cuda-12
```
