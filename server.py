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




# pip install flask

# 윈도우 환경에서 실행
# cd desktop/ubuntu-venv
# python -m venv server
# cd server/Scripts
# activate
# python server.py


from flask import Flask, request, send_file, jsonify, send_from_directory
import os


app = Flask(__name__)

MODEL_DIR = "getmodel" 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = "downloaded_model.tflite"
MODEL_FILE_PATH = os.path.join(BASE_DIR, MODEL_DIR)

# 이미지 업로드 경로
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 모델 파일 전송
@app.route('/get_model', methods=['GET'])
def send_model():
    try:
        return send_from_directory(
            MODEL_FILE_PATH, 
            MODEL_FILENAME, 
            as_attachment=True, 
            mimetype='application/octet-stream'
        )


    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 이미지 업로드
@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({"error": "No image part"}), 400
    image = request.files['image']
    if image.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    # 이미지 저장
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], image.filename)
    image.save(image_path)
    return jsonify({"message": "Image uploaded successfully", "image_path": image_path}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
    



