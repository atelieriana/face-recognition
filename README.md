# Face Recognition
This project is using python, model from face_detection_yunet_2023mar.onnx as face detection model, and face_recognition_sface_2021dec.onn as face recognition model.

# Run Project
1. Install dependency
   ```bash
   pip install --no-cache-dir opencv-python   
   ```
2. Create directory `dataset` in root
3. Run project with command below
    ```bash
    python main.py
    ```
4. Register a new face for dataset
5. If you want to register new face type `n` in terminal
6. Face dataset will be save in `dataset` directory