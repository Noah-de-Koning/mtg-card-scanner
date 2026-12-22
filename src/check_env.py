import torch, cv2, faiss, ultralytics, open_clip, gradio, paddleocr

print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))