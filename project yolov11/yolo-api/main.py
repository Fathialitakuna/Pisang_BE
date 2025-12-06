from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

# Izinkan Laravel mengakses API ini
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ganti dengan path model kamu (pastikan file benar-benar ada)
MODEL_PATH = r"C:\jurnal pui\project yolov11\runs\detect\train4\weights\last.pt"

# jangan load model saat import — load saat request pertama
model = None

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global model

    # pastikan model tersedia / load saat pertama kali
    if model is None:
        if not os.path.exists(MODEL_PATH):
            return {
                "status": "error",
                "detail": f"Model file not found at: {MODEL_PATH}. Periksa path dan nama file."
            }
        try:
            model = YOLO(MODEL_PATH)
        except Exception as e:
            return {
                "status": "error",
                "detail": f"Gagal load model: {e}"
            }

    # Simpan file sementara
    os.makedirs("temp", exist_ok=True)
    file_location = f"temp/{file.filename}"

    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Jalankan YOLO
    results = model.predict(file_location, save=False)

    # Ambil hasil deteksi
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return {
            "status": "success",
            "label": "tidak terdeteksi",
            "confidence": 0
        }

    # Ambil deteksi dengan confidence tertinggi
    box = boxes[0]
    cls = int(box.cls[0])          # class index
    conf = float(box.conf[0])      # confidence

    label = results[0].names[cls]  # class name

    return {
        "status": "success",
        "label": label,
        "confidence": conf
    }