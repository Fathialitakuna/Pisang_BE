"""
How to run?

run streamlit run realtimeYoloInference.py

"""


from ultralytics import solutions

inf = solutions.Inference(
    model=r"C:\jurnal pui\project yolov11\runs\detect\train4\weights\best.pt"
)

inf.inference()
