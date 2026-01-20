
import os
import cv2
import sys
from paddleocr import PaddleOCR

# 模型路径
DET_MODEL_DIR = 'PaddleOCR_Plate/models/plate_det/inference_model/Student2'
REC_MODEL_DIR = 'PaddleOCR_Plate/models/plate_rec/inference_model'

print("正在初始化 OCR...")
ocr = PaddleOCR(
    det_model_dir=DET_MODEL_DIR,
    rec_model_dir=REC_MODEL_DIR,
    use_angle_cls=False,
    lang='ch',
    use_gpu=False,
    show_log=True # 开启日志看报错
)

img_path = 'chepai/1.webp'
print(f"测试图片: {img_path}")
img = cv2.imread(img_path)
if img is None:
    print("错误: 无法读取图片")
    sys.exit(1)

print(f"图片尺寸: {img.shape}")
result = ocr.ocr(img, det=True, rec=True)
print("原始输出结果:")
print(result)
