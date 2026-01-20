
from paddleocr import PaddleOCR
import os

print("尝试使用官方默认模型初始化...")
ocr = PaddleOCR(use_angle_cls=False, lang="ch", use_gpu=True)

img_path = 'chepai/1.webp'
if os.path.exists(img_path):
    print(f"识别图片: {img_path}")
    result = ocr.ocr(img_path, det=True, rec=True)
    print("识别结果:")
    print(result)
else:
    print(f"图片不存在: {img_path}")
