
from paddleocr import PaddleOCR
import os

print("--- CPU 测试 ---")
try:
    ocr = PaddleOCR(use_angle_cls=False, lang="ch", use_gpu=False)
    img_path = 'chepai/1.webp'
    if os.path.exists(img_path):
        print(f"识别图片: {img_path}")
        result = ocr.ocr(img_path, det=True, rec=True)
        print("识别结果:")
        print(result)
except Exception as e:
    print(f"发生错误: {e}")
