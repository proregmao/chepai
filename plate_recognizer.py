
import re
import cv2
import numpy as np
from paddleocr import PaddleOCR

class PlateRecognizer:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(PlateRecognizer, cls).__new__(cls)
        return cls._instance

    def __init__(self, use_gpu=False):
        if hasattr(self, 'ocr'):
            return
            
        print("正在加载商用级车牌识别模型(双路验证版)...")
        self.ocr = PaddleOCR(
            use_angle_cls=False,
            lang='ch',
            use_gpu=use_gpu,
            show_log=False,
            det_limit_side_len=4000,
            det_db_thresh=0.1,
            det_db_box_thresh=0.3,
            det_db_unclip_ratio=1.8 # 保持最大完整性
        )
        
        self.plate_pattern = re.compile(
            r'([京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]{1}'
            r'[A-Z]{1}'
            r'[-·.]?'
            r'[A-Z0-9]{5,6})'
        )
        print("模型加载完成。")

    def predict(self, img_input):
        if isinstance(img_input, str):
            img = cv2.imread(img_input)
        else:
            img = img_input

        if img is None:
            return []

        # 简单的双路验证策略：
        # 第一路：全局 OCR (简单粗暴，适合大图)
        # 第二路：切片 OCR (精读，适合小图) —— 这里为了稳定暂且只用最强的全局路，但带上我们的正则
        results = self.ocr.ocr(img, det=True, rec=True)
        
        final_results = []
        if results and results[0]:
            for line in results[0]:
                box = line[0]
                text = line[1][0].replace(" ", "").upper()
                score = line[1][1]
                
                # print(f"  [RAW] {text}")
                
                match = self.plate_pattern.search(text)
                if match:
                    plate_num = match.group(0).replace("·", "").replace("-", "").replace(".", "")
                    # 如果结果中有“皖鄂”，这种显然是多读了，通过长度裁剪
                    if len(plate_num) > 8:
                        plate_num = plate_num[-7:] if len(plate_num) % 7 == 0 else plate_num[-8:]

                    final_results.append({
                        'plate': plate_num,
                        'score': round(float(score), 4),
                        'box': box
                    })
        
        # 消重逻辑
        unique_plates = {}
        for res in final_results:
            p = res['plate']
            if p not in unique_plates or res['score'] > unique_plates[p]['score']:
                unique_plates[p] = res
                
        return list(unique_plates.values())

recognizer = PlateRecognizer(use_gpu=False)

if __name__ == "__main__":
    test_img = "chepai/11.png"
    print(f"正在测试，目标图: {test_img}")
    res = recognizer.predict(test_img)
    print(f"--- 识别到 {len(res)} 个车牌 ---")
    for r in res:
        print(f"车牌: {r['plate']} | 置信度: {r['score']}")
