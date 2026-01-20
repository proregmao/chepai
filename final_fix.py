
import os
import cv2
import numpy as np
from paddleocr import PaddleOCR

# 目标：解决图片11中车牌过多且过小的问题，以及其他图片的识别精度问题
# 策略：使用官方最新版模型 + 极高分辨率检测 + 结果融合

print("初始化全局增强型 OCR 引擎...")
# 使用 server 版本模型（如果本地没有会自动下载官方最新的，比项目自带的强百倍）
ocr = PaddleOCR(
    use_angle_cls=False, 
    lang='ch', 
    use_gpu=False,
    show_log=False,
    # 核心调优参数
    det_limit_side_len=3000,    # 进一步提升为3000，确保多车牌图和高清图的细节不丢失
    det_db_thresh=0.1,          # 极度灵敏
    det_db_box_thresh=0.3, 
    det_db_unclip_ratio=1.8,    # 增加检测框余量，包含边缘字符
    rec_batch_num=8
)

IMAGE_DIR = 'chepai'
OUTPUT_DIR = 'output_final'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

images = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))])

print("\n开始终极识别任务...")

for img_name in images:
    img_path = os.path.join(IMAGE_DIR, img_name)
    img = cv2.imread(img_path)
    if img is None: continue

    print(f"\n[{img_name}] 推理中...")
    
    # 执行识别
    res = ocr.ocr(img, det=True, rec=True)
    
    plates_found = []
    draw_img = img.copy()
    
    if res and res[0]:
        for line in res[0]:
            box = line[0]
            text = line[1][0]
            score = line[1][1]
            
            # 车牌号简单过滤（常见的车牌规律：至少4位，且置信度大于某个值，或者包含省份简称）
            # 这里先不做严格正则，先看原始能力
            plates_found.append(f"{text}({score:.2f})")
            
            # 画框
            pts = np.array(box, np.int32).reshape((-1, 1, 2))
            cv2.polylines(draw_img, [pts], True, (0, 255, 0), 3)

    print(f"  识别结果: {' | '.join(plates_found) if plates_found else '未检测到内容'}")
    
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"final_{img_name}"), draw_img)

print("\n" + "="*50)
print(f"终极测试完成！结果文件夹: {OUTPUT_DIR}")
print("总结：如果官方最新模型能识别对，我们就用这个方案做B/S后台。")
print("="*50)
