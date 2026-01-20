
import os
import cv2
from paddleocr import PaddleOCR

# 模型路径
DET_MODEL_DIR = 'PaddleOCR_Plate/models/plate_det/inference_model/Student2'
REC_MODEL_DIR = 'PaddleOCR_Plate/models/plate_rec/inference_model'
IMAGE_DIR = 'chepai'
OUTPUT_DIR = 'output_fix'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 设置两组 OCR 引擎进行对比
# 1. 项目内置模型（带参数微调）
print("初始化项目内置 OCR (已调优参数)...")
ocr_custom = PaddleOCR(
    det_model_dir=DET_MODEL_DIR,
    rec_model_dir=REC_MODEL_DIR,
    use_angle_cls=False,
    lang='ch',
    use_gpu=False,
    show_log=False,
    # 调优参数：
    det_db_thresh=0.2,          # 降低检测阈值
    det_db_box_thresh=0.4,      # 降低候选框过滤阈值
    det_limit_side_len=2000,    # 增大输入限制尺寸，应对小车牌
    det_db_unclip_ratio=1.6     # 稍微增大检测框，确保文字不被切割
)

# 2. 官方标准模型（作为对照）
print("初始化官方 OCR (作为对照)...")
ocr_official = PaddleOCR(use_angle_cls=False, lang='ch', use_gpu=False, show_log=False)

images = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))])

print("\n" + "="*50)
print(f"开始深度测试，共 {len(images)} 张图片")
print("="*50)

for img_name in images:
    img_path = os.path.join(IMAGE_DIR, img_name)
    img = cv2.imread(img_path)
    if img is None: continue

    print(f"\n>>>> 处理图片: {img_name}")
    
    # 内置模型结果
    res_c = ocr_custom.ocr(img, det=True, rec=True)
    custom_plates = []
    if res_c and res_c[0]:
        for line in res_c[0]:
            custom_plates.append(f"{line[1][0]}({line[1][1]:.2f})")
    
    # 官方模型结果
    res_o = ocr_official.ocr(img, det=True, rec=True)
    official_plates = []
    if res_o and res_o[0]:
        for line in res_o[0]:
            official_plates.append(f"{line[1][0]}({line[1][1]:.2f})")

    print(f"  [内置模型]: {' | '.join(custom_plates) if custom_plates else '未识别'}")
    print(f"  [官方模型]: {' | '.join(official_plates) if official_plates else '未识别'}")

    # 可视化（混合标注）
    draw_img = img.copy()
    if res_c and res_c[0]:
        for line in res_c[0]:
            pts = line[0]
            for i in range(4):
                cv2.line(draw_img, (int(pts[i][0]), int(pts[i][1])), (int(pts[(i+1)%4][0]), int(pts[(i+1)%4][1])), (255, 0, 0), 2) # 蓝色代表自定义

    if res_o and res_o[0]:
        for line in res_o[0]:
            pts = line[0]
            for i in range(4):
                cv2.line(draw_img, (int(pts[i][0]), int(pts[i][1])), (int(pts[(i+1)%4][0]), int(pts[(i+1)%4][1])), (0, 0, 255), 1) # 红色代表官方

    cv2.imwrite(os.path.join(OUTPUT_DIR, f"fix_{img_name}"), draw_img)

print("\n" + "="*50)
print("修复性测试完成，结果已保存至 output_fix/")
print("="*50)
