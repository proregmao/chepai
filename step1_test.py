
import os
import cv2
from paddleocr import PaddleOCR

# 1. 设置路径
# 模型路径（相对于项目根目录）
DET_MODEL_DIR = 'PaddleOCR_Plate/models/plate_det/inference_model/Student2'
REC_MODEL_DIR = 'PaddleOCR_Plate/models/plate_rec/inference_model'
# 测试图片目录
IMAGE_DIR = 'chepai'
# 结果保存目录
OUTPUT_DIR = 'output_test'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("正在初始化 OCR 引擎...")
# 2. 初始化 PaddleOCR
try:
    ocr = PaddleOCR(
        det_model_dir=DET_MODEL_DIR,
        rec_model_dir=REC_MODEL_DIR,
        use_angle_cls=False,
        lang='ch',
        use_gpu=True,  # 确保这里启用了 GPU
        show_log=False
    )
    print("OCR 引擎初始化成功！")
except Exception as e:
    print(f"OCR 引擎初始化失败: {e}")
    exit(1)

# 3. 遍历图片
print(f"开始扫描目录: {IMAGE_DIR}")
images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]
print(f"共发现 {len(images)} 张图片")

for idx, img_name in enumerate(images):
    img_path = os.path.join(IMAGE_DIR, img_name)
    print(f"\n[{idx+1}/{len(images)}] 正在处理: {img_name}")
    
    try:
        # 读取图片（处理中文路径可能需要特殊手段，这里先假设文件名纯英文或系统支持正常）
        # cv2.imread 不支持中文路径，如果是中文路径建议用 numpy fromfile 方式读取，这里先尝试直接读取
        img = cv2.imread(img_path)
        if img is None:
            print(f"  ❌ 无法读取图片: {img_path}")
            continue

        # 执行推理
        # result 结构: [[[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], [text, score]]]
        results = ocr.ocr(img, det=True, rec=True)

        if not results or results[0] is None:
            print("  ⚠️ 未检测到车牌")
            continue

        for res in results[0]:
            box = res[0]
            text = res[1][0]
            score = res[1][1]
            print(f"  ✅ 车牌: {text} | 置信度: {score:.4f}")

            # 简单的可视化绘制
            # 绘制框
            pts = box
            for i in range(4):
                pt1 = (int(pts[i][0]), int(pts[i][1]))
                pt2 = (int(pts[(i + 1) % 4][0]), int(pts[(i + 1) % 4][1]))
                cv2.line(img, pt1, pt2, (0, 255, 0), 2)
            
            # 绘制文字 (OpenCV putText 不支持中文，这里可能会显示乱码或问号，仅做位置标记)
            # 为了能在图上看到车牌号，通常需要 PIL 或者freetype，这里简化处理，只画框，车牌号看控制台
            # cv2.putText(img, text, (int(pts[0][0]), int(pts[0][1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # 保存结果图
        save_path = os.path.join(OUTPUT_DIR, f"res_{img_name}")
        cv2.imwrite(save_path, img)
        print(f"  💾 结果已保存: {save_path}")

    except Exception as e:
        print(f"  ❌ 处理出错: {e}")

print("\n🎉 所有测试完成！")
