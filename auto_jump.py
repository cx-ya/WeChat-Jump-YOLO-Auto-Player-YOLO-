import time
import math
import cv2
import pyautogui
import numpy as np
import os
import keyboard
from ultralytics import YOLO

# ==========================================
# 1. 核心配置区域
# ==========================================

# ⬇️ 路径已修改为相对路径，代码会自动在当前文件夹下寻找 'models/best.pt'
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "best.pt")

# 📌 类别名称 (请确保和你的模型训练时一致)
NAME_CHARACTER = 'lll'  # 棋子
NAME_TARGET = 'cube'  # 跳板

# 📌 距离-时间比例系数 K (核心校准参数！)
CALIBRATION_FACTOR_K = 3.2025

# ⬇️ 调试图片保存路径已修改为相对路径，保存在 'output' 文件夹
DEBUG_SAVE_PATH = os.path.join(SCRIPT_DIR, "output")

# 📌 鼠标点击位置 (程序启动时会自动计算中心点)
CLICK_POS = (0, 0)

# 📌 最大合理跳跃距离 (用于过滤远处的空气cube)
MAX_REASONABLE_JUMP = 350


# ==========================================
# 2. 辅助函数 (无需修改)
# ==========================================

def select_game_region():
    """交互式选取游戏区域"""
    print("\n" + "=" * 50)
    print("🎯 游戏区域校准模式 (请保持游戏窗口前置，且不要移动和改变大小)")
    print("1. 将鼠标移动到游戏窗口的【左上角】，按下键盘 'a' 键")
    print("2. 将鼠标移动到游戏窗口的【右下角】，按下键盘 's' 键")
    print("=" * 50 + "\n")
    p1 = None
    p2 = None
    while True:
        x, y = pyautogui.position()
        if keyboard.is_pressed('a'):
            p1 = (x, y)
            print(f"✅ 左上角已记录: {p1}")
            time.sleep(0.5)
        if keyboard.is_pressed('s'):
            p2 = (x, y)
            print(f"✅ 右下角已记录: {p2}")
            time.sleep(0.5)
        if p1 is not None and p2 is not None:
            break
        time.sleep(0.01)
    left = min(p1[0], p2[0])
    top = min(p1[1], p2[1])
    width = abs(p2[0] - p1[0])
    height = abs(p2[1] - p1[1])
    region = (left, top, width, height)
    global CLICK_POS
    CLICK_POS = (left + width // 2, top + height // 2)
    print(f"\n✨ 游戏区域已锁定: {region}")
    print(f"🖱️ 鼠标点击位置设置在: {CLICK_POS}")
    return region


def find_class_id(model, class_name):
    """根据类别名称自动查找 ID"""
    for id, name in model.names.items():
        if name == class_name:
            return id
    return None


def get_bottom_center(box):
    """计算棋子底部中心 (起跳点)"""
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, y2


def get_box_center(box):
    """计算方块的几何中心点 (最终落点)"""
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, (y1 + y2) // 2


def execute_jump(distance, dynamic_k):
    """执行跳跃操作"""
    press_time_ms = distance * dynamic_k
    press_time_s = press_time_ms / 1000.0

    if press_time_s < 0.02: press_time_s = 0.02

    print(f"⏱️ 按压时间: {press_time_ms:.1f} ms")

    pyautogui.mouseDown(CLICK_POS[0], CLICK_POS[1])
    time.sleep(press_time_s)
    pyautogui.mouseUp()


# ==========================================
# 3. 主程序 (无需修改)
# ==========================================

def main():
    # 1. 加载模型
    print("🚀 正在载入模型...")
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型文件未找到！请确保 'models/best.pt' 文件存在。")
        return
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 2. 自动匹配 ID
    id_char = find_class_id(model, NAME_CHARACTER)
    id_target = find_class_id(model, NAME_TARGET)

    if id_char is None or id_target is None:
        print(f"❌ 错误：模型类别中找不到 '{NAME_CHARACTER}' 或 '{NAME_TARGET}'")
        print(f"ℹ️ 模型包含的类别: {model.names}")
        return
    else:
        print(f"✅ 类别匹配成功: {NAME_CHARACTER}(ID:{id_char}), {NAME_TARGET}(ID:{id_target})")

    # 3. 交互式选取区域
    game_region = select_game_region()
    print("⚡ 自动化程序 3秒后开始，请保持游戏窗口处于最前端...")
    time.sleep(3)

    # 4. 循环检测
    while True:

        try:
            # --- 截图与推理 ---
            screenshot = pyautogui.screenshot(region=game_region)
            img = np.array(screenshot)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            results = model(img, verbose=False, conf=0.1)

            # --- 坐标收集 (detections 存储 (box, conf) 元组) ---
            char_detections = []
            cube_detections = []

            for r in results:
                boxes = r.boxes.xyxy.cpu().numpy().astype(int)
                classes = r.boxes.cls.cpu().numpy().astype(int)
                confs = r.boxes.conf.cpu().numpy()

                for box, cls_id, conf in zip(boxes, classes, confs):
                    if cls_id == id_char:
                        char_detections.append((box, conf))
                    elif cls_id == id_target:
                        cube_detections.append((box, conf))

            # --- 决策与执行 ---
            char_box = max(char_detections, key=lambda item: item[1], default=None)
            if char_box is None:
                time.sleep(0.5)
                continue
            
            char_pos = get_bottom_center(char_box[0])
            char_x, char_y = char_pos

            # --- 过滤 cube 并选取最佳目标 ---
            best_target_conf = -1.0
            best_target_pos = None
            min_distance = float('inf')

            for cube_box, cube_conf in cube_detections:
                cube_x1, cube_y1, cube_x2, cube_y2 = cube_box
                current_target_pos = get_box_center(cube_box)
                distance = math.sqrt((char_x - current_target_pos[0]) ** 2 + (char_y - current_target_pos[1]) ** 2)

                if (char_x >= cube_x1 and char_x <= cube_x2 and char_y >= cube_y1 and char_y <= cube_y2):
                    continue
                if (cube_y1 + cube_y2) // 2 > char_y:
                    continue
                if distance > MAX_REASONABLE_JUMP:
                    continue
                
                if cube_conf > best_target_conf:
                    best_target_conf = cube_conf
                    best_target_pos = current_target_pos
                    min_distance = distance

            target_pos = best_target_pos
            dist = min_distance

            # 4. 执行跳跃
            if target_pos and best_target_conf > 0.0:
                dynamic_k = CALIBRATION_FACTOR_K
                if dist < 69.0: dynamic_k = 2.3025
                elif 69.0 <= dist <= 90.0: dynamic_k = 2.7025
                elif 90.0 < dist <= 120.0: dynamic_k = 2.9025
                elif 130.0 <= dist <= 170.0: dynamic_k = 3.1
                elif dist > 210.0: dynamic_k = 3.3025

                annotated_frame = results[0].plot()
                cv2.line(annotated_frame, char_pos, target_pos, (0, 255, 0), 2)
                cv2.imshow("YOLO Real-time Monitoring", annotated_frame)
                cv2.waitKey(1)

                print(f"✅ 决策目标置信度: {best_target_conf:.4f}, 🚀 距离: {dist:.1f}px, ⚙️ K值: {dynamic_k}")

                execute_jump(dist, dynamic_k)
                
                os.makedirs(DEBUG_SAVE_PATH, exist_ok=True)
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                save_filename = os.path.join(DEBUG_SAVE_PATH, f"debug_{timestamp}.jpg")
                cv2.imwrite(save_filename, annotated_frame)

                time.sleep(3.0)
            else:
                print(f"⚠️ 未检测到有效目标。")
                time.sleep(0.5)

        except Exception as e:
            print(f"❌ 运行遇到致命错误: {e}")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()