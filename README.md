# YOLO WeChat Jump Auto Player / 微信跳一跳 YOLO 自动跳跃

**English:** An automation script for the WeChat "Jump" game. It uses a YOLO model to detect the chess piece and target platforms from game screenshots, then calculates the press duration with a Python script to perform automatic jumps.

**中文：** 一个为微信“跳一跳”小游戏编写的自动化脚本。它使用 YOLO 模型从游戏截图中识别棋子和目标跳板，然后通过 Python 脚本计算按压时长，实现自动跳跃。

---

## 🚀 Features / 功能特性

- **YOLO-based Detection**: Uses a custom-trained YOLO model for accurate detection of the player piece and platforms.
- **Interactive Calibration**: Allows you to select the game window area on your screen with simple key presses.
- **Dynamic K-Factor**: Automatically adjusts the distance-to-time conversion factor based on jump distance for better accuracy.
- **Real-time Monitoring**: Displays a window with detection boxes and calculated jump paths in real-time.
- **Debug Image Saving**: Automatically saves annotated images of each jump to the `output` folder for analysis.

---

## 🛠️ Setup / 安装与配置

1.  **Clone the Repository / 克隆仓库**
    ```bash
    git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
    cd YOLO_WeChat_Jump
    ```

2.  **Place Your Model / 放置你的模型**
    - Place your trained YOLO model file (`best.pt`) inside the `models` folder.
    - 将你训练好的 YOLO 模型文件 (`best.pt`) 放入 `models` 文件夹中。

3.  **Install Dependencies / 安装依赖**
    ```bash
    pip install -r requirements.txt
    ```

---

## ▶️ How to Run / 如何运行

1.  **Run the Script / 运行脚本**
    Open a terminal in the project's root directory and run:
    在项目根目录打开终端，然后运行：
    ```bash
    python auto_jump.py
    ```

2.  **Calibrate Game Region / 校准游戏区域**
    - The script will ask you to select the game area.
    - Move your mouse to the **top-left corner** of the game window and press the **'a'** key.
    - Move your mouse to the **bottom-right corner** of the game window and press the **'s'** key.
    - 脚本会提示你选择游戏区域。
    - 将鼠标移动到游戏窗口的**左上角**，然后按 **'a'** 键。
    - 将鼠标移动到游戏窗口的**右下角**，然后按 **'s'** 键。

3.  **Start Jumping! / 开始跳跃！**
    - The script will start automatically after a 3-second countdown. Make sure the game window is active and in the foreground.
    - 校准后，脚本会倒计时 3 秒自动开始。请确保游戏窗口处于最前。

---

## ⚙️ Configuration / 参数配置

You can fine-tune the script's behavior by editing the configuration variables at the top of `auto_jump.py`:
你可以通过修改 `auto_jump.py` 文件顶部的配置变量来微调脚本：

- `MODEL_PATH`: Path to the YOLO model (already set up).
- `NAME_CHARACTER`, `NAME_TARGET`: Class names for the player and platform.
- `CALIBRATION_FACTOR_K`: The main distance-to-time ratio. **This is the most important parameter to adjust for your device.**
- `MAX_REASONABLE_JUMP`: Filters out detections that are too far away.
