import os
import re
import json
import cv2
import time
import pygame
import numpy as np
import speech_recognition as sr
import dashscope
from dashscope import Generation, MultiModalConversation
from dashscope.audio.asr import Recognition
from dashscope.audio.tts import SpeechSynthesizer

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QLabel, QGroupBox, 
                               QTextEdit, QLineEdit)
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage, QPixmap

# ================= 全局配置 =================
dashscope.api_key = "sk-e143e91c3aa54b8fa1a28276ec36f43e"
IMAGE_PATH = "/home/agx/ssd/chao_ws/robot_arm_ws/graspnet-baseline/input/11.jpg" # 确保路径与你的机器对应
SCREEN_W = 1280
SCREEN_H = 720
pygame.mixer.init()
# ==========================================

# ================= 模块 1: TTS 线程 =================
class TTSWorker(QThread):
    finished_sig = Signal()
    error_sig = Signal(str)

    def __init__(self, text):
        super().__init__()
        self.text = text

    def run(self):
        try:
            result = SpeechSynthesizer.call(
                model='sambert-zhiwei-v1', 
                text=self.text, 
                sample_rate=16000, 
                format='wav'
            )
            if result.get_audio_data() is not None:
                audio_file = "qwen_reply.wav"
                with open(audio_file, 'wb') as f:
                    f.write(result.get_audio_data())
                pygame.mixer.music.load(audio_file)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                pygame.mixer.music.unload()
                os.remove(audio_file)
            self.finished_sig.emit()
        except Exception as e:
            self.error_sig.emit(str(e))

# ================= 模块 2: ASR 线程 =================
class ASRWorker(QThread):
    status_sig = Signal(str) 
    result_sig = Signal(str)
    error_sig = Signal(str)

    def run(self):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            self.status_sig.emit("🎤 调整环境底噪中...")
            r.adjust_for_ambient_noise(source, duration=1)
            self.status_sig.emit("🟢 请开始说话 (录音中...)")
            try:
                audio = r.listen(source, timeout=5, phrase_time_limit=10)
            except sr.WaitTimeoutError:
                self.error_sig.emit("录音超时，未检测到声音")
                return

        self.status_sig.emit("⏳ 录音结束，正在请求 Qwen ASR...")
        wav_data = audio.get_wav_data(convert_rate=16000, convert_width=2)
        temp_wav = "temp_record.wav"
        with open(temp_wav, "wb") as f:
            f.write(wav_data)
            
        try:
            # 加上 callback=None 参数
            recognition = Recognition(
                model='paraformer-realtime-v2', 
                format='wav', 
                sample_rate=16000,
                callback=None
            )
            result = recognition.call(temp_wav)
            os.remove(temp_wav)
            
            if result.status_code == 200:
                text = "".join([s['text'] for s in result.get_sentence()])
                self.result_sig.emit(text)
            else:
                self.error_sig.emit(result.message)
        except Exception as e:
            self.error_sig.emit(str(e))

# ================= 模块 3: LLM 意图提取线程 =================
class LLMWorker(QThread):
    result_sig = Signal(str)
    error_sig = Signal(str)

    def __init__(self, asr_text):
        super().__init__()
        self.asr_text = asr_text

    def run(self):
        # 升级版 Prompt：教大模型保留“复合特征描述”
        prompt = f"""
        你是一个机器人指令解析专家。请从用户的语音中提取最适合给视觉大模型搜索的【目标物体描述短语】。
        
        【严格提取规则】：
        1. 必须保留物体的所有修饰词（颜色、状态、穿着、材质等）。例如：“戴眼镜的人”、“红色的金属杯子”。
        2. 必须去掉【数量词】（如“两个”、“几个”），因为视觉模型会自动找出所有符合条件的物体。
        3. 必须去掉动词和语气词（如“帮我找图片里的”、“拿走”）。
        4. 只输出最终的描述短语，绝对不要输出“提取结果：”等废话，不要标点。
        如果无法提取，输出"None"。
        
        【示例】：
        语音："找到图片中戴眼镜的两个人。" -> 输出：戴眼镜的人
        语音："帮我拿一下桌子上那个蓝色的保温杯。" -> 输出：蓝色的保温杯
        语音："那个穿着黑色外套的男生。" -> 输出：穿黑色外套的男生
        
        语音："{self.asr_text}"
        """
        try:
            response = Generation.call(model='qwen-turbo', prompt=prompt)
            if response.status_code == 200:
                keyword = response.output.text.strip()
                keyword = keyword.replace('"', '').replace('。', '').replace('\n', '')
                keyword = keyword.replace('提取结果：', '').replace('提取结果:', '').strip()
                
                if keyword and keyword.lower() != "none":
                    self.result_sig.emit(keyword)
                else:
                    self.error_sig.emit("未能提取到有效实体词")
            else:
                self.error_sig.emit(response.message)
        except Exception as e:
            self.error_sig.emit(str(e))

# ================= 模块 4: VLM 视觉检测线程 (按你的代码规则) =================
class VLMWorker(QThread):
    result_sig = Signal(list)
    error_sig = Signal(str)

    def __init__(self, target_name):
        super().__init__()
        self.target_name = target_name

    def run(self):
        # 1. 完全遵循你的 prompt 规则
        prompt = f"""
检测图片中的所有【{self.target_name}】
只输出json，无多余文字，格式：
[{{"bbox_2d": [x1,y1,x2,y2], "label": "{self.target_name}"}}, ...]
bbox_2d 为 0~1000 归一化坐标
        """.strip()

        messages = [
            {"role": "user", "content": [{"image": f"file://{IMAGE_PATH}"}, {"text": prompt}]}
        ]

        try:
            # 2. 完全使用你指定的模型 qwen3.6-flash
            response = MultiModalConversation.call(
                model="qwen3.6-flash",
                messages=messages,
                result_format="message"
            )

            if response.status_code == 200:
                raw_content = response.output.choices[0].message.content[0]["text"]
                bbox_list = self.parse_content(raw_content)
                self.result_sig.emit(bbox_list)
            else:
                self.error_sig.emit(response.message)
        except Exception as e:
            self.error_sig.emit(str(e))

    def parse_content(self, text):
        # 3. 完全遵循你上传的 JSON 提取解析规则
        try:
            json_match = re.search(r'```json\n(.*?)\n```', text, re.DOTALL)
            if json_match:
                json_data = json_match.group(1).strip()
            else:
                json_data = text.strip()
            
            bbox_list = json.loads(json_data)
            if isinstance(bbox_list, list):
                return bbox_list
        except Exception as e:
            self.error_sig.emit(f"JSON解析失败: {e}")
        return []

# ================= 前台 UI 界面 =================
class QwenTesterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Qwen 语音视觉系统 - 模块化测试平台")
        self.resize(1400, 800)
        self.setup_ui()
        self.load_image()

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # === 左侧：图像显示 ===
        v_img_layout = QVBoxLayout()
        self.img_label = QLabel("图像加载中...")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setStyleSheet("background-color: #222; color: white;")
        self.img_label.setFixedSize(SCREEN_W // 2 + 100, SCREEN_H // 2 + 50) 
        v_img_layout.addWidget(self.img_label)
        layout.addLayout(v_img_layout, 2)

        # === 右侧：控制与日志 ===
        ctrl_layout = QVBoxLayout()
        
        # 步骤 1
        grp_asr = QGroupBox("1. ASR 语音识别")
        lyt_asr = QVBoxLayout(grp_asr)
        self.btn_asr = QPushButton("🎤 开始录音并识别")
        self.btn_asr.clicked.connect(self.test_asr)
        self.input_asr = QLineEdit()
        self.input_asr.setPlaceholderText("可手动输入语音内容跳过录音")
        lyt_asr.addWidget(self.btn_asr)
        lyt_asr.addWidget(self.input_asr)
        ctrl_layout.addWidget(grp_asr)

        # 步骤 2
        grp_llm = QGroupBox("2. LLM 意图提取")
        lyt_llm = QVBoxLayout(grp_llm)
        self.btn_llm = QPushButton("🧠 提取核心目标词")
        self.btn_llm.clicked.connect(self.test_llm)
        self.input_target = QLineEdit()
        self.input_target.setPlaceholderText("手动输入目标直接测视觉")
        lyt_llm.addWidget(self.btn_llm)
        lyt_llm.addWidget(self.input_target)
        ctrl_layout.addWidget(grp_llm)

        # 步骤 3
        grp_vlm = QGroupBox("3. VLM 视觉检测 (qwen3.6-flash)")
        lyt_vlm = QVBoxLayout(grp_vlm)
        self.btn_vlm = QPushButton("👁️ 检测图像中的目标")
        self.btn_vlm.clicked.connect(self.test_vlm)
        lyt_vlm.addWidget(self.btn_vlm)
        ctrl_layout.addWidget(grp_vlm)

        # 步骤 4
        grp_tts = QGroupBox("4. 一键执行")
        lyt_tts = QVBoxLayout(grp_tts)
        self.btn_auto = QPushButton("🚀 一键执行全流程 (语音->视觉)")
        self.btn_auto.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_auto.clicked.connect(self.run_full_pipeline)
        lyt_tts.addWidget(self.btn_auto)
        ctrl_layout.addWidget(grp_tts)

        # 日志区
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet("background-color: #1E1E1E; color: #00FFCC; font-family: Consolas;")
        ctrl_layout.addWidget(QLabel("系统运行日志:"))
        ctrl_layout.addWidget(self.log_box)

        layout.addLayout(ctrl_layout, 1)

    def log(self, text):
        self.log_box.append(f"[{time.strftime('%H:%M:%S')}] {text}")

    def load_image(self):
        if os.path.exists(IMAGE_PATH):
            self.base_img = cv2.imread(IMAGE_PATH)
            self.base_img = cv2.resize(self.base_img, (SCREEN_W, SCREEN_H))
            self.update_image_display(self.base_img)
        else:
            self.log(f"❌ 找不到图片: {IMAGE_PATH}")

    def update_image_display(self, cv_img):
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        qt_img = QImage(rgb_img.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        self.img_label.setPixmap(pixmap.scaled(self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # ---- 测试动作 ----
    def test_asr(self):
        self.btn_asr.setEnabled(False)
        self.asr_worker = ASRWorker()
        self.asr_worker.status_sig.connect(self.log)
        self.asr_worker.result_sig.connect(self.on_asr_done)
        self.asr_worker.error_sig.connect(self.on_error)
        self.asr_worker.finished.connect(lambda: self.btn_asr.setEnabled(True))
        self.asr_worker.start()

    def on_asr_done(self, text):
        self.log(f"✅ ASR 识别成功: {text}")
        self.input_asr.setText(text)
        if hasattr(self, 'auto_running') and self.auto_running:
            self.test_llm()

    def test_llm(self):
        text = self.input_asr.text()
        if not text:
            self.log("⚠️ 请先获取语音文字或手动输入！")
            return
        self.btn_llm.setEnabled(False)
        self.log("🧠 正在提取意图...")
        self.llm_worker = LLMWorker(text)
        self.llm_worker.result_sig.connect(self.on_llm_done)
        self.llm_worker.error_sig.connect(self.on_error)
        self.llm_worker.finished.connect(lambda: self.btn_llm.setEnabled(True))
        self.llm_worker.start()

    def on_llm_done(self, keyword):
        self.log(f"✅ LLM 提取成功: {keyword}")
        self.input_target.setText(keyword)
        if hasattr(self, 'auto_running') and self.auto_running:
            self.test_vlm()

    def test_vlm(self):
        keyword = self.input_target.text()
        if not keyword:
            self.log("⚠️ 请先获取目标词！")
            return
        self.btn_vlm.setEnabled(False)
        self.log(f"👁️ VLM 正在寻找: {keyword}...")
        self.vlm_worker = VLMWorker(keyword)
        self.vlm_worker.result_sig.connect(self.on_vlm_done)
        self.vlm_worker.error_sig.connect(self.on_error)
        self.vlm_worker.finished.connect(lambda: self.btn_vlm.setEnabled(True))
        self.vlm_worker.start()

    def on_vlm_done(self, bbox_list):
        if not bbox_list:
            self.log("⚠️ 未在图中找到目标。")
            if hasattr(self, 'auto_running') and self.auto_running:
                self.play_tts("抱歉，我没有找到目标。")
                self.auto_running = False
            return

        self.log(f"✅ VLM 找到 {len(bbox_list)} 个目标，正在绘制...")
        draw_img = self.base_img.copy()
        
        for idx, item in enumerate(bbox_list):
            if "bbox_2d" not in item: continue
            
            # 4. 完全遵循你上传的 [x1, y1, x2, y2] 坐标映射规则
            x1_n, y1_n, x2_n, y2_n = item["bbox_2d"]
            label = item.get("label", self.input_target.text())

            x1 = int(x1_n * SCREEN_W / 1000)
            y1 = int(y1_n * SCREEN_H / 1000)
            x2 = int(x2_n * SCREEN_W / 1000)
            y2 = int(y2_n * SCREEN_H / 1000)

            cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(draw_img, f"{idx+1}.{label}", (x1, max(30, y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        self.update_image_display(draw_img)
        
        if hasattr(self, 'auto_running') and self.auto_running:
            self.play_tts(f"找到了 {len(bbox_list)} 个目标，已在左侧标出。")
            self.auto_running = False

    def play_tts(self, text):
        self.log(f"🔊 播报: {text}")
        self.tts_worker = TTSWorker(text)
        self.tts_worker.start()

    def run_full_pipeline(self):
        self.log("🚀 ==== 启动全自动流程 ====")
        self.auto_running = True
        self.input_asr.clear()
        self.input_target.clear()
        self.load_image() # 恢复原图
        self.test_asr() # 触发链式反应

    def on_error(self, msg):
        self.log(f"❌ 发生错误: {msg}")
        if hasattr(self, 'auto_running'):
            self.auto_running = False

if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    window = QwenTesterApp()
    window.show()
    sys.exit(app.exec())