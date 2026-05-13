#!/usr/bin/env python3
# -*-coding:utf8-*-
import os
import re
import json
import time
import pygame
import speech_recognition as sr
import dashscope
from dashscope import Generation, MultiModalConversation
from dashscope.audio.asr import Recognition
from dashscope.audio.tts import SpeechSynthesizer
from PySide6.QtCore import QThread, Signal

dashscope.api_key = "sk-e143e91c3aa54b8fa1a28276ec36f43e"
pygame.mixer.init()

class TTSWorker(QThread):
    finished_sig = Signal()
    error_sig = Signal(str)
    def __init__(self, text):
        super().__init__(); self.text = text
    def run(self):
        try:
            result = SpeechSynthesizer.call(model='sambert-zhiwei-v1', text=self.text, sample_rate=16000, format='wav')
            if result.get_audio_data() is not None:
                audio_file = f"qwen_reply_{time.time()}.wav" 
                with open(audio_file, 'wb') as f: f.write(result.get_audio_data())
                pygame.mixer.music.load(audio_file); pygame.mixer.music.play()
                while pygame.mixer.music.get_busy(): time.sleep(0.1)
                pygame.mixer.music.unload(); os.remove(audio_file)
            self.finished_sig.emit()
        except Exception as e: self.error_sig.emit(str(e))

class ASRWorker(QThread):
    status_sig = Signal(str); result_sig = Signal(str); error_sig = Signal(str)
    def run(self):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            self.status_sig.emit("🎤 调整环境底噪中..."); r.adjust_for_ambient_noise(source, duration=0.5)
            self.status_sig.emit("🟢 请开始说话 (监听指令中...)")
            try: audio = r.listen(source, timeout=5, phrase_time_limit=10)
            except sr.WaitTimeoutError: self.error_sig.emit("录音超时，未检测到声音"); return
        self.status_sig.emit("⏳ 正在请求 Qwen ASR...")
        wav_data = audio.get_wav_data(convert_rate=16000, convert_width=2); temp_wav = "temp_record.wav"
        with open(temp_wav, "wb") as f: f.write(wav_data)
        try:
            # 💡 修复：这里必须加上 callback=None，否则 SDK 会报错缺失参数
            recognition = Recognition(model='paraformer-realtime-v2', format='wav', sample_rate=16000, callback=None)
            result = recognition.call(temp_wav)
            if os.path.exists(temp_wav): os.remove(temp_wav)
            if result.status_code == 200 and result.get_sentence():
                self.result_sig.emit("".join([s.get('text', '') for s in result.get_sentence()]))
            else: self.error_sig.emit("没听清您说什么") 
        except Exception as e: self.error_sig.emit(str(e))

class LLMWorker(QThread):
    result_sig = Signal(str); error_sig = Signal(str)
    def __init__(self, prompt_text):
        super().__init__(); self.prompt_text = prompt_text
    def run(self):
        try:
            response = Generation.call(model='qwen-turbo', prompt=self.prompt_text)
            if response.status_code == 200 and response.output.text.strip():
                self.result_sig.emit(response.output.text.strip())
            else: self.error_sig.emit("未能提取到有效指令")
        except Exception as e: self.error_sig.emit(str(e))

class VLMWorker(QThread):
    result_sig = Signal(list); error_sig = Signal(str)
    def __init__(self, target_name, image_path):
        super().__init__(); self.target_name = target_name; self.image_path = image_path
    def run(self):
        prompt = f"检测图片中的所有【{self.target_name}】\n只输出json:[{{\"bbox_2d\": [x1,y1,x2,y2]}}]\nbbox_2d为0~1000归一化坐标"
        messages = [{"role": "user", "content": [{"image": f"file://{self.image_path}"}, {"text": prompt}]}]
        try:
            response = MultiModalConversation.call(model="qwen3.6-flash", messages=messages, result_format="message")
            if response.status_code == 200:
                raw_content = response.output.choices[0].message.content[0]["text"]
                match = re.search(r'\[.*\]', raw_content, re.DOTALL)
                self.result_sig.emit(json.loads(match.group(0)) if match else [])
            else: self.error_sig.emit(response.message)
        except Exception as e: self.error_sig.emit(str(e))

class SlowBrain:
    def __init__(self, ui_logger):
        self.log = ui_logger
        self.active_workers = [] # 防垃圾回收闪退
        # 🌟 恢复完整版高级提示词：支持模糊语意、盲操微调、预设点、安全审查
        self.system_prompt = """
        你是一个拥有机械臂的智能管家。请分析用户的指令，判断其【合理性】与【安全性】，并提取意图。
        
        【思考与安全逻辑】：
        1. 完整性：只说“拿一下”没说拿什么，或“往左”没说具体距离，设为 action="chat" 并追问。
        2. 安全性：没提到物体却要求“按压”是无意义的，设为 action="chat" 拒绝。
        3. 动作分类与参数：
           - "grasp": 抓取物体。需 "target":"物体名"。
           - "probe": 按压物体。需 "target":"物体名"。
           - "move": 相对空间微调。需 "targets":{"X":100,"Z":-20等}。换算为毫米。没给数字默认10。正向/向上/向前/向左为正。
           - "go_preset": 回预设位。需 "target_preset":"名称"(如原点,默认点，预设点)。
           - "gripper": 夹爪控制。需 "state":"open" 或 "close"。
           - "chat": 闲聊、追问、指令不全或拒绝操作。

        【严格规范】：输出必须是严格的 JSON。必须包含 "reply" 字段（20字内拟人化播报回复，不要标点以外的特殊符号）。
        
        示例：
        - 用户：“抬高20厘米” -> {"action":"move", "targets":{"Z":200}, "reply":"收到，正在向上抬高20厘米。"}
        - 用户：“抓起瓶子” -> {"action":"grasp", "target":"瓶子", "reply":"好的，去抓瓶子。"}
        - 用户：“那个...” -> {"action":"chat", "reply":"您想让我拿什么呢？"}
        """

    def _cleanup_workers(self):
        self.active_workers = [w for w in self.active_workers if w.isRunning()]

    def listen_voice(self, callback_text, callback_status, callback_error):
        self._cleanup_workers()
        worker = ASRWorker()
        worker.status_sig.connect(callback_status); worker.result_sig.connect(callback_text); worker.error_sig.connect(callback_error)
        self.active_workers.append(worker); worker.start()

    def start_voice_interaction(self, text, callback_intent):
        self._cleanup_workers()
        self.log("🧠 移交 LLM 提取意图与特征...")
        worker = LLMWorker(f"{self.system_prompt}\n用户输入: '{text}'")
        worker.result_sig.connect(lambda res: self._parse_llm(res, callback_intent))
        worker.error_sig.connect(lambda e: self.log(f"❌ LLM 错误: {e}"))
        self.active_workers.append(worker); worker.start()

    def _parse_llm(self, raw_text, callback):
        self.log(f"🔎 模型原始回复: {raw_text}") 
        try:
            match = re.search(r'\{.*\}', raw_text, re.DOTALL)
            if not match: return self.log("❌ 无法在模型回复中找到 JSON")
            data = json.loads(match.group(0)) 
            self.log(f"🎯 解析意图: {data.get('action')} - {data.get('reply')}")
            callback(data)
        except Exception as e: self.log(f"❌ 解析异常: {e}")

    def find_target_vision(self, target_name, image_path, callback_bbox):
        self._cleanup_workers()
        self.log(f"👁️ VLM 正在寻找: {target_name}")
        worker = VLMWorker(target_name, image_path)
        worker.result_sig.connect(callback_bbox)
        self.active_workers.append(worker); worker.start()

    def play_tts(self, text, callback=None):
        self._cleanup_workers()
        self.log(f"🔊 播报: {text}")
        worker = TTSWorker(text)
        if callback: worker.finished_sig.connect(callback)
        self.active_workers.append(worker); worker.start()