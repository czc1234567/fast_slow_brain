# ai_workers.py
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

# API Key 全局配置
dashscope.api_key = "sk-e143e91c3aa54b8fa1a28276ec36f43e"
pygame.mixer.init()

class TTSWorker(QThread):
    finished_sig = Signal()
    error_sig = Signal(str)

    def __init__(self, text):
        super().__init__()
        self.text = text

    def run(self):
        try:
            result = SpeechSynthesizer.call(
                model='sambert-zhiwei-v1', text=self.text, sample_rate=16000, format='wav'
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

class ASRWorker(QThread):
    status_sig = Signal(str) 
    result_sig = Signal(str)
    error_sig = Signal(str)

    def run(self):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            self.status_sig.emit("🎤 调整环境底噪中...")
            r.adjust_for_ambient_noise(source, duration=1)
            self.status_sig.emit("🟢 请开始说话 (监听指令中...)")
            try:
                audio = r.listen(source, timeout=5, phrase_time_limit=10)
            except sr.WaitTimeoutError:
                self.error_sig.emit("录音超时") # 修改了这里，配合主程序的关键字
                return

        self.status_sig.emit("⏳ 正在请求 Qwen ASR...")
        wav_data = audio.get_wav_data(convert_rate=16000, convert_width=2)
        temp_wav = "temp_record.wav"
        with open(temp_wav, "wb") as f: 
            f.write(wav_data)
            
        try:
            recognition = Recognition(model='paraformer-realtime-v2', format='wav', sample_rate=16000, callback=None)
            result = recognition.call(temp_wav)
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
                
            if result.status_code == 200:
                sentences = result.get_sentence()
                # 💡 核心修复：增加判空保护！防止返回 None 导致崩溃
                if sentences is not None and len(sentences) > 0:
                    text = "".join([s.get('text', '') for s in sentences])
                    self.result_sig.emit(text)
                else:
                    # 如果返回空结果，发送“没听清”，主程序会自动静默重启麦克风
                    self.error_sig.emit("没听清") 
            else:
                self.error_sig.emit(result.message)
        except Exception as e:
            self.error_sig.emit(str(e))

class LLMWorker(QThread):
    result_sig = Signal(str)
    error_sig = Signal(str)

    def __init__(self, asr_text):
        super().__init__()
        self.asr_text = asr_text

    def run(self):
        prompt = f"""
        你是一个机器人指令解析专家。请从用户的语音中提取最适合给视觉大模型搜索的【目标物体描述短语】。
        【严格提取规则】：
        1. 必须保留物体的所有修饰词（颜色、状态、穿着、材质等）。
        2. 必须去掉【数量词】。
        3. 必须去掉动词和语气词（如“帮我找图片里的”、“拿走”）。
        4. 只输出最终的描述短语，绝对不要输出“提取结果：”等废话，不要标点。
        如果无法提取，输出"None"。
        语音："{self.asr_text}"
        """
        try:
            response = Generation.call(model='qwen-turbo', prompt=prompt)
            if response.status_code == 200:
                keyword = response.output.text.strip()
                keyword = keyword.replace('"', '').replace('。', '').replace('\n', '').replace('提取结果：', '').replace('提取结果:', '').strip()
                if keyword and keyword.lower() != "none":
                    self.result_sig.emit(keyword)
                else:
                    self.error_sig.emit("未能提取到有效实体词")
            else:
                self.error_sig.emit(response.message)
        except Exception as e:
            self.error_sig.emit(str(e))

class VLMWorker(QThread):
    result_sig = Signal(list)
    error_sig = Signal(str)

    # 修改：动态接收实时拍摄的图片路径
    def __init__(self, target_name, image_path):
        super().__init__()
        self.target_name = target_name
        self.image_path = image_path

    def run(self):
        prompt = f"""
检测图片中的所有【{self.target_name}】
只输出json，无多余文字，格式：
[{{"bbox_2d": [x1,y1,x2,y2], "label": "{self.target_name}"}}]
bbox_2d 为 0~1000 归一化坐标
        """.strip()
        messages = [{"role": "user", "content": [{"image": f"file://{self.image_path}"}, {"text": prompt}]}]
        try:
            response = MultiModalConversation.call(model="qwen3.6-flash", messages=messages, result_format="message")
            if response.status_code == 200:
                raw_content = response.output.choices[0].message.content[0]["text"]
                self.result_sig.emit(self.parse_content(raw_content))
            else:
                self.error_sig.emit(response.message)
        except Exception as e:
            self.error_sig.emit(str(e))

    def parse_content(self, text):
        try:
            json_match = re.search(r'```json\n(.*?)\n```', text, re.DOTALL)
            json_data = json_match.group(1).strip() if json_match else text.strip()
            bbox_list = json.loads(json_data)
            return bbox_list if isinstance(bbox_list, list) else []
        except:
            return []