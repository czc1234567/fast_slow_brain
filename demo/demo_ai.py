# demo_ai.py
import os
import time
import ctypes
import pygame
import speech_recognition as sr
import dashscope
import json
from dashscope import Generation
from dashscope.audio.asr import Recognition
from dashscope.audio.tts import SpeechSynthesizer
from PySide6.QtCore import QThread, Signal

dashscope.api_key = "sk-e143e91c3aa54b8fa1a28276ec36f43e"
pygame.mixer.init()

# ================= 屏蔽 ALSA 警告 =================
ERROR_HANDLER_FUNC = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
def py_error_handler(filename, line, function, err, fmt): pass
c_error_handler = ERROR_HANDLER_FUNC(py_error_handler)
try:
    asound = ctypes.cdll.LoadLibrary('libasound.so')
    asound.snd_lib_error_set_handler(c_error_handler)
except OSError:
    pass
# =================================================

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
                audio_file = "demo_reply.wav"
                with open(audio_file, 'wb') as f:
                    f.write(result.get_audio_data())
                pygame.mixer.music.load(audio_file)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                pygame.mixer.music.unload()
                if os.path.exists(audio_file):
                    os.remove(audio_file)
            self.finished_sig.emit()
        except Exception as e:
            self.error_sig.emit(f"语音播报失败: {str(e)}")

class DemoASRWorker(QThread):
    status_sig = Signal(str) 
    result_sig = Signal(str)
    error_sig = Signal(str)

    def run(self):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            self.status_sig.emit("🎤 调整环境底噪中...")
            r.adjust_for_ambient_noise(source, duration=0.5)
            self.status_sig.emit("🟢 我在听，请说话...")
            try:
                audio = r.listen(source, timeout=5, phrase_time_limit=8)
            except sr.WaitTimeoutError:
                self.error_sig.emit("录音超时，没听到声音")
                return
            except Exception as e:
                self.error_sig.emit(f"麦克风错误: {str(e)}")
                return

        self.status_sig.emit("⏳ 正在识别语音...")
        wav_data = audio.get_wav_data(convert_rate=16000, convert_width=2)
        temp_wav = "demo_temp.wav"
        with open(temp_wav, "wb") as f: f.write(wav_data)
            
        try:
            recognition = Recognition(model='paraformer-realtime-v2', format='wav', sample_rate=16000, callback=None)
            result = recognition.call(temp_wav)
            if os.path.exists(temp_wav): os.remove(temp_wav)
            
            if result.status_code == 200:
                sentences = result.get_sentence()
                if sentences:
                    text = "".join([s.get('text', '') for s in sentences])
                    self.result_sig.emit(text)
                else:
                    self.error_sig.emit("没听清")
            else:
                self.error_sig.emit("ASR 请求失败")
        except Exception as e:
            self.error_sig.emit(str(e))

class MasterLLMWorker(QThread):
    result_sig = Signal(str)
    error_sig = Signal(str)

    def __init__(self, asr_text):
        super().__init__()
        self.asr_text = asr_text

    def run(self):
        # 💡 核心修补：支持多轴字典 targets，并加入 go_preset 指令
        prompt = f"""
        你是一个具备高级“模糊语义理解”能力的机械臂中枢大脑。请根据用户的日常口语表达，推断其真实的控制意图。
        **请严格输出合法的 JSON，绝对不要包含 Markdown 标记或多余文字。**

        【指令分类与规则】：
        1. 多轴相对移动：{{"intent": "move", "targets": {{"X": 100.0, "Y": 20.0}}}} 
           - 提取用户提到的所有轴向和对应数值，放入 targets 字典。
           - 轴映射：前后对应X，左右对应Y，上下对应Z。
           - 符号映射：包含“正向、向上、向前、向左”为正数；“反向、向下、向后、向右”为负数。
           - 单位换算：换算为毫米(mm)。0.1米=100，2厘米=20。没提具体距离默认给 10 或 -10。

        2. 回到预设点：{{"intent": "go_preset", "target": "home" 或 "point2"}}
           - 触发词 "home"：回到原点、初始位置、复位、归位。
           - 触发词 "point2"：去点位2、第二个点、抬高观测点。

        3. 夹爪控制：{{"intent": "gripper", "action": "open" 或 "close"}} 
           - open：松开、张开、打开。
           - close：闭合、抓住、合上。

        4. 急停指令：{{"intent": "stop"}}
           - 触发词：停止、危险、别动。

        5. 无法识别：{{"intent": "unknown"}}
           - 完全无关的话或乱码。

        用户当前语音："{self.asr_text}"
        """
        try:
            response = Generation.call(model='qwen-turbo', prompt=prompt)
            if response.status_code == 200:
                self.result_sig.emit(response.output.text.strip().replace('```json', '').replace('```', ''))
            else:
                self.error_sig.emit(response.message)
        except Exception as e:
            self.error_sig.emit(str(e))