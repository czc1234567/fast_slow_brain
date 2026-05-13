# demo_main.py
import sys
import json
import time
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QPushButton, QLabel, QTextEdit
from PySide6.QtCore import Qt, QThread

from demo_ai import DemoASRWorker, MasterLLMWorker, TTSWorker
from piper_sdk import C_PiperInterface

class PiperHeartbeat(QThread):
    def __init__(self, piper):
        super().__init__()
        self.piper = piper
        self.running = True
        self.target_pose = [0, 0, 0, 0, 0, 0] 
        self.target_gripper = 80000 # 80000为松开
        self.speed = 30

    def run(self):
        while self.running:
            p = [round(val * 1000) for val in self.target_pose]
            self.piper.MotionCtrl_2(0x01, 0x00, self.speed, 0x00) 
            self.piper.EndPoseCtrl(*p)
            self.piper.GripperCtrl(abs(self.target_gripper), 1000, 0x01, 0)
            time.sleep(0.005) 

class RealControlGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("语音控制多轴联动与坐标点测试")
        self.resize(600, 550)
        
        self.piper = None
        self.hb_thread = None
        self.active_threads = []
        
        self.setup_ui()
        self.init_hardware()

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.lbl_status = QLabel("硬件未连接")
        self.lbl_status.setStyleSheet("color: orange; font-size: 16px; font-weight: bold;")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.lbl_status)

        self.btn_test_gripper = QPushButton("🤏 测试夹爪 (纯硬件测试)")
        self.btn_test_gripper.setMinimumHeight(40)
        self.btn_test_gripper.setStyleSheet("font-size: 14px; background: #FF9800; color: white; font-weight: bold;")
        self.btn_test_gripper.clicked.connect(self.test_hardware_gripper)
        layout.addWidget(self.btn_test_gripper)

        self.btn_listen = QPushButton("🎤 点击开启语音")
        self.btn_listen.setMinimumHeight(80)
        self.btn_listen.setStyleSheet("font-size: 18px; background: #2196F3; color: white; font-weight: bold;")
        self.btn_listen.clicked.connect(self.trigger_voice_workflow)
        layout.addWidget(self.btn_listen)

        self.btn_stop = QPushButton("🛑 紧急制动")
        self.btn_stop.setMinimumHeight(50)
        self.btn_stop.setStyleSheet("font-size: 16px; background: #D32F2F; color: white; font-weight: bold;")
        self.btn_stop.clicked.connect(self.emergency_stop)
        layout.addWidget(self.btn_stop)

        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setStyleSheet("background: #1E1E1E; color: #AAA; font-size: 14px;")
        layout.addWidget(self.log_txt)

    def init_hardware(self):
        try:
            self.piper = C_PiperInterface("can2") 
            self.piper.ConnectPort()
            
            self.log("⏳ 正在唤醒电机与夹爪模块...")
            enable_flag = False
            timeout = 5
            start_time = time.time()
            
            while not enable_flag:
                if time.time() - start_time > timeout:
                    self.log("⚠️ 警告：底层电机使能超时，可能未完全就绪。")
                    break
                msgs = self.piper.GetArmLowSpdInfoMsgs()
                enable_flag = (msgs.motor_1.foc_status.driver_enable_status and 
                               msgs.motor_2.foc_status.driver_enable_status and 
                               msgs.motor_3.foc_status.driver_enable_status and 
                               msgs.motor_4.foc_status.driver_enable_status and 
                               msgs.motor_5.foc_status.driver_enable_status and 
                               msgs.motor_6.foc_status.driver_enable_status)
                
                self.piper.EnableArm(7)
                self.piper.GripperCtrl(0, 1000, 0x01, 0) 
                QApplication.processEvents() 
                time.sleep(0.5)

            self.hb_thread = PiperHeartbeat(self.piper)
            self.sync_now()
            self.hb_thread.start()
            
            self.lbl_status.setText("✅ 硬件已就绪 (CAN2)")
            self.lbl_status.setStyleSheet("color: #4CAF50; font-size: 16px; font-weight: bold;")
            self.log("✅ 机械臂与夹爪初始化成功！")
        except Exception as e:
            self.log(f"硬件连接失败: {e}")

    def sync_now(self):
        if not self.piper: return
        self.piper.GetArmStatus()
        p = self.piper.GetArmEndPoseMsgs().end_pose
        self.hb_thread.target_pose = [p.X_axis/1000.0, p.Y_axis/1000.0, p.Z_axis/1000.0, 
                                     p.RX_axis/1000.0, p.RY_axis/1000.0, p.RZ_axis/1000.0]

    def log(self, msg):
        self.log_txt.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        self.btn_listen.setText(msg) if "🎤" in msg or "🟢" in msg or "⏳" in msg else None

    def test_hardware_gripper(self):
        if not self.hb_thread:
            self.log("硬件未就绪！")
            return
        if self.hb_thread.target_gripper == 0:
            self.hb_thread.target_gripper = 80000 
            self.log("🔧 发送硬件指令：松开夹爪 (target_gripper = 80000)")
        else:
            self.hb_thread.target_gripper = 0
            self.log("🔧 发送硬件指令：闭合夹爪 (target_gripper = 0)")

    # ================= 语音闭环流程 =================
    def play_tts(self, text, callback=None):
        self.log(f"🔊 播报: {text}")
        tts = TTSWorker(text)
        if callback:
            tts.finished_sig.connect(callback)
        tts.start()
        self.active_threads.append(tts)

    def trigger_voice_workflow(self):
        self.btn_listen.setEnabled(False)
        self.play_tts("系统已就绪，请下达指令。", callback=self.start_recording)

    def start_recording(self):
        asr = DemoASRWorker()
        asr.status_sig.connect(self.log)
        asr.result_sig.connect(self.on_asr_done)
        asr.error_sig.connect(self.on_workflow_error)
        asr.start()
        self.active_threads.append(asr)

    def on_asr_done(self, text):
        self.log(f"🗣️ 听到: {text}")
        if any(w in text for w in ["停", "别动", "危险", "取消"]):
            self.emergency_stop()
            self.play_tts("已紧急停止。")
            self.reset_ui()
            return

        self.btn_listen.setText("🧠 AI 解析中...")
        llm = MasterLLMWorker(text)
        llm.result_sig.connect(self.dispatch_intent)
        llm.error_sig.connect(self.on_workflow_error)
        llm.start()
        self.active_threads.append(llm)

    def dispatch_intent(self, json_str):
        self.log(f"🤖 解析结果: {json_str}")
        try:
            data = json.loads(json_str)
            intent = data.get("intent")
            
            # 💡 分支1：多轴联动移动
            if intent == "move":
                targets = data.get("targets", {})
                if not targets:
                    self.play_tts("没听清具体的移动方向。")
                    self.reset_ui()
                    return

                msg_parts = []
                for axis, val in targets.items():
                    dir_str = "正向" if val > 0 else "反向"
                    unit_str = "毫米" if axis in ["X", "Y", "Z"] else "度"
                    msg_parts.append(f"{axis}轴{dir_str}移动{abs(val)}{unit_str}")
                
                msg = "好的，" + "，".join(msg_parts) + "。"
                self.execute_voice_motion_multi(targets)
                self.play_tts(msg)

            # 💡 分支2：绝对点位（回到原点/点位2）
            elif intent == "go_preset":
                target_name = data.get("target")
                if target_name == "home":
                    msg = "好的，正在返回初始原点。"
                elif target_name == "point2":
                    msg = "好的，正在前往预设点位2。"
                else:
                    msg = "未能识别具体点位。"
                
                self.execute_preset(target_name)
                self.play_tts(msg)
                
            elif intent == "gripper":
                action = data.get("action")
                is_open = str(action).lower() in ["open", "张开", "松开", "松手", "打开"]
                msg = "夹爪已松开" if is_open else "夹爪已闭合"
                self.execute_gripper(is_open)
                self.play_tts(msg)
                
            elif intent == "stop":
                self.emergency_stop()
                self.play_tts("已紧急停止。")
                self.reset_ui()
            else:
                self.play_tts("未识别到有效动作。")
                self.reset_ui()
                
        except Exception as e:
            self.log(f"解析失败: {e}")
            self.play_tts("指令解析出错。")
            self.reset_ui()

    # ================= 实际执行函数 =================
    
    # 执行多轴联动
    def execute_voice_motion_multi(self, targets):
        if self.hb_thread:
            self.sync_now() 
            mapping = {"X": 0, "Y": 1, "Z": 2, "RX": 3, "RY": 4, "RZ": 5}
            for axis, value in targets.items():
                axis_upper = axis.upper()
                if axis_upper in mapping:
                    idx = mapping[axis_upper]
                    self.hb_thread.target_pose[idx] += value
                    self.log(f"🚀 联动执行: {axis_upper} 轴偏移了 {value}")
        self.reset_ui()

    # 💡 执行返回官方测试的绝对点位
    def execute_preset(self, target_name):
        if self.hb_thread:
            if target_name == "home":
                # 官方初始点位
                pose = [55.0, 0.0, 206.0, 0.0, 85.0, 0.0] 
            elif target_name == "point2":
                # 官方点位2
                pose = [55.0, 0.0, 260.0, 0.0, 85.0, 0.0]
            else:
                return

            # 注意这里是直接赋值（绝对位置），而不是累加！
            self.hb_thread.target_pose = pose.copy()
            self.log(f"🏠 已执行: 机械臂前往绝对坐标 {pose}")
        self.reset_ui()

    def execute_gripper(self, is_open):
        if self.hb_thread:
            self.hb_thread.target_gripper = 80000 if is_open else 0
            status = "松开 (80000)" if is_open else "闭合 (0)"
            self.log(f"🤏 语音控制夹爪执行完毕: {status}")
        self.reset_ui()

    def emergency_stop(self):
        if self.hb_thread:
            self.sync_now()
            self.log("🚨🚨 急停触发！电机锁定当前位置。")

    def on_workflow_error(self, msg):
        self.log(f"⚠️ 错误: {msg}")
        if "超时" in msg or "没听清" in msg:
            self.play_tts("抱歉，没听清您的指令。")
        self.reset_ui()

    def reset_ui(self):
        self.btn_listen.setText("🎤 点击开启语音")
        self.btn_listen.setEnabled(True)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = RealControlGUI()
    win.show()
    sys.exit(app.exec())