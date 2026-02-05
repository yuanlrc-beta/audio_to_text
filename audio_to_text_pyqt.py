import sys
import os
import tempfile
import whisper
import time
import urllib.request
import hashlib
import io
from tqdm import tqdm
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit, QFileDialog, QProgressBar,
    QTreeWidget, QTreeWidgetItem, QRadioButton, QGroupBox, QSplitter,
    QMessageBox, QComboBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QStandardPaths
from PyQt6.QtGui import QFont, QPalette, QColor, QIcon
from moviepy.video.io.VideoFileClip import VideoFileClip

# 自定义tqdm进度条类，用于捕获下载进度
class LoggingTqdm(tqdm):
    def __init__(self, *args, log_signal=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_signal = log_signal
        self.last_log_time = 0
    
    def update(self, n=1):
        super().update(n)
        # 每500毫秒记录一次进度
        try:
            current_time = self.format_dict.get('elapsed', 0)
            if current_time - self.last_log_time >= 0.5 and self.log_signal:
                # 自己计算进度百分比，确保准确性
                if self.total > 0:
                    percent = (self.n / self.total) * 100
                else:
                    percent = 0.0
                
                speed = self.format_dict.get('rate', None)
                if speed is not None:
                    speed_mb = speed / (1024 * 1024)  # 转换为MB/s
                    self.log_signal.emit(f"模型下载进度: {percent:.1f}%，速度: {speed_mb:.2f} MB/s")
                    self.last_log_time = current_time
        except Exception as e:
            # 捕获并忽略可能的异常，确保程序不会崩溃
            if self.log_signal:
                self.log_signal.emit(f"进度更新时发生轻微错误: {str(e)}，但下载仍在继续...")

# 自定义下载函数，用于显示下载进度
def custom_download(url, root, in_memory, log_signal=None):
    os.makedirs(root, exist_ok=True)

    expected_sha256 = url.split("/")[-2]
    download_target = os.path.join(root, os.path.basename(url))

    if os.path.exists(download_target) and not os.path.isfile(download_target):
        raise RuntimeError(f"{download_target} exists and is not a regular file")

    if os.path.isfile(download_target):
        with open(download_target, "rb") as f:
            model_bytes = f.read()
        if hashlib.sha256(model_bytes).hexdigest() == expected_sha256:
            return model_bytes if in_memory else download_target
    else:
        if log_signal:
            log_signal.emit(f"{download_target} 存在但SHA256校验不匹配，重新下载...")

    if log_signal:
        log_signal.emit(f"开始下载模型文件: {os.path.basename(url)}")

    with urllib.request.urlopen(url) as source, open(download_target, "wb") as output:
        cl = source.info().get("Content-Length")
        total_size = int(cl) if cl else 0

        # 使用自定义tqdm进度条（无 Content-Length 时 total=0，进度条不显示百分比）
        with LoggingTqdm(
            total=total_size,
            unit="iB",
            unit_scale=True,
            unit_divisor=1024,
            log_signal=log_signal
        ) as loop:
            while True:
                buffer = source.read(8192)
                if not buffer:
                    break
                output.write(buffer)
                loop.update(len(buffer))

    # 验证下载文件的SHA256，使用文件流方式避免占用过多内存
    sha256_hash = hashlib.sha256()
    with open(download_target, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256_hash.update(chunk)
    if sha256_hash.hexdigest() != expected_sha256:
        raise RuntimeError(
            "模型已下载但SHA256校验不匹配。请重试加载模型。"
        )

    if log_signal:
        log_signal.emit("模型下载完成")
    
    # 根据in_memory参数决定返回内容
    if in_memory:
        with open(download_target, "rb") as f:
            model_bytes = f.read()
        return model_bytes
    else:
        return download_target

# 自定义模型加载函数
def custom_load_model(name, device=None, download_root=None, in_memory=False, log_signal=None):
    import torch
    from whisper import _MODELS, _ALIGNMENT_HEADS, Whisper, ModelDimensions

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if download_root is None:
        default = os.path.join(os.path.expanduser("~"), ".cache")
        download_root = os.path.join(os.getenv("XDG_CACHE_HOME", default), "whisper")

    if name in _MODELS:
        # 使用自定义下载函数
        checkpoint_file = custom_download(_MODELS[name], download_root, in_memory, log_signal)
        alignment_heads = _ALIGNMENT_HEADS[name]
    elif os.path.isfile(name):
        if in_memory:
            with open(name, "rb") as f:
                checkpoint_file = f.read()
        else:
            checkpoint_file = name
        alignment_heads = None
    else:
        raise RuntimeError(
            f"Model {name} not found; available models = {whisper.available_models()}"
        )

    with (
        io.BytesIO(checkpoint_file) if in_memory else open(checkpoint_file, "rb")
    ) as fp:
        kwargs = {"weights_only": True} if torch.__version__ >= "1.13" else {}
        checkpoint = torch.load(fp, map_location=device, **kwargs)
    del checkpoint_file

    dims = ModelDimensions(**checkpoint["dims"])
    model = Whisper(dims)
    model.load_state_dict(checkpoint["model_state_dict"])

    if alignment_heads is not None:
        model.set_alignment_heads(alignment_heads)

    return model.to(device)

def _get_transcribe_options(model_name, language_combo_index):
    """根据模型和语言返回 transcribe 参数字典，用于提升准确度。"""
    lang_map = (None, "zh", "en")
    language = lang_map[language_combo_index] if 0 <= language_combo_index < 3 else None
    options = {
        "fp16": False,
        "without_timestamps": True,
        "no_speech_threshold": 0.5,
        "logprob_threshold": -1.0,
        "verbose": True,
    }
    if language is not None:
        options["language"] = language
    if model_name == "small":
        options["temperature"] = 0.5
        options["initial_prompt"] = "这是一个语音识别任务。"
        options["best_of"] = 3
        options["beam_size"] = 5
    elif model_name == "medium":
        options["temperature"] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        options["initial_prompt"] = "以下是普通话语音识别结果。" if language == "zh" else "This is a speech recognition task."
        options["best_of"] = 5
        options["beam_size"] = 5
    else:
        options["temperature"] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        options["initial_prompt"] = "以下是普通话语音识别结果。" if language == "zh" else "This is a speech recognition task."
        options["best_of"] = 5
        options["beam_size"] = 5
    return options


class ExtractThread(QThread):
    """音频提取线程"""
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    text_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str, str)
    finished_signal = pyqtSignal()
    
    def __init__(self, file_path, is_single=False, model_name="medium", language_index=0):
        super().__init__()
        self.file_path = file_path
        self.is_single = is_single
        self.model_name = model_name
        self.language_index = language_index
        self.model = None
        
    def run(self):
        temp_audio = None
        try:
            # 更新进度：准备阶段
            if self.is_single:
                self.progress_signal.emit(10)
            
            self.log_signal.emit(f"开始处理文件: {self.file_path}")
            
            # 加载模型
            if self.model is None:
                self.log_signal.emit(f"正在加载语音识别模型: {self.model_name}...")
                self.log_signal.emit("如果是第一次使用，可能需要下载模型文件，请耐心等待...")
                self.model = custom_load_model(self.model_name, log_signal=self.log_signal)
                self.log_signal.emit("模型加载完成")
            
            # 检查文件类型
            ext = os.path.splitext(self.file_path)[1].lower()
            audio_path = self.file_path
            
            if ext in [".mp4", ".avi", ".mkv", ".flv", ".wmv"]:
                # 从视频中提取音频
                self.log_signal.emit(f"从视频中提取音频: {self.file_path}")
                
                # 更新进度：音频提取阶段
                if self.is_single:
                    self.progress_signal.emit(30)
                    
                video_clip = VideoFileClip(self.file_path)
                if video_clip.audio is None:
                    video_clip.close()
                    raise ValueError(f"该视频无音轨，无法提取: {self.file_path}")
                fd, temp_audio = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                try:
                    video_clip.audio.write_audiofile(temp_audio, codec="pcm_s16le")
                finally:
                    video_clip.close()
                audio_path = temp_audio
            else:
                # 直接使用音频文件
                if self.is_single:
                    self.progress_signal.emit(50)
            
            # 转文字
            self.log_signal.emit(f"开始语音识别: {audio_path}")
            
            # 更新进度：语音识别阶段
            if self.is_single:
                self.progress_signal.emit(60)
                
            transcribe_options = _get_transcribe_options(self.model_name, self.language_index)
            result = self.model.transcribe(audio_path, **transcribe_options)
            text = result["text"]
            
            # 更新进度：完成阶段
            if self.is_single:
                self.progress_signal.emit(100)
            
            # 发送结果
            if self.is_single:
                self.text_signal.emit(text)
            else:
                self.status_signal.emit(self.file_path, text)
                
            self.log_signal.emit(f"提取完成: {self.file_path}")
            
        except Exception as e:
            err_msg = str(e) if len(str(e)) < 200 else "操作失败，请查看运行日志"
            self.log_signal.emit(f"提取失败: {err_msg}")
            if self.is_single:
                self.progress_signal.emit(0)
        finally:
            # 删除临时文件
            if temp_audio and os.path.exists(temp_audio):
                try:
                    os.remove(temp_audio)
                except OSError:
                    pass
            self.finished_signal.emit()

class BatchExtractThread(QThread):
    """批量提取线程"""
    log_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str, str)
    finished_signal = pyqtSignal()
    
    def __init__(self, file_paths, save_dir, save_mode, model_name="medium", language_index=0):
        super().__init__()
        self.file_paths = file_paths
        self.save_dir = save_dir
        self.save_mode = save_mode
        self.model_name = model_name
        self.language_index = language_index
        self.model = None
        
    def run(self):
        try:
            self.log_signal.emit(f"开始批量提取，共 {len(self.file_paths)} 个文件")
            
            # 加载模型
            if self.model is None:
                self.log_signal.emit(f"正在加载语音识别模型: {self.model_name}...")
                self.log_signal.emit("如果是第一次使用，可能需要下载模型文件，请耐心等待...")
                self.model = custom_load_model(self.model_name, log_signal=self.log_signal)
                self.log_signal.emit("模型加载完成")
            os.makedirs(self.save_dir, exist_ok=True)
            merge_content = ""
            
            for i, file_path in enumerate(self.file_paths):
                filename = os.path.basename(file_path)
                self.status_signal.emit(file_path, "提取中 (10%)")
                
                try:
                    # 初始化变量
                    temp_audio = None
                    # 检查文件类型
                    ext = os.path.splitext(file_path)[1].lower()
                    audio_path = file_path
                    
                    if ext in [".mp4", ".avi", ".mkv", ".flv", ".wmv"]:
                        # 从视频中提取音频
                        self.log_signal.emit(f"从视频中提取音频: {file_path}")
                        self.status_signal.emit(file_path, "提取中 (30%)")
                        
                        video_clip = VideoFileClip(file_path)
                        if video_clip.audio is None:
                            video_clip.close()
                            raise ValueError(f"该视频无音轨，无法提取: {file_path}")
                        fd, temp_audio = tempfile.mkstemp(suffix=".wav")
                        os.close(fd)
                        try:
                            video_clip.audio.write_audiofile(temp_audio, codec="pcm_s16le")
                        finally:
                            video_clip.close()
                        audio_path = temp_audio
                    else:
                        self.status_signal.emit(file_path, "提取中 (50%)")
                    
                    # 转文字
                    self.log_signal.emit(f"开始语音识别: {file_path}")
                    self.status_signal.emit(file_path, "提取中 (60%)")
                    
                    transcribe_options = _get_transcribe_options(self.model_name, self.language_index)
                    result = self.model.transcribe(audio_path, **transcribe_options)
                    text = result["text"]
                    
                    # 保存结果
                    self.status_signal.emit(file_path, "保存中 (80%)")
                    
                    if self.save_mode == "single":
                        # 保存到单独文件
                        txt_filename = os.path.splitext(filename)[0] + ".txt"
                        save_path = os.path.join(self.save_dir, txt_filename)
                        with open(save_path, "w", encoding="utf-8") as f:
                            f.write(text)
                        self.log_signal.emit(f"文件保存到: {save_path}")
                    else:
                        # 合并到一个文件
                        merge_content += f"----------{filename}-----------\n"
                        merge_content += text + "\n\n"
                    
                    self.status_signal.emit(file_path, "已完成 (100%)")
                    self.log_signal.emit(f"提取完成: {file_path}")
                    
                except Exception as e:
                    self.status_signal.emit(file_path, "失败")
                    err_msg = str(e) if len(str(e)) < 200 else "操作失败"
                    self.log_signal.emit(f"提取失败: {file_path} - {err_msg}")
                finally:
                    # 删除临时文件
                    if temp_audio and os.path.exists(temp_audio):
                        try:
                            os.remove(temp_audio)
                        except OSError:
                            pass
            
            if self.save_mode == "merge":
                # 保存合并文件
                merge_file = os.path.join(self.save_dir, "合并结果.txt")
                with open(merge_file, "w", encoding="utf-8") as f:
                    f.write(merge_content)
                self.log_signal.emit(f"合并结果保存到: {merge_file}")
            
            self.log_signal.emit("批量提取完成")
            
        except Exception as e:
            err_msg = str(e) if len(str(e)) < 200 else "批量提取失败，请查看运行日志"
            self.log_signal.emit(f"批量提取失败: {err_msg}")
        finally:
            self.finished_signal.emit()

class AudioToTextApp(QMainWindow):
    """主应用窗口"""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("音频/视频转文字工具")
        self.setGeometry(100, 100, 1200, 800)
        
        # 设置暗黑主题
        self.setup_dark_theme()
        
        # 初始化UI
        self.init_ui()
        
        # 线程管理
        self.single_thread = None
        self.batch_thread = None
        
    def setup_dark_theme(self):
        """设置现代化暗黑主题"""
        app = QApplication.instance()
        palette = app.palette()
        
        # 定义现代化暗黑配色方案
        self.bg_color = QColor(26, 27, 30)        # 主背景色
        self.surface_color = QColor(35, 36, 40)   # 表面色
        self.card_color = QColor(42, 43, 47)      # 卡片色
        self.text_color = QColor(240, 240, 240)   # 文本色
        self.text_secondary = QColor(160, 160, 160) # 次要文本色
        self.primary_color = QColor(88, 101, 242) # 主色调（蓝色）
        self.secondary_color = QColor(234, 67, 53) # 次要色调（红色）
        self.accent_color = QColor(52, 168, 83)   # 强调色（绿色）
        self.border_color = QColor(60, 60, 60)    # 边框色
        self.hover_color = QColor(60, 60, 60)     # 悬停色
        
        # 设置颜色
        palette.setColor(QPalette.ColorRole.Window, self.bg_color)
        palette.setColor(QPalette.ColorRole.WindowText, self.text_color)
        palette.setColor(QPalette.ColorRole.Base, self.card_color)
        palette.setColor(QPalette.ColorRole.AlternateBase, self.card_color)
        palette.setColor(QPalette.ColorRole.ToolTipBase, self.card_color)
        palette.setColor(QPalette.ColorRole.ToolTipText, self.text_color)
        palette.setColor(QPalette.ColorRole.Text, self.text_color)
        palette.setColor(QPalette.ColorRole.Button, self.surface_color)
        palette.setColor(QPalette.ColorRole.ButtonText, self.text_color)
        palette.setColor(QPalette.ColorRole.BrightText, self.secondary_color)
        palette.setColor(QPalette.ColorRole.Link, self.primary_color)
        palette.setColor(QPalette.ColorRole.Highlight, self.primary_color)
        palette.setColor(QPalette.ColorRole.HighlightedText, self.text_color)
        
        app.setPalette(palette)
        
        # 设置全局样式表
        style_sheet = """
            /* 全局样式 */
            QWidget {
                background-color: %s; 
                color: %s;
                font-family: 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, 'Open Sans', 'Helvetica Neue', sans-serif;
            }
            
            /* 按钮样式 */
            QPushButton {
                background-color: %s;
                color: %s;
                border: 1px solid %s;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 500;
                font-size: 14px;
            }
            
            QPushButton:hover {
                background-color: %s;
                border-color: %s;
            }
            
            QPushButton:pressed {
                background-color: %s;
                color: white;
            }
            
            /* 强调按钮（主操作） */
            QPushButton[buttonType="primary"] {
                background-color: %s;
                color: white;
                border: none;
            }
            
            QPushButton[buttonType="primary"]:hover {
                background-color: %s;
            }
            
            /* 次要按钮 */
            QPushButton[buttonType="secondary"] {
                background-color: %s;
                color: white;
                border: none;
            }
            
            QPushButton[buttonType="secondary"]:hover {
                background-color: %s;
            }
            
            /* 输入框样式 */
            QLineEdit {
                background-color: %s;
                color: %s;
                border: 1px solid %s;
                border-radius: 6px;
                padding: 8px 12px;
                font-size: 14px;
            }
            
            QLineEdit:focus {
                border-color: %s;
                outline: none;
            }
            
            /* 标签样式 */
            QLabel {
                color: %s;
                font-size: 14px;
            }
            
            /* 分组框样式 */
            QGroupBox {
                border: 1px solid %s;
                margin: 15px;
                padding: 15px;
            }
            
            QGroupBox::title {
                color: %s;
                font-weight: bold;
            }
            
            /* 进度条样式 */
            QProgressBar {
                background-color: %s;
                border: 1px solid %s;
                border-radius: 6px;
                height: 8px;
                text-align: center;
            }
            
            QProgressBar::chunk {
                background-color: %s;
                border-radius: 5px;
            }
            
            /* 树形视图样式 */
            QTreeWidget {
                background-color: %s;
                border: 1px solid %s;
                border-radius: 6px;
                alternate-background-color: %s;
            }
            
            QTreeWidget::item {
                height: 30px;
                border-bottom: 1px solid %s;
            }
            
            QTreeWidget::item:hover {
                background-color: %s;
            }
            
            QTreeWidget::item:selected {
                background-color: %s;
                color: white;
            }
            
            QTreeWidget::header {
                background-color: %s;
                border-bottom: 1px solid %s;
            }
            
            QTreeWidget::header-section {
                background-color: %s;
                color: %s;
                font-weight: 600;
                font-size: 13px;
                padding: 8px;
                border-right: 1px solid %s;
            }
            
            /* 单选按钮样式 */
            QRadioButton {
                color: %s;
                font-size: 14px;
                margin: 5px 0;
            }
            
            QRadioButton::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid %s;
                border-radius: 9px;
                background-color: %s;
            }
            
            QRadioButton::indicator:checked {
                background-color: %s;
                border-color: %s;
            }
            
            /* 文本编辑框样式 */
            QTextEdit {
                background-color: %s;
                color: %s;
                border: 1px solid %s;
                border-radius: 6px;
                padding: 10px;
                font-size: 14px;
            }
            
            /* 日志面板样式（通过 objectName 匹配） */
            QGroupBox#logGroup QTextEdit {
                font-size: 11px;
                color: #4CAF50;
            }
            
            /* 分割器样式 */
            QSplitter {
                background-color: %s;
            }
            
            QSplitter::handle {
                background-color: %s;
                width: 3px;
                height: 3px;
            }
            
            QSplitter::handle:hover {
                background-color: %s;
            }
            
            /* 标签页样式 */
            QTabWidget::pane {
                border: 1px solid %s;
                border-radius: 8px;
                top: -1px;
                background-color: %s;
            }
            
            QTabBar::tab {
                background-color: %s;
                border: 1px solid %s;
                border-bottom-color: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                padding: 10px 20px;
                font-weight: 500;
                font-size: 14px;
            }
            
            QTabBar::tab:selected {
                background-color: %s;
                border-color: %s;
                border-bottom-color: %s;
            }
        """ % (self.bg_color.name(), 
                self.text_color.name(),
                self.surface_color.name(), self.text_color.name(), self.border_color.name(),
                self.hover_color.name(), self.primary_color.name(),
                self.primary_color.name(),
                self.secondary_color.name(), QColor(244, 81, 67).name(),
                self.primary_color.name(), QColor(108, 121, 252).name(),
                self.card_color.name(), self.text_color.name(), self.border_color.name(),
                self.primary_color.name(),
                self.text_color.name(),
                self.border_color.name(),
                self.text_color.name(),
                self.card_color.name(), self.border_color.name(),
                self.primary_color.name(),
                self.card_color.name(), self.border_color.name(), QColor(48, 49, 54).name(),
                self.border_color.name(),
                self.hover_color.name(),
                self.primary_color.name(),
                self.surface_color.name(), self.border_color.name(),
                self.surface_color.name(), self.text_color.name(), self.border_color.name(),
                self.text_color.name(),
                self.border_color.name(), self.card_color.name(),
                self.primary_color.name(), self.primary_color.name(),
                self.card_color.name(), self.text_color.name(), self.border_color.name(),
                self.bg_color.name(),
                self.border_color.name(),
                self.primary_color.name(),
                self.border_color.name(), self.surface_color.name(),
                self.surface_color.name(), self.border_color.name(),
                self.card_color.name(), self.border_color.name(), self.card_color.name())
        
        app.setStyleSheet(style_sheet)
        
    def init_ui(self):
        """初始化UI"""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # 识别设置（单个与批量共用，置于顶部）
        setting_group = QGroupBox("识别设置")
        setting_layout = QHBoxLayout()
        setting_layout.setSpacing(15)
        setting_layout.setContentsMargins(15, 10, 15, 10)
        self.model_label = QLabel("模型大小:")
        self.model_label.setMinimumWidth(70)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["small（约244M，速度快）", "medium（约769M，平衡）", "large-v3（约1.5B，高精度）"])
        self.model_combo.setCurrentIndex(1)
        self.model_combo.setToolTip("模型越大识别越准，但占用显存更多、速度更慢")
        self.language_label = QLabel("语言:")
        self.language_label.setMinimumWidth(50)
        self.language_combo = QComboBox()
        self.language_combo.addItems(["自动检测", "中文", "English"])
        self.language_combo.setToolTip("已知语言时指定可提升准确度")
        setting_layout.addWidget(self.model_label)
        setting_layout.addWidget(self.model_combo)
        setting_layout.addWidget(self.language_label)
        setting_layout.addWidget(self.language_combo)
        setting_layout.addStretch()
        setting_group.setLayout(setting_layout)
        main_layout.addWidget(setting_group)
        
        # 创建标签页
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget, 1)
        
        # 创建单个提取页面
        self.single_page = QWidget()
        self.init_single_page()
        self.tab_widget.addTab(self.single_page, "单个提取")
        
        # 创建批量提取页面
        self.batch_page = QWidget()
        self.init_batch_page()
        self.tab_widget.addTab(self.batch_page, "批量提取")
        
    def init_single_page(self):
        """初始化单个提取页面"""
        layout = QVBoxLayout(self.single_page)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 文件选择区域
        file_group = QGroupBox("文件选择")
        file_layout = QHBoxLayout()
        file_layout.setSpacing(10)
        file_layout.setContentsMargins(15, 15, 15, 15)
        
        self.single_file_label = QLabel("选择文件:")
        self.single_file_label.setMinimumWidth(80)
        self.single_file_edit = QLineEdit()
        self.single_browse_btn = QPushButton("浏览")
        self.single_browse_btn.setMinimumWidth(80)
        self.single_browse_btn.clicked.connect(self.browse_single_file)
        
        file_layout.addWidget(self.single_file_label)
        file_layout.addWidget(self.single_file_edit)
        file_layout.addWidget(self.single_browse_btn)
        file_group.setLayout(file_layout)
        
        # 操作区域
        action_layout = QHBoxLayout()
        action_layout.setSpacing(10)
        
        self.single_extract_btn = QPushButton("一键提取")
        self.single_extract_btn.setObjectName("extractBtn")
        self.single_extract_btn.setProperty("buttonType", "primary")
        self.single_extract_btn.setMinimumWidth(120)
        self.single_extract_btn.clicked.connect(self.start_single_extract)
        
        self.single_save_btn = QPushButton("保存文本")
        self.single_save_btn.setObjectName("saveBtn")
        self.single_save_btn.setProperty("buttonType", "secondary")
        self.single_save_btn.setMinimumWidth(120)
        self.single_save_btn.clicked.connect(self.save_single_text)
        
        action_layout.addWidget(self.single_extract_btn)
        action_layout.addWidget(self.single_save_btn)
        action_layout.addStretch()
        
        # 进度条
        self.single_progress = QProgressBar()
        self.single_progress.setValue(0)
        
        # 内容区域
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(5)
        
        # 提取结果
        result_group = QGroupBox("提取结果")
        result_layout = QVBoxLayout()
        result_layout.setContentsMargins(10, 10, 10, 10)
        self.text_output = QTextEdit()
        self.text_output.setReadOnly(False)
        self.text_output.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        result_layout.addWidget(self.text_output)
        result_group.setLayout(result_layout)
        
        # 运行日志
        log_group = QGroupBox("运行日志")
        log_group.setObjectName("logGroup")
        log_layout = QVBoxLayout()
        log_layout.setContentsMargins(10, 10, 10, 10)
        self.single_log_text = QTextEdit()
        self.single_log_text.setReadOnly(True)
        self.single_log_text.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        log_layout.addWidget(self.single_log_text)
        log_group.setLayout(log_layout)
        
        splitter.addWidget(result_group)
        splitter.addWidget(log_group)
        splitter.setSizes([700, 700])
        
        # 添加到主布局
        layout.addWidget(file_group)
        layout.addLayout(action_layout)
        layout.addWidget(self.single_progress)
        layout.addWidget(splitter, 1)
    def init_batch_page(self):
        """初始化批量提取页面"""
        layout = QVBoxLayout(self.batch_page)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 顶部并行区域（文件选择 + 保存设置）
        top_layout = QHBoxLayout()
        top_layout.setSpacing(15)
        
        # 文件选择区域
        file_group = QGroupBox("文件选择")
        file_layout = QVBoxLayout()
        file_layout.setSpacing(10)
        file_layout.setContentsMargins(15, 15, 15, 15)
        
        file_label_layout = QHBoxLayout()
        self.batch_file_label = QLabel("选择文件:")
        self.batch_file_label.setMinimumWidth(80)
        self.batch_file_edit = QLineEdit()
        self.batch_browse_btn = QPushButton("浏览")
        self.batch_browse_btn.setMinimumWidth(80)
        self.batch_browse_btn.clicked.connect(self.browse_batch_files)
        
        file_label_layout.addWidget(self.batch_file_label)
        file_label_layout.addWidget(self.batch_file_edit)
        file_label_layout.addWidget(self.batch_browse_btn)
        
        file_layout.addLayout(file_label_layout)
        file_group.setLayout(file_layout)
        file_group.setMinimumWidth(400)
        
        # 保存设置区域
        save_group = QGroupBox("保存设置")
        save_layout = QVBoxLayout()
        save_layout.setSpacing(15)
        save_layout.setContentsMargins(15, 15, 15, 15)
        
        # 保存目录
        dir_layout = QHBoxLayout()
        dir_layout.setSpacing(10)
        
        self.save_dir_label = QLabel("保存目录:")
        self.save_dir_label.setMinimumWidth(80)
        self.save_dir_edit = QLineEdit()
        self.save_dir_browse_btn = QPushButton("选择目录")
        self.save_dir_browse_btn.setMinimumWidth(80)
        self.save_dir_browse_btn.clicked.connect(self.browse_save_dir)
        
        dir_layout.addWidget(self.save_dir_label)
        dir_layout.addWidget(self.save_dir_edit)
        dir_layout.addWidget(self.save_dir_browse_btn)
        
        # 保存方式
        mode_layout = QHBoxLayout()
        mode_layout.setSpacing(15)
        
        self.save_mode_label = QLabel("保存方式:")
        self.save_mode_label.setMinimumWidth(80)
        
        self.radio_single = QRadioButton("保存到单独文件")
        self.radio_single.setChecked(True)
        self.radio_single.setMinimumWidth(150)
        self.radio_merge = QRadioButton("合并到一个文件")
        self.radio_merge.setMinimumWidth(150)
        
        mode_layout.addWidget(self.save_mode_label)
        mode_layout.addWidget(self.radio_single)
        mode_layout.addWidget(self.radio_merge)
        mode_layout.addStretch()
        
        save_layout.addLayout(dir_layout)
        save_layout.addLayout(mode_layout)
        save_group.setLayout(save_layout)
        save_group.setMinimumWidth(400)
        
        # 添加到顶部并行布局
        top_layout.addWidget(file_group)
        top_layout.addWidget(save_group)
        
        # 提取按钮
        btn_layout = QHBoxLayout()
        self.batch_extract_btn = QPushButton("一键提取")
        self.batch_extract_btn.setObjectName("batchExtractBtn")
        self.batch_extract_btn.setProperty("buttonType", "primary")
        self.batch_extract_btn.setMinimumWidth(120)
        self.batch_extract_btn.clicked.connect(self.start_batch_extract)
        btn_layout.addWidget(self.batch_extract_btn)
        btn_layout.addStretch()
        
        # 内容区域
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setHandleWidth(5)
        
        # 提取状态
        status_group = QGroupBox("提取状态")
        status_layout = QVBoxLayout()
        status_layout.setContentsMargins(10, 10, 10, 10)
        
        self.status_tree = QTreeWidget()
        self.status_tree.setHeaderLabels(["文件名", "状态"])
        self.status_tree.setColumnWidth(0, 600)
        self.status_tree.setColumnWidth(1, 200)
        status_layout.addWidget(self.status_tree)
        status_group.setLayout(status_layout)
        
        # 运行日志
        log_group = QGroupBox("运行日志")
        log_group.setObjectName("logGroup")
        log_layout = QVBoxLayout()
        log_layout.setContentsMargins(10, 10, 10, 10)
        self.batch_log_text = QTextEdit()
        self.batch_log_text.setReadOnly(True)
        self.batch_log_text.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        log_layout.addWidget(self.batch_log_text)
        log_group.setLayout(log_layout)
        
        splitter.addWidget(status_group)
        splitter.addWidget(log_group)
        splitter.setSizes([1000, 300])
        
        # 添加到主布局
        layout.addLayout(top_layout)
        layout.addLayout(btn_layout)
        layout.addWidget(splitter, 1)
        
    def browse_single_file(self):
        """浏览单个文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择音频/视频文件", 
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation),
            "音频/视频文件 (*.mp3 *.wav *.mp4 *.avi *.mkv *.flv *.wmv);;所有文件 (*.*)"
        )
        if file_path:
            self.single_file_edit.setText(file_path)
            self.log(f"选择文件: {file_path}", "single")
    
    def browse_batch_files(self):
        """浏览多个文件"""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "选择音频/视频文件", 
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation),
            "音频/视频文件 (*.mp3 *.wav *.mp4 *.avi *.mkv *.flv *.wmv);;所有文件 (*.*)"
        )
        if file_paths:
            self.batch_file_edit.setText(";".join(file_paths))
            self.log(f"选择了 {len(file_paths)} 个文件", "batch")
            
            # 清空状态树
            self.status_tree.clear()
            
            # 添加文件到状态树
            for file_path in file_paths:
                filename = os.path.basename(file_path)
                item = QTreeWidgetItem([filename, "待提取"])
                item.setData(0, Qt.ItemDataRole.UserRole, file_path)
                self.status_tree.addTopLevelItem(item)
    
    def browse_save_dir(self):
        """浏览保存目录"""
        dir_path = QFileDialog.getExistingDirectory(
            self, "选择保存目录", 
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        )
        if dir_path:
            self.save_dir_edit.setText(dir_path)
            self.log(f"选择保存目录: {dir_path}", "batch")
    
    def save_single_text(self):
        """保存文本"""
        content = self.text_output.toPlainText()
        if not content.strip():
            QMessageBox.warning(self, "警告", "没有文本内容可保存")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存文本", 
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation),
            "文本文件 (*.txt);;所有文件 (*.*)"
        )
        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(content)
                self.log(f"文本已保存到: {file_path}", "single")
                QMessageBox.information(self, "成功", "文本保存成功")
            except Exception as e:
                self.log(f"保存失败: {str(e)}", "single")
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")
    
    def start_single_extract(self):
        """开始单个提取"""
        file_path = self.single_file_edit.text().strip()
        if not file_path:
            QMessageBox.warning(self, "警告", "请选择要提取的文件")
            return
        
        # 检查线程是否在运行
        if self.single_thread and self.single_thread.isRunning():
            QMessageBox.warning(self, "警告", "单个提取任务正在进行中")
            return
        
        # 开始提取
        self.single_extract_btn.setEnabled(False)
        self.text_output.clear()
        self.single_progress.setValue(0)
        self.single_log_text.append("正在加载模型，请稍候...")
        
        model_names = ["small", "medium", "large-v3"]
        model_name = model_names[self.model_combo.currentIndex()]
        language_index = self.language_combo.currentIndex()
        self.single_thread = ExtractThread(file_path, is_single=True, model_name=model_name, language_index=language_index)
        self.single_thread.log_signal.connect(lambda msg: self.log(msg, "single"))
        self.single_thread.progress_signal.connect(self.single_progress.setValue)
        self.single_thread.text_signal.connect(self.text_output.setPlainText)
        self.single_thread.finished_signal.connect(self.on_single_finished)
        
        self.single_thread.start()
    
    def start_batch_extract(self):
        """开始批量提取"""
        file_paths = [p.strip() for p in self.batch_file_edit.text().strip().split(";") if p.strip()]
        if not file_paths:
            QMessageBox.warning(self, "警告", "请选择要提取的文件")
            return
        
        save_dir = self.save_dir_edit.text().strip()
        if not save_dir:
            QMessageBox.warning(self, "警告", "请选择保存目录")
            return
        
        # 检查线程是否在运行
        if self.batch_thread and self.batch_thread.isRunning():
            QMessageBox.warning(self, "警告", "批量提取任务正在进行中")
            return
        
        # 获取保存模式
        save_mode = "single" if self.radio_single.isChecked() else "merge"
        
        # 开始批量提取
        self.batch_extract_btn.setEnabled(False)
        self.batch_log_text.append("正在加载模型，请稍候...")
        
        model_names = ["small", "medium", "large-v3"]
        model_name = model_names[self.model_combo.currentIndex()]
        language_index = self.language_combo.currentIndex()
        self.batch_thread = BatchExtractThread(file_paths, save_dir, save_mode, model_name=model_name, language_index=language_index)
        self.batch_thread.log_signal.connect(lambda msg: self.log(msg, "batch"))
        self.batch_thread.status_signal.connect(self.update_batch_status)
        self.batch_thread.finished_signal.connect(self.on_batch_finished)
        
        self.batch_thread.start()
    
    def on_single_finished(self):
        """单个提取任务结束，恢复按钮状态"""
        self.single_extract_btn.setEnabled(True)

    def on_batch_finished(self):
        """批量提取任务结束，恢复按钮状态"""
        self.batch_extract_btn.setEnabled(True)

    def update_batch_status(self, file_path, status):
        """更新批量提取状态（同一文件若多次添加则全部更新）"""
        filename = os.path.basename(file_path)
        for i in range(self.status_tree.topLevelItemCount()):
            item = self.status_tree.topLevelItem(i)
            if item.data(0, Qt.ItemDataRole.UserRole) == file_path:
                item.setText(0, filename)
                item.setText(1, status)
    
    def log(self, message, tab="single"):
        """记录日志（append 会自带换行，不再在 message 后加 \\n）"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        
        if tab == "single":
            self.single_log_text.append(log_message)
            self.single_log_text.verticalScrollBar().setValue(
                self.single_log_text.verticalScrollBar().maximum()
            )
        else:
            self.batch_log_text.append(log_message)
            self.batch_log_text.verticalScrollBar().setValue(
                self.batch_log_text.verticalScrollBar().maximum()
            )

def main():
    """主函数"""
    app = QApplication(sys.argv)
    window = AudioToTextApp()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()