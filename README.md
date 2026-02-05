# 音频/视频转文字工具

基于 [OpenAI Whisper](https://github.com/openai/whisper) 的桌面端工具，支持将音频、视频文件转成文字，提供单个提取与批量提取，可选模型大小与语言以提升识别准确度。

## 环境要求

- **Python**：3.8 及以上
- **系统**：Windows / macOS / Linux
- **可选**：NVIDIA GPU + CUDA（用于加速识别，无 GPU 也可用 CPU 运行）
- **可选**：[FFmpeg](https://ffmpeg.org/)（处理视频时需安装，用于从视频中提取音频）

## 一键安装依赖

```bash
# 进入项目目录后执行
pip install -r requirements.txt
```

若使用 **NVIDIA GPU** 加速，建议先安装对应 CUDA 版本的 PyTorch，再安装其余依赖：

```bash
# 示例：CUDA 11.8（请根据本机 CUDA 版本选择）
# 见 https://pytorch.org/get-started/locally/
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 再安装本项目依赖
pip install -r requirements.txt
```

## 运行方式

```bash
python audio_to_text_pyqt.py
```

## 功能说明

- **单个提取**：选择单个音频/视频文件，一键转文字，可复制或保存为 txt。
- **批量提取**：多选文件，指定保存目录，支持「每个文件单独 txt」或「合并为一个 txt」。
- **识别设置**（窗口顶部）：
  - **模型大小**：small（快）/ medium（平衡）/ large-v3（高精度，显存约 10GB）。
  - **语言**：自动检测 / 中文 / English，已知语言时选择可减少错别字。

## 支持格式

- 音频：`.mp3`、`.wav`
- 视频：`.mp4`、`.avi`、`.mkv`、`.flv`、`.wmv`（需系统已安装 FFmpeg）

## 许可证

随项目代码一并发布的开源协议为准。
