# 拾音 · TuneTrace

一个本地优先的音频转 MIDI 原型。网页负责显示、选声部和试听；旋律音符、速度与拍号由本机运行的 [MuScriptor](https://github.com/muscriptor/muscriptor) 模型识别。分析会先推测调性，再按小节显示旋律，并将音高移调到 C 调视图标出音符和级数，最后根据旋律推荐每小节和弦级数。

## 本地运行

需要 Python 3.10+。第一次使用需要联网安装程序并从 Hugging Face 下载模型权重。

1. 在 Hugging Face 接受所选模型的权重许可：[`small`](https://huggingface.co/MuScriptor/muscriptor-small)、[`medium`](https://huggingface.co/MuScriptor/muscriptor-medium) 或 [`large`](https://huggingface.co/MuScriptor/muscriptor-large)。
2. 在项目目录安装依赖、登录 Hugging Face 并启动本地服务：

   ```sh
   python3.10 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   hf auth login
   uvicorn server:app --host 127.0.0.1 --port 8766
   ```

3. 用浏览器打开 `http://127.0.0.1:8766`。在“吉他调音器”中点击“开始调音”并允许麦克风访问；或导入音频并点击“分析音频”。模型首次加载会下载权重，之后会使用本机缓存。

默认使用 `medium`（约 300M 参数）。改用更轻的 `small`，启动前运行 `export MUSCRIPTOR_MODEL=small`；`large`（约 1.3B 参数）识别质量更高，但需要更强的硬件。Apple Silicon 可用 MPS 加速。

音频只发送到本机 `127.0.0.1` 服务处理。识别结果会按乐器声部分轨，网页可切换声部试听。

## 直接试用模型

也可以先试用 [MuScriptor 官方网页](https://muscriptor.kyutai.org/)，无需改动本项目。上传音频会交给该网站处理；不要上传不愿分享的音频。

## 许可与限制

TuneTrace 代码使用 MIT License。MuScriptor 代码使用 MIT License，但模型权重使用 **CC BY-NC 4.0（非商业）**许可；使用模型权重前需要在 Hugging Face 接受许可。要把含模型推理的服务用于商业产品，需先取得权重的商业授权或换用允许商业使用的模型。

MuScriptor 是多乐器自动转录模型，适合复杂度高于单纯哼唱的音频，但密集编曲、混响和特殊音色仍可能识别错误。模型不输出力度。调性和和弦级数是基于识别音符的启发式推荐；单条旋律可能对应多种合理和声，建议试听后调整。当前网页可显示并播放所选声部，暂不导出 MIDI 文件或伴奏。
