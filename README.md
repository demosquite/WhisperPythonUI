# Whisper 批量字幕生成器 · 项目介绍

## 一句话概括

这是一个在 Windows 上运行的 **Faster-Whisper 图形化批量字幕生成工具**：用 Python 自带的 tkinter 写界面，复用 PotPlayer 里已下载的 Faster-Whisper-XXL 引擎和 Whisper 模型，把一批视频自动转成同目录同名的 `.srt` 字幕，PotPlayer 打开视频即可自动加载。

---

## 核心特点

| 能力 | 说明 |
| --- | --- |
| **批量拖入 / 多选** | 点「添加视频文件…」多选，或把视频、文件夹直接拖到配套的 bat 上；文件夹可含子文件夹；列表支持 Ctrl/Shift 多选、拖动框选、右键移除 |
| **智能跳过** | 已有字幕的视频自动跳过，可勾选“已有字幕也重新生成”强制重做；中途关窗或点停止，下次运行继续做剩下的 |
| **自动并行** | 「同时处理视频数」支持自动/1~4 个。可点「测试最佳并行数」，用当前模型对视频开头约 45 秒片段实测 1/2/3/4 并发，并结合显存峰值判断，选出本机最合适的并发数 |
| **不卡电脑** | 默认只跑 1 个任务；并行时每个引擎进程降为“低于普通”优先级，且每个视频独立调用引擎、质量不受并行影响 |
| **生成试看** | 用 ffmpeg 无损截取视频开头 N 分钟（默认 5 分钟）生成字幕到 `试看` 子文件夹，先确认效果再跑完整视频 |
| **模型灵活** | 默认读 PotPlayer 的 `Model` 目录，也可自选模型文件夹；自动列出真正含 `model.bin` 的模型（如 large-v3-turbo、tiny） |
| **参数齐全** | 六个选项卡（基础 / 解码 / 识别与VAD / 字幕排版 / 音频处理 / 高级），覆盖约 100 个引擎参数，附中文说明、取值范围校验和「恢复默认参数」「预览命令」 |
| **输出格式** | 支持 srt / vtt / lrc / txt / json / tsv / all，可自定义输出文件夹；默认输出到视频旁边 |
| **进度友好** | 顶部滚动进度条 + 底部总进度条；状态行只显示“正在生成 + 已用时”，多条并行时并列显示各任务已用时 |

---

## 运行依赖

- **系统**：Windows（用到 `ctypes.windll` 调整进程优先级、DPI 感知）
- **Python**：需带 tkinter（标准安装自带）；无第三方 Python 依赖
- **引擎**：`%APPDATA%\PotPlayerMini64\Engine\Faster-Whisper-XXL\faster-whisper-xxl.exe`（可在 PotPlayer 里用一次“生成字幕（Whisper）”自动下载）
- **模型**：`%APPDATA%\PotPlayerMini64\Model\faster-whisper-*`，目录内需有 `model.bin`
- **ffmpeg / ffprobe**：优先取 PATH，其次自动找引擎目录自带的（用于取视频时长、截取试看片段）
- **硬件建议**：源码默认 `cuda + int8`（GTX 1060 3GB 不支持 float16，int8 最稳）；显卡不可用可切 CPU

---

## 两种使用方式

**1. 图形界面（推荐）**

直接运行 `python whisper图形界面.py`，或双击同目录的 `拖入文件夹生成字幕.bat`。流程：添加视频 → 选模型和语言 → 点「开始生成字幕」。界面会自动把上次的选项、路径存到同目录 `设置.json`，引擎原始输出写到 `运行日志.log`。

**2. 命令行模式**（带任意 `-` 参数时自动进入）

```bash
python whisper图形界面.py "D:\视频" "D:\另一个视频.mp4" --lang en --model tiny --jobs 4
python whisper图形界面.py "D:\视频" --dry-run --limit 5      # 只看待处理列表
```

常用参数：`--model`、`--model-dir`、`--lang`（默认 auto）、`--device cuda|cpu`、`--compute`、`--task transcribe|translate`、`--formats srt vtt ...`、`--output-dir`、`--no-recursive`、`--no-skip` / `--force`、`--jobs`、`--extra "--参数 值 ..."`。

---

## 技术要点（给维护者 / 二次开发者）

- **结构**：`build_schema()` 用一份声明式参数表同时驱动 GUI 控件、默认值、取值范围校验和传给引擎的 CLI 参数；`transcribe_one()` 负责启动引擎子进程、流式读取输出并正则解析进度条（`xx% | done/total | elapsed<<remaining | speed`），同时写日志并按需估算进度。
- **并行安全**：`ProcRegistry` 统一登记所有引擎进程，点「停止」可一次全部结束；`_LOG_LOCK` 保证多线程追加同一日志不交叉。
- **智能旁路**：引擎退出码偶尔异常但字幕已完整写出时，以输出文件是否有内容为准；只有 10 字节 WEBVTT 头的空 vtt 判定为无语音。
- **内置自测入口**：`--selftest`、`--selftest-demo [文件 分钟]`、`--selftest-bench [文件]`，跑完输出 `SELFTEST_RESULT {...}` JSON，便于自动化验证。
- **可调常量**：文件顶部 `DEFAULT_MODEL / DEFAULT_LANG / DEFAULT_DEVICE / DEFAULT_COMPUTE` 以及 `SPEED_CALIB`、`MAX_JOBS` 等。

---

## 注意事项

- 人声分离（`mdx_kim2`）和说话人分离（pyannote）需要额外模型，离线环境下可能不可用，且显存占用较大。
- 试看和并行测试只会写临时目录或 `试看` 文件夹，不会改动原视频和已有字幕。

需要的话，我可以把这份介绍保存成 `README.md` 放进 `C:\TV\WhisperUI\`，或者整理成 Word 使用说明文档。
