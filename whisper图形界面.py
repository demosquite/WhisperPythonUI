# -*- coding: utf-8 -*-
"""
Whisper 批量字幕生成器（Faster-Whisper 的图形界面；默认复用本机已下载的引擎和模型，也可以自己指定模型文件夹）

两种用法：
  1) 双击 “拖入文件夹生成字幕.bat” → 打开窗口，点选参数后点“开始生成字幕”
     （也可以直接把多个视频文件一起拖到 bat 上）
  2) 命令行：python whisper_batch.py "D:\\视频" "D:\\另一个视频.mp4" --lang en --model tiny

特点：
  - 直接多选具体视频文件（也支持把文件夹拖到 bat 上，含子文件夹），自动找出没有字幕的逐个生成；列表里拖动可框选多项，右键移除选中
  - 同时处理视频数支持“自动”：可点“测试最佳并行数”，用当前模型对一小段视频实测 1/2/3/4 并发的速度和显存，挑出这台电脑最合适的同时处理数（换模型/换电脑可重测）
  - 默认只跑 1 个任务，不卡电脑；并行时每个引擎进程都被降为低于普通优先级，平时办公看视频照常用
  - 每个视频仍然独立调用同一个引擎、同样的模型和参数，并行只影响速度，不影响字幕质量
  - 已存在字幕的视频自动跳过；中途关掉窗口也没关系，下次再运行会接着做剩下的
  - 生成的 .srt 和视频放在同一目录、同名，PotPlayer 打开视频会自动加载
  - 可以先“生成试看”：只截取视频开头几分钟生成字幕，先看效果再处理完整视频
  - 模型文件夹可以自己选，不限于默认的引擎模型目录
  - 处理时两条进度条都在“往前走”：上面一条是当前视频的实际进度（引擎报的百分比/剩余时间/速度，并行时显示各任务进度），下面一条是整批总进度（已完成文件数 + 当前文件进度）
"""
import argparse
import codecs
import ctypes
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ------------------------- 可按需修改的默认设置 -------------------------
DEFAULT_MODEL = "large-v3-turbo"   # 用哪个模型（本机已有的：large-v3-turbo / tiny）
DEFAULT_LANG = "auto"              # auto=自动识别语言；英文视频可改成 "en"（略快、更稳）
DEFAULT_DEVICE = "cuda"            # cuda=显卡；cpu=处理器（显卡出问题时再用）
DEFAULT_COMPUTE = "int8"           # GTX 1060 3GB 用 int8 最稳（float16 在这张卡上不支持）
# -----------------------------------------------------------------------

APP_DIR = Path(os.environ.get("APPDATA", "")) / "PotPlayerMini64"
ENGINE = APP_DIR / "Engine" / "Faster-Whisper-XXL" / "faster-whisper-xxl.exe"
MODEL_DIR = APP_DIR / "Model"
SCRIPT_DIR = Path(__file__).resolve().parent

VIDEO_EXTS = {
    ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".ts", ".m4v", ".webm",
    ".rmvb", ".rm", ".mpg", ".mpeg", ".m2ts", ".mts", ".3gp", ".f4v", ".ogv", ".vob",
}
SUB_EXTS = {".srt", ".ass", ".ssa", ".vtt", ".smi", ".sup", ".sub"}
FORMAT_EXTS = {"srt": ".srt", "vtt": ".vtt", "lrc": ".lrc", "txt": ".txt", "text": ".txt", "json": ".json", "tsv": ".tsv"}
FORMAT_ORDER = ["srt", "vtt", "lrc", "txt", "json", "tsv", "all"]

LANG_CHOICES = [
    ("自动识别", "auto"), ("英语", "en"), ("中文", "zh"), ("日语", "ja"), ("韩语", "ko"),
    ("法语", "fr"), ("德语", "de"), ("西班牙语", "es"), ("俄语", "ru"), ("意大利语", "it"),
    ("葡萄牙语", "pt"), ("阿拉伯语", "ar"), ("泰语", "th"), ("越南语", "vi"), ("印地语", "hi"),
]
MODEL_LABELS = {
    "large-v3-turbo": "large-v3-turbo（推荐 · 更准确）",
    "tiny": "tiny（更快 · 约 5 倍速）",
}
GROUPS = ["基础", "解码", "识别与VAD", "字幕排版", "音频处理", "高级"]

# 估算进度用的平均速度（音频秒/实际秒）；只记录引擎自己报告的速度，不再用总耗时倒推（容易被中途停止/短测试带偏）
SPEED_CALIB = {"large-v3-turbo": 1.6, "tiny": 5.0, "_default": 1.5}
STARTUP_EST = 4.0   # 模型加载等启动耗时估计（秒）
NO_PROGRESS_FALLBACK = 25.0   # 引擎超过这么多秒还没输出任何真实进度，才启用估算进度兜底
MAX_JOBS = 4        # 同时处理视频数的上限（自动测试最多测到这里）
_LOG_LOCK = threading.Lock()   # 多个并行任务写同一个日志文件时的互斥锁


def setup_console():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def fmt_time(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def shorten(text, limit):
    if len(text) <= limit:
        return text
    left = limit // 2 - 1
    right = limit - limit // 2 - 2
    return text[:left] + "…" + text[-right:]


def natural_key(text):
    parts, buf = [], ""
    for ch in text.lower():
        if ch.isdigit():
            buf += ch
        else:
            if buf:
                parts.append((1, int(buf), ""))
                buf = ""
            parts.append((0, 0, ch))
    if buf:
        parts.append((1, int(buf), ""))
    return parts


def available_models(model_dir=None):
    """返回 {模型名: 目录}，只列出真正有 model.bin 的模型；model_dir 不传则用默认位置"""
    found = {}
    root = Path(model_dir) if model_dir else MODEL_DIR
    if root.is_dir():
        for d in root.iterdir():
            if d.is_dir() and d.name.startswith("faster-whisper-") and (d / "model.bin").is_file():
                found[d.name[len("faster-whisper-"):]] = d
    return found


def _tool_exe(name):
    """找一个命令行工具：先看 PATH，再看引擎目录自带的（不同电脑上没装 ffmpeg 也能用）"""
    exe = shutil.which(name)
    if exe:
        return exe
    try:
        cand = ENGINE.parent / (name + (".exe" if os.name == "nt" else ""))
        if cand.is_file():
            return str(cand)
    except Exception:
        pass
    return None


def probe_duration(video):
    """用 ffprobe 取视频时长（秒）；取不到返回 None"""
    exe = _tool_exe("ffprobe")
    if not exe:
        return None
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        r = subprocess.run(
            [exe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video)],
            capture_output=True, text=True, timeout=20, creationflags=flags,
        )
        val = (r.stdout or "").strip().splitlines()
        if val:
            return max(0.0, float(val[0]))
    except Exception:
        pass
    return None


def cut_clip(video, clip, seconds):
    """用 ffmpeg 无损截取视频开头 seconds 秒到 clip（不重新编码，很快）；成功返回 True"""
    exe = _tool_exe("ffmpeg")
    if not exe:
        return False
    try:
        if clip.exists():
            clip.unlink()
    except OSError:
        pass
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        r = subprocess.run(
            [exe, "-y", "-hide_banner", "-loglevel", "error", "-ss", "0", "-t", f"{seconds:.2f}", "-i", str(video),
             "-map", "0:v:0?", "-map", "0:a:0?", "-c", "copy", "-avoid_negative_ts", "make_zero", str(clip)],
            capture_output=True, text=True, timeout=600, creationflags=flags,
        )
        return r.returncode == 0 and clip.is_file() and clip.stat().st_size > 0
    except Exception:
        return False


def find_videos(folders, recursive):
    vids = []
    for folder in folders:
        p = Path(folder).expanduser()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            vids.append(p)
            continue
        if not p.is_dir():
            continue
        it = p.rglob("*") if recursive else p.glob("*")
        for f in it:
            try:
                if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                    vids.append(f)
            except OSError:
                pass
    seen, out = set(), []
    for v in vids:
        try:
            key = str(v.resolve()).lower()
        except OSError:
            key = str(v).lower()
        if key not in seen:
            seen.add(key)
            out.append(v.resolve())
    out.sort(key=lambda x: natural_key(str(x)))
    return out


def primary_ext(opts):
    formats = getattr(opts, "formats", None) or ["srt"]
    if "all" in formats:
        return ".srt"
    return FORMAT_EXTS.get(formats[0], ".srt")


def expected_outputs(video, opts):
    """返回 (输出目录, 主扩展名, 候选输出文件列表)"""
    out_dir = Path(opts.output_dir) if getattr(opts, "output_dir", None) else video.parent
    ext = primary_ext(opts)
    cands = [out_dir / (video.stem + ext)]
    if getattr(opts, "postfix", False):
        # 引擎加语言后缀时的命名：视频名_语言.srt（如 demo_en.srt），也兼容 视频名.en.srt
        for pattern in (video.stem + "_*" + ext, video.stem + ".*" + ext):
            try:
                for c in out_dir.glob(pattern):
                    if c not in cands:
                        cands.append(c)
            except OSError:
                pass
    return out_dir, ext, cands


def has_content(path):
    """输出文件里是否真的有内容（vtt 只有 10 字节的 WEBVTT 头不算）"""
    try:
        size = path.stat().st_size
    except OSError:
        return False
    return size > (10 if path.suffix.lower() == ".vtt" else 0)


# ======================================================================
#                     并行数：显存估算 + 本机实测
# ======================================================================
def gpu_memory_info():
    """返回显卡 (已用 MiB, 总量 MiB)；没有 nvidia-smi 或取不到返回 None"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        r = subprocess.run(
            [exe, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, creationflags=flags,
        )
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return None
        parts = lines[0].split(",")
        used, total = int(float(parts[0])), int(float(parts[1]))
        if total <= 0:
            return None
        return used, total
    except Exception:
        return None


def model_weight_mb(model_name, model_dir=None):
    """模型 model.bin 的大小（MB）；找不到返回 None"""
    root = Path(model_dir) if model_dir else MODEL_DIR
    try:
        f = root / f"faster-whisper-{model_name}" / "model.bin"
        if f.is_file():
            return f.stat().st_size / (1024 * 1024)
    except OSError:
        pass
    return None


def estimate_proc_vram_mb(opts):
    """估算单个引擎进程要占多少显存（MB）：固定开销 + 权重按 int8 折算再加推理缓冲。
    实测参考：GTX 1060 3GB 上 large-v3-turbo(int8) 约 1530MB，tiny(int8) 约 250~350MB。"""
    mb = model_weight_mb(getattr(opts, "model", ""), getattr(opts, "model_dir", None))
    if mb is None:
        return 1600.0
    return 450.0 + 0.68 * mb


def auto_jobs_heuristic(opts):
    """没做过实测时的保底估算：按当前空闲显存能放几个进程来定（最多 3，CPU 模式固定 1）"""
    if str(getattr(opts, "device", "cuda")).lower() == "cpu":
        return 1
    info = gpu_memory_info()
    if not info:
        return 1
    used, total = info
    free = max(0, total - used)
    per = max(256.0, estimate_proc_vram_mb(opts))
    jobs = int((free - 384) // per)
    return max(1, min(3, jobs))


def _norm_sig_path(value):
    s = str(value or "").strip()
    if not s:
        return ""
    try:
        return os.path.normcase(os.path.normpath(s))
    except Exception:
        return s


def normalize_jobs_sig(sig):
    """把签名里的大小写、斜杠写法统一掉，避免同一模型/目录因为写法不同而对不上"""
    parts = str(sig or "").split("|")
    if len(parts) != 4:
        return str(sig or "")
    return "|".join([parts[0].strip(), parts[1].strip().lower(), parts[2].strip().lower(),
                     _norm_sig_path(parts[3])])


def jobs_signature(opts):
    """并行测试结果对应的模型/设备组合；换了其中任何一项，旧测试结果就作废"""
    return normalize_jobs_sig("|".join([
        str(getattr(opts, "model", "") or ""),
        str(getattr(opts, "device", "cuda") or ""),
        str(getattr(opts, "compute", "int8") or ""),
        str(getattr(opts, "model_dir", "") or ""),
    ]))


def jobs_sig_map(settings_data):
    """所有模型/设备组合各自的并行测试记录：签名 -> 记录。
    不同模型的“最佳并行数”不一样，所以按签名分开存，换模型不会串用别家的结果。"""
    out = {}
    if not isinstance(settings_data, dict):
        return out
    m = settings_data.get("auto_jobs_by_sig")
    if isinstance(m, dict):
        for sig, rec in m.items():
            if isinstance(rec, dict) and rec.get("jobs"):
                key = normalize_jobs_sig(sig)
                rec = dict(rec)
                rec["sig"] = key
                out[key] = rec
    old = settings_data.get("auto_jobs")
    if isinstance(old, dict) and old.get("jobs") and old.get("sig"):
        key = normalize_jobs_sig(old["sig"])
        if key not in out:
            rec = dict(old)
            rec["sig"] = key
            out[key] = rec   # 兼容旧版只存了最近一条记录的设置
    return out


def find_jobs_record(settings_data, sig):
    """按签名取当前模型/设备对应的并行测试结果；没测过返回 None"""
    if not sig:
        return None
    rec = jobs_sig_map(settings_data).get(sig)
    if isinstance(rec, dict) and rec.get("jobs"):
        return rec
    return None


class DirIndex:
    """缓存每个目录下的文件，快速判断视频是否已有字幕"""

    def __init__(self):
        self._cache = {}

    def _list(self, parent):
        if parent not in self._cache:
            items = set()
            try:
                for f in parent.iterdir():
                    try:
                        if f.is_file() and f.suffix.lower() in SUB_EXTS and f.stat().st_size > 0:
                            items.add((f.stem.lower(), f.suffix.lower()))
                    except OSError:
                        pass
            except OSError:
                pass
            self._cache[parent] = items
        return self._cache[parent]

    def existing_sub(self, video, opts=None):
        stem = video.stem.lower()
        items = self._list(video.parent)
        for sub_ext in SUB_EXTS:
            if (stem, sub_ext) in items:
                return True
        if opts is not None and (getattr(opts, "output_dir", None) or getattr(opts, "postfix", False)):
            _, _, cands = expected_outputs(video, opts)
            for c in cands:
                if has_content(c):
                    return True
        return False


def should_skip(index, video, opts):
    if getattr(opts, "force", False):
        return False
    if not getattr(opts, "skip_existing", True):
        return False
    return index.existing_sub(video, opts)


def tail_hint(log_path, start_pos):
    """从日志新增部分里找一条有用的报错信息"""
    try:
        with open(log_path, "rb") as f:
            f.seek(start_pos)
            text = f.read().decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if any(k in ln for k in ("Error", "error", "Traceback", "Unable", "failed", "Failed", "RuntimeError", "ValueError")):
                return ln[:200]
        return lines[-1][:200] if lines else ""
    except OSError:
        return ""


def new_log_file():
    log_path = SCRIPT_DIR / "运行日志.log"
    try:
        log_path.write_text("", encoding="utf-8")
    except OSError:
        log_path = Path(tempfile.gettempdir()) / "whisper_batch_log.txt"
        try:
            log_path.write_text("", encoding="utf-8")
        except OSError:
            pass
    return log_path


def build_engine_cmd(video, opts):
    out_dir = str(opts.output_dir) if getattr(opts, "output_dir", None) else str(video.parent)
    model_dir = getattr(opts, "model_dir", None) or str(MODEL_DIR)
    cmd = [
        str(ENGINE), str(video),
        "--model", str(opts.model),
        "--model_dir", str(model_dir),
        "--output_dir", out_dir,
        "--output_format", *[str(f) for f in (getattr(opts, "formats", None) or ["srt"])],
        "--device", str(opts.device),
        "--compute_type", str(opts.compute),
    ]
    if getattr(opts, "task", "transcribe") != "transcribe":
        cmd += ["--task", str(opts.task)]
    if opts.lang and str(opts.lang).lower() != "auto":
        cmd += ["--language", str(opts.lang)]
    # 始终让引擎输出进度条（形如 42% | 12.5/30.0 | 00:05<<00:08 | 1.5 audio seconds/s），程序实时解析给界面用
    if "--print_progress" not in cmd and "-pp" not in cmd:
        cmd += ["--print_progress"]
    cmd += list(getattr(opts, "extra_args", None) or [])
    return cmd


PROGRESS_RE = re.compile(
    r"(\d{1,3})%\s*\|\s*([\d.]+)\s*/\s*([\d.]+)\s*\|\s*([\d:]+)\s*<<\s*([\d:]+)(?:\s*\|\s*([\d.]+)\s*audio seconds/s)?"
)


def parse_eta(text):
    try:
        total = 0
        for part in text.split(":"):
            total = total * 60 + int(part)
        return total
    except Exception:
        return None


def fmt_clock(sec):
    """秒数转 mm:ss 或 h:mm:ss"""
    return fmt_time(max(0, int(sec or 0)))


class ProcRegistry:
    """记录当前所有在跑的引擎子进程：并行时停止按钮可以一次全部结束，进程优先级统一降为低于普通"""

    def __init__(self):
        self._lock = threading.Lock()
        self._procs = set()

    def add(self, proc):
        with self._lock:
            self._procs.add(proc)
        lower_priority(proc)

    def discard(self, proc):
        with self._lock:
            self._procs.discard(proc)

    def kill_all(self):
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            try:
                if p.poll() is None:
                    p.kill()
            except Exception:
                pass


def lower_priority(proc):
    """降低引擎进程优先级（BELOW_NORMAL），处理时电脑更跟手"""
    try:
        ctypes.windll.kernel32.SetPriorityClass(int(proc._handle), 0x4000)
    except Exception:
        pass


def hint_from_lines(lines):
    """从某个任务最近的输出行里找一条有用的报错信息"""
    for ln in reversed(lines):
        if any(k in ln for k in ("Error", "error", "Traceback", "Unable", "failed", "Failed",
                                 "RuntimeError", "ValueError", "out of memory", "OutOfMemory", "CUDA")):
            return ln[:200]
    return lines[-1][:200] if lines else ""


def transcribe_one(video, opts, log_path, on_update=None, stop_event=None, proc_holder=None):
    """调用 Faster-Whisper-XXL 引擎处理一个视频，返回 (状态, 用时, 提示)
    状态：ok 成功 / empty 无语音 / fail 失败 / stopped 被手动停止
    on_update(info)：每 0.5 秒回调一次，info 含 elapsed / percent / done / total / eta / speed
    proc_holder：ProcRegistry 实例（并行时共用一个，停止时能一次结束所有进程）
    """
    out_dir, _, cands = expected_outputs(video, opts)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    if getattr(opts, "force", False):
        for c in cands:
            try:
                if c.exists():
                    c.unlink()
            except OSError:
                pass
    if stop_event is not None and stop_event.is_set():
        return "stopped", 0.0, ""

    cmd = build_engine_cmd(video, opts)

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"     # 只用本地模型，不联网检查更新
    env["PYTHONUTF8"] = "1"

    state = {"percent": None, "done": None, "total": None, "eta": None, "speed": None}
    duration = probe_duration(video) or 0.0
    speed_est = float(SPEED_CALIB.get(str(opts.model), SPEED_CALIB["_default"]))
    t0 = time.time()
    recent = []   # 本任务最近的输出行（并行时各记各的，互不干扰，用于失败时提报错）

    logf = open(log_path, "a", encoding="utf-8", errors="replace")
    with _LOG_LOCK:
        logf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} | {video} =====\n")
        logf.write("CMD: " + subprocess.list2cmdline(cmd) + "\n")
        logf.flush()
    popen_kw = {}
    if os.name == "nt":
        # CREATE_NO_WINDOW：不再弹出黑色的引擎控制台窗口，引擎进度输出直接由程序读取并显示在界面上
        popen_kw["creationflags"] = 0x08000000
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        env=env, cwd=str(ENGINE.parent), **popen_kw,
    )
    if proc_holder is not None:
        proc_holder.add(proc)
    else:
        lower_priority(proc)

    def _reader():
        """后台读取引擎输出：一边写入日志，一边解析进度条、记录最近输出"""
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        buf = ""
        # 必须用 read1（有多少读多少），不能用 read(4096)：后者要攒满 4096 字节或等进程结束才返回，
        # 引擎明明在实时输出进度，界面却会长时间不动、然后一下子跳一大截
        read_some = getattr(proc.stdout, "read1", proc.stdout.read)
        try:
            while True:
                chunk = read_some(4096)
                if not chunk:
                    break
                text = dec.decode(chunk)
                if not text:
                    continue
                with _LOG_LOCK:
                    logf.write(text)
                    logf.flush()
                buf += text
                parts = re.split(r"[\r\n]+", buf)
                buf = parts.pop()
                for line in parts:
                    s = line.strip()
                    if s:
                        recent.append(s)
                        if len(recent) > 240:
                            del recent[:120]
                    m = PROGRESS_RE.search(line)
                    if not m:
                        continue
                    state["percent"] = min(100, int(m.group(1)))
                    try:
                        state["done"] = float(m.group(2))
                        state["total"] = float(m.group(3))
                    except ValueError:
                        pass
                    state["eta"] = parse_eta(m.group(5))
                    if m.group(6):
                        try:
                            state["speed"] = float(m.group(6))
                        except ValueError:
                            pass
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    name = shorten(video.name, 44)
    while proc.poll() is None:
        time.sleep(0.5)
        if stop_event is not None and stop_event.is_set():
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            break
        info = dict(state)
        elapsed_now = time.time() - t0
        info["elapsed"] = elapsed_now
        info["duration"] = duration
        if isinstance(state.get("speed"), (int, float)) and 0.05 <= float(state["speed"]) <= 200:
            speed_est = float(state["speed"])   # 引擎报告的实时速度，后续估算兜底以它为准
        info["speed_est"] = round(speed_est, 3)
        if info["percent"] is None and duration > 0 and elapsed_now >= NO_PROGRESS_FALLBACK:
            # 兜底：引擎长时间一个进度都没吐时才按速度估算（正常几秒内就会有真实进度）
            done_est = max(0.0, elapsed_now - STARTUP_EST) * speed_est
            frac = min(0.97, done_est / duration)
            info["est_percent"] = round(frac * 100, 1)
            info["est_done"] = min(duration, done_est)
            info["est_eta"] = max(0.0, (duration - done_est) / max(speed_est, 0.05))
        if on_update is not None:
            on_update(info)
        else:
            pct = info.get("percent")
            if pct is None and "est_percent" in info:
                pct = f"约{info['est_percent']:.0f}%"
            pct = f" {pct}" if pct not in (None, "") else ""
            print(f"      正在转写：{name}{pct}  （已用 {fmt_time(info['elapsed'])}）", end="\r", flush=True)
    rc = proc.returncode
    reader.join(timeout=3)
    try:
        logf.close()
    except Exception:
        pass
    if proc_holder is not None:
        proc_holder.discard(proc)
    elapsed = time.time() - t0
    stopped = stop_event is not None and stop_event.is_set()
    last_speed = state.get("speed")
    if not stopped:
        # 只记录引擎自己报告的稳定速度（比“时长/总耗时”可靠：不会被模型加载耗时、中途停止或短测试带偏）
        if isinstance(last_speed, (int, float)) and 0.05 <= float(last_speed) <= 200:
            SPEED_CALIB[str(opts.model)] = round(float(last_speed), 3)
        elif last_speed is None and duration > 0 and elapsed > STARTUP_EST + 5:
            try:
                real_speed = duration / (elapsed - STARTUP_EST)
                if 0.2 <= real_speed <= 60:
                    SPEED_CALIB[str(opts.model)] = round(real_speed, 3)
            except Exception:
                pass
    if on_update is None:
        print(" " * 160, end="\r", flush=True)

    if stop_event is not None and stop_event.is_set():
        for c in cands:
            try:
                if c.exists() and c.stat().st_size == 0:
                    c.unlink()
            except OSError:
                pass
        return "stopped", elapsed, ""

    nonempty = [c for c in cands if has_content(c)]
    if nonempty:
        # 引擎退出时偶尔会返回异常退出码（但字幕已经完整写好），以输出文件为准
        return "ok", elapsed, ""
    zeros = [c for c in cands if c.exists()]
    if zeros:
        for c in zeros:
            try:
                c.unlink()
            except OSError:
                pass
        return "empty", elapsed, f"没有识别出语音（退出码 {rc}）"
    return "fail", elapsed, hint_from_lines(recent) or f"没有生成字幕文件（退出码 {rc}）"


BENCH_CLIP_SECONDS = 45.0   # 实测并行数时截取多长的片段（越短越快，45 秒足够看出启动+推理的整体差异）


def benchmark_jobs(sample_video, base_opts, log_path, stop_event=None, registry=None, on_progress=None, max_jobs=None):
    """用当前模型/参数对一小段视频实测 1、2、3、4 个同时处理，返回本机最佳并行数。
    - 每一档都完整跑 n 个引擎进程，比较“每秒能完成几个任务”的整体吞吐；
    - 显存不够放下一档时直接不测（避免把电脑拖卡或任务失败）；
    - 新一档要明显更快（默认 8%）才换，否则宁可少开。
    返回 dict：best / model / sig / clip_seconds / results / stopped
    """
    max_jobs = max(1, min(MAX_JOBS, int(max_jobs or MAX_JOBS)))

    def emit(text, pct=None):
        if on_progress is not None:
            try:
                on_progress(text, pct)
            except Exception:
                pass

    if registry is None:
        registry = ProcRegistry()
    duration = probe_duration(sample_video) or 0.0
    clip_seconds = min(BENCH_CLIP_SECONDS, duration) if duration > 0 else BENCH_CLIP_SECONDS
    clip_seconds = max(3.0, clip_seconds)
    tmp = Path(tempfile.mkdtemp(prefix="whisper_jobs_"))
    results, stopped = [], False
    try:
        clip = tmp / "sample.mkv"
        emit(f"正在截取测试片段（约 {clip_seconds:g} 秒）…")
        if not cut_clip(sample_video, clip, clip_seconds):
            raise RuntimeError("截取测试片段失败（需要 ffmpeg 可用，且视频能正常读取）")
        use_gpu = str(getattr(base_opts, "device", "cuda")).lower() != "cpu"
        idle_used = total_vram = None
        if use_gpu:
            time.sleep(0.4)
            info = gpu_memory_info()
            if info:
                idle_used, total_vram = info
        per_proc_mb = 0.0
        best_n, best_rate = 1, 0.0
        for n in range(1, max_jobs + 1):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            if n > 1 and results and not results[-1]["ok"]:
                emit(f"同时 {n - 1} 个时已有任务失败，不再往上试")
                break
            if results and use_gpu and idle_used is not None and total_vram and per_proc_mb > 0:
                if results[-1]["peak_mb"] + per_proc_mb > total_vram * 0.93:
                    emit(f"显存余量不足（当前峰值 {results[-1]['peak_mb']} / {total_vram} MB），不再试同时 {n} 个")
                    break
            emit(f"正在测试同时处理 {n} 个…")
            stage_pct = {}
            sampler = {"stop": False, "peak": 0}
            sampler_thread = None
            if use_gpu and total_vram:
                def _sample(smp=sampler):
                    while not smp["stop"]:
                        inf = gpu_memory_info()
                        if inf:
                            smp["peak"] = max(smp["peak"], inf[0])
                        time.sleep(0.25)
                sampler_thread = threading.Thread(target=_sample, daemon=True)
                sampler_thread.start()

            statuses = [None] * n

            def _job(j):
                run_dir = tmp / f"run_{n}_{j}"
                o = argparse.Namespace(**vars(base_opts))
                o.output_dir = str(run_dir)
                o.formats = ["srt"]
                o.postfix = False
                o.force = True
                o.skip_existing = False
                o.recursive = False

                def _upd(info, j=j):
                    p = info.get("percent")
                    if p is None:
                        p = info.get("est_percent") or 0.0
                    stage_pct[j] = float(p)
                    avg = sum(stage_pct.values()) / n
                    emit(f"正在测试同时处理 {n} 个… 本档进度约 {min(100.0, avg):.0f}%",
                         ((n - 1) + min(100.0, avg) / 100.0) / max_jobs * 100.0)

                try:
                    st, _, _ = transcribe_one(clip, o, log_path, on_update=_upd,
                                              stop_event=stop_event, proc_holder=registry)
                except Exception:
                    st = "fail"
                statuses[j] = st

            t0 = time.time()
            try:
                with ThreadPoolExecutor(max_workers=n) as ex:
                    list(ex.map(_job, range(n)))
            except Exception:
                pass
            wall = max(0.05, time.time() - t0)
            if use_gpu and total_vram:
                sampler["stop"] = True
                if sampler_thread is not None:
                    sampler_thread.join(timeout=1.0)
            ok = all(st == "ok" for st in statuses)
            peak = sampler["peak"] if (use_gpu and total_vram) else 0
            if n == 1 and ok and use_gpu and idle_used is not None and peak:
                per_proc_mb = max(64.0, float(peak - idle_used))
            rate = (n / wall) if ok else 0.0
            results.append({"jobs": n, "wall": round(wall, 2), "ok": ok, "peak_mb": peak,
                            "rate": round(rate, 5)})
            emit(f"同时 {n} 个：{'成功' if ok else '失败'}，用时 {wall:.1f} 秒"
                 + (f"，显存峰值 {peak} MB" if peak else ""))
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            if not ok:
                break
            if rate > best_rate * 1.08:
                best_n, best_rate = n, rate
        if not results:
            if stop_event is not None and stop_event.is_set():
                return {"best": 1, "model": getattr(base_opts, "model", ""), "sig": sig,
                        "sample": str(sample_video), "clip_seconds": round(clip_seconds, 1),
                        "results": [], "stopped": True}
            raise RuntimeError("测试没有正常执行")
        return {"best": best_n, "model": getattr(base_opts, "model", ""), "sig": jobs_signature(base_opts),
                "sample": str(sample_video), "clip_seconds": round(clip_seconds, 1),
                "results": results, "stopped": stopped}
    finally:
        try:
            registry.kill_all()
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


# ======================================================================
#                              命令行模式
# ======================================================================
def cli_main(argv):
    parser = argparse.ArgumentParser(description="Whisper 批量字幕生成器")
    parser.add_argument("folders", nargs="*", help="视频文件或文件夹，可传多个")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="模型名，默认 large-v3-turbo")
    parser.add_argument("--model-dir", default=None, help="模型所在文件夹（默认 PotPlayer 的 Model 目录）")
    parser.add_argument("--lang", default=DEFAULT_LANG, help="语言，默认 auto；英文可填 en")
    parser.add_argument("--device", default=DEFAULT_DEVICE, choices=["cuda", "cpu"])
    parser.add_argument("--compute", default=DEFAULT_COMPUTE, help="计算精度，默认 int8")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--formats", nargs="+", default=["srt"], help="输出格式，可多个：srt vtt txt ...")
    parser.add_argument("--output-dir", default=None, help="字幕输出目录（默认视频旁边）")
    parser.add_argument("--no-recursive", action="store_true", help="不扫描子文件夹")
    parser.add_argument("--no-skip", action="store_true", help="已有字幕也重新生成")
    parser.add_argument("--force", action="store_true", help="已有字幕也重新生成")
    parser.add_argument("--limit", type=int, default=0, help="本次最多处理多少个（调试用）")
    parser.add_argument("--dry-run", action="store_true", help="只列出待处理视频，不实际转写")
    parser.add_argument("--extra", default="", help="额外引擎参数，整段字符串，如 \"--vad_threshold 0.5 --no_repeat_ngram_size 3\"")
    parser.add_argument("--jobs", type=int, default=1, help="同时处理几个视频（默认 1；显存大的机器可试 2~4，显存不够会变慢）")
    args = parser.parse_args(argv)

    if not ENGINE.is_file():
        print(f"[错误] 找不到 Faster-Whisper 引擎（默认在 PotPlayer 的引擎目录里）：\n  {ENGINE}")
        print("可以在 PotPlayer 里用一次“生成字幕（Whisper）”让它自动下载，或自行安装 Faster-Whisper-XXL。")
        return 1

    models = available_models(args.model_dir)
    if not models:
        print(f"[错误] 在 {args.model_dir or MODEL_DIR} 里没找到可用的 Whisper 模型（需要 model.bin 文件）。")
        return 1
    if args.model not in models:
        print(f"[错误] 模型 '{args.model}' 不可用。该文件夹里可用的模型：{', '.join(sorted(models))}")
        print(f"可用 --model 指定其中一个，例如：--model {sorted(models)[0]}")
        return 1

    folders = [f for f in args.folders if f.strip()]
    if not folders:
        print("请把视频文件夹路径作为参数传入，例如：python whisper_batch.py \"D:\\视频\"")
        return 1

    # 与窗口版保持一致的默认排版参数
    extra = [
        "--sentence", "--max_line_width", "42", "--max_line_count", "2", "--max_gap", "0.75", "--beep_off",
    ] + (args.extra.split() if args.extra.strip() else [])
    opts = argparse.Namespace(
        model=args.model, lang=args.lang, device=args.device, compute=args.compute, task=args.task,
        formats=args.formats, output_dir=args.output_dir, postfix=False,
        force=bool(args.force or args.no_skip), skip_existing=not args.no_skip, extra_args=extra,
        model_dir=args.model_dir,
    )

    print(f"引擎：{ENGINE}")
    print(f"模型：{args.model}（{args.device} / {args.compute}）   语言：{args.lang}   格式：{' '.join(args.formats)}")
    print("正在扫描视频...")
    videos = find_videos(folders, recursive=not args.no_recursive)
    if not videos:
        print("没有找到视频文件（支持 mp4 / mkv / avi / mov / ts / webm 等）。")
        return 0

    index = DirIndex()
    todo, skipped = [], 0
    for v in videos:
        if should_skip(index, v, opts):
            skipped += 1
            continue
        todo.append(v)
    if args.limit > 0:
        todo = todo[:args.limit]

    print(f"共找到 {len(videos)} 个视频：已有字幕跳过 {skipped} 个，待处理 {len(todo)} 个。")
    if not todo:
        print("全部视频都已经有字幕了，不需要处理。")
        return 0
    if args.dry_run:
        for i, v in enumerate(todo, 1):
            print(f"  {i:>3}. {v}")
        return 0

    log_path = new_log_file()
    print(f"日志文件：{log_path}")
    jobs = max(1, min(MAX_JOBS, int(args.jobs or 1)))
    if jobs > 1:
        print(f"并行模式：同时处理 {jobs} 个视频（每个视频仍是独立引擎、独立输出，字幕质量不受影响）\n")
    else:
        print("开始处理（关掉窗口会中断，下次再运行会自动跳过已完成的）：\n")
    t_all = time.time()
    done, empty, failed = [], [], []
    if jobs > 1:
        registry = ProcRegistry()
        print_lock = threading.Lock()
        outcomes = {}

        def run_job(i, v):
            with print_lock:
                print(f"[{i}/{len(todo)}] {v.name}  开始（{fmt_time(time.time() - t_all)}）", flush=True)
            try:
                status, elapsed, hint = transcribe_one(v, opts, log_path, on_update=lambda info: None,
                                                       proc_holder=registry)
            except Exception as exc:
                status, elapsed, hint = "fail", 0.0, str(exc)
            outcomes[i] = (status, elapsed, hint)
            with print_lock:
                if status == "ok":
                    print(f"[{i}/{len(todo)}] [完成] {v.name}   用时 {fmt_time(elapsed)}", flush=True)
                elif status == "empty":
                    print(f"[{i}/{len(todo)}] [空字幕] {v.name}   {hint}", flush=True)
                else:
                    print(f"[{i}/{len(todo)}] [失败] {v.name}   {hint}", flush=True)
            return status, elapsed, hint

        with ThreadPoolExecutor(max_workers=jobs) as ex:
            list(ex.map(lambda iv: run_job(*iv), enumerate(todo, 1)))
        for i, v in enumerate(todo, 1):
            status, elapsed, hint = outcomes.get(i, ("fail", 0.0, "未执行"))
            if status == "ok":
                done.append(v)
            elif status == "empty":
                empty.append((v, hint))
            else:
                failed.append((v, hint))
    else:
        for i, v in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {v.name}   （{fmt_time(time.time() - t_all)}）")
            status, elapsed, hint = transcribe_one(v, opts, log_path)
            if status == "ok":
                done.append(v)
                print(f"      [完成] 字幕已生成   用时 {fmt_time(elapsed)}")
            elif status == "empty":
                empty.append((v, hint))
                print(f"      [空字幕] 没识别出语音，已跳过   用时 {fmt_time(elapsed)}")
            else:
                failed.append((v, hint))
                print(f"      [失败] {hint}   用时 {fmt_time(elapsed)}")
            print()

    print("=" * 62)
    print(f"全部结束，总用时 {fmt_time(time.time() - t_all)}")
    print(f"  成功生成字幕：{len(done)} 个")
    print(f"  跳过（已有字幕）：{skipped} 个")
    if empty:
        print(f"  没有识别出语音：{len(empty)} 个")
        for v, hint in empty:
            print(f"      - {v}")
    if failed:
        print(f"  失败：{len(failed)} 个（详情见日志 {log_path.name}）")
        for v, hint in failed:
            print(f"      - {v}\n        {hint}")
    print("=" * 62)
    return 0 if not failed else 2


# ======================================================================
#                          参数表（界面和引擎共用）
# ======================================================================
def build_schema(models):
    ordered = [m for m in ("large-v3-turbo", "tiny") if m in models] + [m for m in sorted(models) if m not in ("large-v3-turbo", "tiny")]
    schema = []

    def O(group, flag, label, kind, default, choices=None, hint="", core=False, lo=None, hi=None, edef=None):
        schema.append(dict(group=group, flag=flag, key=flag, label=label, kind=kind, default=default,
                           edef=default if edef is None else edef,
                           choices=choices or [], hint=hint, core=core, lo=lo, hi=hi))

    # ---------------- 基础 ----------------
    g = "基础"
    O(g, "model", "识别模型", "choice", DEFAULT_MODEL if DEFAULT_MODEL in models else ordered[0],
      [(MODEL_LABELS.get(m, m), m) for m in ordered], "已下载的模型才可选；越大越准越慢", core=True)
    O(g, "lang", "视频语言", "choice", "auto", LANG_CHOICES, "自动识别=模型自己判断；英文视频选英语更稳", core=True)
    O(g, "task", "任务", "choice", "transcribe",
      [("转写（输出原语言字幕）", "transcribe"), ("翻译（输出英文字幕）", "translate")], "translate 把任意语言翻成英文", core=True)
    O(g, "device", "运行设备", "choice", "cuda", [("显卡 GPU（推荐）", "cuda"), ("仅 CPU（显卡被占用时）", "cpu")], "", core=True)
    O(g, "compute", "计算精度", "choice", "int8",
      [("int8（推荐 · 3GB 显存最稳）", "int8"), ("float32（更准更慢）", "float32"), ("auto（自动 · 本机可能不兼容）", "auto"),
       ("float16", "float16"), ("int8_float16", "int8_float16"), ("int8_float32", "int8_float32"),
       ("int16", "int16"), ("default", "default"), ("bfloat16", "bfloat16"), ("int8_bfloat16", "int8_bfloat16")],
      "GTX 1060 不支持 float16，建议保持 int8", core=True)
    O(g, "threads", "CPU 线程数", "int", 0, hint="0=自动（最多 4）；CPU 推理时生效", lo=0, hi=64)
    O(g, "batched", "批处理推理", "flag", False, hint="速度约 2~8 倍，但长音频质量略降、很多参数会失效")
    O(g, "batch_size", "批处理大小", "int", 8, hint="仅开启批处理推理时生效", lo=1, hi=128)

    # ---------------- 解码 ----------------
    g = "解码"
    O(g, "beam_size", "束搜索宽度 beam_size", "int", 5, hint="越大越准也越慢，常用 1~10", lo=1, hi=50)
    O(g, "best_of", "候选数 best_of", "int", 5, hint="temperature>0 时的采样候选数", lo=1, hi=50)
    O(g, "patience", "耐心值 patience", "float", 2.0, hint="束搜索耐心系数，1.0=常规束搜索", lo=0.1, hi=10.0)
    O(g, "temperature", "采样温度 temperature", "float", 0.0, hint="0=确定性输出（推荐）", lo=0.0, hi=1.0)
    O(g, "temperature_increment_on_fallback", "失败回退升温", "float", 0.2, hint="解码失败时升温步长，越大越容易反复尝试", lo=0.0, hi=1.0)
    O(g, "length_penalty", "长度惩罚 length_penalty", "float", 1.0, hint=">1 倾向更长的句子", lo=-5.0, hi=5.0)
    O(g, "repetition_penalty", "重复惩罚", "float", 1.0, hint=">1 抑制重复内容，1.0=关闭", lo=0.5, hi=5.0)
    O(g, "no_repeat_ngram_size", "禁止重复 n-gram", "int", 0, hint="0=关闭；设为 3~5 可减少循环重复", lo=0, hi=20)
    O(g, "condition_on_previous_text", "参考前文", "bool", True, hint="关闭可减少“卡住循环”，但上下文连贯性略降")
    O(g, "prompt_reset_on_temperature", "升温时重置提示", "float", 0.5, hint="温度高于该值时重置提示词", lo=0.0, hi=1.0)
    O(g, "suppress_blank", "抑制空白输出", "bool", True, hint="采样开头不输出空白")
    O(g, "suppress_tokens", "屏蔽 token 列表", "text", "-1", hint="-1=屏蔽特殊符号（默认）；None=不屏蔽；或逗号分隔的 id")
    O(g, "max_initial_timestamp", "初始时间戳上限", "float", 1.0, hint="首段时间戳不能晚于该秒数", lo=0.0, hi=30.0)
    O(g, "without_timestamps", "不带时间戳", "tri", None, hint="只输出纯文本（适合 <30 秒短音频）")
    O(g, "initial_prompt", "初始提示词", "text", "auto", hint="auto=自动预设；None=禁用；或填人名/术语等自定义文本")
    O(g, "prefix", "前缀 prefix", "text", None, hint="首段音频的已知开头文本（较少用）")
    O(g, "hotwords", "热词 hotwords", "text", None, hint="提示专有名词、人名，提升识别率（prefix 为空时生效）")
    O(g, "reprompt", "每个窗口都带提示词", "bool", True, hint="配合初始提示词/热词使用")
    O(g, "prompt_reset_on_no_end", "无句末标点时重置", "choice", 2,
      [("0 关闭", 0), ("1 看句号", 1), ("2 看句号或逗号", 2)], "减少跨窗口重复")
    O(g, "ignore_dupe_prompt", "重复提示去重深度", "int", 2, hint="0=关闭；2=默认，减少幻觉循环", lo=0, hi=10)
    O(g, "multilingual", "逐段检测语言", "bool", False, hint="多语言混杂视频可开")
    O(g, "max_new_tokens", "单段最大 token 数", "int", None, hint="留空=默认不限", lo=1, hi=1000)
    O(g, "chunk_length", "音频分段长度", "int", None, hint="留空=默认（秒）", lo=5, hi=120)

    # ---------------- 识别与VAD ----------------
    g = "识别与VAD"
    O(g, "no_speech_threshold", "静音判定阈值", "float", 0.6, hint="越高越容易把片段当静音", lo=0.0, hi=1.0)
    O(g, "logprob_threshold", "置信度阈值", "float", -1.0, hint="低于该值认为解码失败并回退", lo=-10.0, hi=0.0)
    O(g, "compression_ratio_threshold", "压缩比阈值", "float", 2.4, hint="高于该值认为重复/解码失败", lo=1.0, hi=10.0)
    O(g, "hallucination_silence_threshold", "幻觉静音阈值", "float", None, hint="疑似幻觉时跳过超过该秒数的静音（2~8 常用），留空关闭", lo=0.0, hi=60.0)
    O(g, "hallucination_silence_th_temp", "幻觉温度阈值", "choice", "1.0",
      [("0.0", "0.0"), ("0.2", "0.2"), ("0.5", "0.5"), ("0.8", "0.8"), ("1.0（关闭）", "1.0")], "温度高于该值直接当幻觉处理")
    O(g, "language_detection_threshold", "语言检测阈值", "float", 0.5, hint="最高语言概率高于该值才认定", lo=0.0, hi=1.0)
    O(g, "language_detection_segments", "语言检测段数", "int", 1, hint="用前几段判断语言", lo=1, hi=20)
    O(g, "vad_filter", "语音活动检测 VAD", "bool", True, hint="过滤掉没有语音的部分，强烈建议开启")
    O(g, "vad_threshold", "VAD 语音阈值", "float", 0.45, hint="越高越严格，只保留更确定的语音", lo=0.0, hi=1.0)
    O(g, "vad_min_speech_duration_ms", "最短语音(毫秒)", "int", 250, hint="短于该值的语音块被丢弃", lo=0, hi=5000)
    O(g, "vad_max_speech_duration_s", "最长语音(秒)", "float", None, hint="超长语音块在静音处切分，留空不限", lo=1.0, hi=600.0)
    O(g, "vad_min_silence_duration_ms", "静音切分间隔(毫秒)", "int", 3000, hint="语音块之间至少静音多久才切开", lo=0, hi=20000)
    O(g, "vad_speech_pad_ms", "语音块两侧留白(毫秒)", "int", 900, hint="避免吃掉首尾弱音", lo=0, hi=3000)
    O(g, "vad_window_size_samples", "VAD 窗口大小", "choice", 1536,
      [("512", 512), ("1024", 1024), ("1536（默认）", 1536)], "非 512/1024/1536 可能影响效果")
    O(g, "vad_method", "VAD 方法", "choice", "silero_v4_fw",
      [("silero_v4_fw（默认）", "silero_v4_fw"), ("silero_v5_fw", "silero_v5_fw"), ("silero_v3", "silero_v3"),
       ("silero_v4", "silero_v4"), ("silero_v5", "silero_v5"), ("pyannote_v3", "pyannote_v3"),
       ("pyannote_onnx_v3", "pyannote_onnx_v3"), ("auditok", "auditok"), ("webrtc", "webrtc")], "")
    O(g, "vad_device", "VAD 设备", "choice", "cuda", [("cuda", "cuda"), ("cpu", "cpu")], "pyannote 类 VAD 用")
    O(g, "v3_offsets_off", "关闭 v3 伪 VAD 偏移", "flag", False, hint="减少 large-v3 幻觉的偏移补偿；关掉可能幻觉变多")
    O(g, "hallucinations_list_off", "关闭已知幻觉过滤", "flag", False, hint="允许已知幻觉文本进入提示词")
    O(g, "vad_dump", "导出 VAD 调试文件", "flag", False, hint="把 VAD 时间点导出为字幕并保留中间音频（调试用）")
    O(g, "vad_dump_aud", "导出 VAD 音频块", "flag", False, hint="配合导出 VAD 调试文件使用")

    # ---------------- 字幕排版 ----------------
    g = "字幕排版"
    O(g, "sentence", "按句子切分", "flag", True, hint="每句字幕从新段开始（推荐开启）")
    O(g, "standard", "英文标准排版预设", "flag", False, hint="自动启用 sentence + 42 字宽 + 2 行 + 逗号断句")
    O(g, "standard_asia", "亚洲语言排版预设", "flag", False, hint="自动启用 sentence + 16 字宽 + 2 行 + 逗号断句")
    O(g, "max_line_width", "单行最大字符数", "int", 42, hint="超过就换行（英文 42 左右合适）", lo=10, hi=500, edef=1000)
    O(g, "max_line_count", "单条字幕最多行数", "int", 2, hint="超过会拆成多条", lo=1, hi=5, edef=1)
    O(g, "max_gap", "句间停顿阈值(秒)", "float", 0.75, hint="停顿超过该秒数就当新句（需按句子切分）", lo=0.0, hi=30.0, edef=3.0)
    O(g, "max_comma", "逗号断句长度", "int", 250, hint="行长度超过该值后逗号也算句末（需按句子切分）", lo=1, hi=500)
    O(g, "max_comma_cent", "逗号断句百分比", "choice", 100,
      [("20%", 20), ("30%", 30), ("40%", 40), ("50%", 50), ("60%", 60), ("70%", 70), ("80%", 80), ("90%", 90), ("100%（关闭）", 100)],
      "达到行宽该比例后允许在逗号处断句")
    O(g, "min_dist_to_end", "行尾孤词处理", "choice", 0,
      [("0（关闭）", 0), ("4", 4), ("5", 5), ("6", 6), ("7", 7), ("8", 8), ("9", 9), ("10", 10), ("11", 11), ("12", 12)],
      "the/Mr. 等词距行尾太近时另起一行")
    O(g, "one_word", "逐词字幕", "choice", 0,
      [("0（关闭）", 0), ("1 每行一个词", 1), ("2 每词一行并压缩空白", 2)], "做成单词卡式字幕")
    O(g, "word_timestamps", "词级时间戳", "bool", True, hint="提取每个词的时间，提升时间精度")
    O(g, "highlight_words", "逐词高亮（卡拉OK）", "bool", False, hint="srt/vtt 中给当前词加下划线；按句子切分时无效")
    O(g, "japanese", "日语书写风格", "choice", "blend",
      [("blend（混合）", "blend"), ("kanji（汉字多）", "kanji"), ("hiragana（平假名多）", "hiragana"), ("katakana（片假名多）", "katakana")], "")
    O(g, "unmerged", "不合并分段（实验）", "flag", False, hint="批处理推理时用，时间戳更准但很慢")
    O(g, "postfix", "文件名加语言后缀", "flag", False, hint="输出如 视频名.en.srt（PotPlayer 也能自动加载）")

    # ---------------- 音频处理 ----------------
    g = "音频处理"
    O(g, "ff_track", "选择音轨", "choice", 1,
      [("第 1 条（默认）", 1), ("第 2 条", 2), ("第 3 条", 3), ("第 4 条", 4), ("第 5 条", 5), ("第 6 条", 6)],
      "多音轨视频可选其他音轨")
    O(g, "ff_fc", "只取中置声道", "flag", False, hint="5.1 音轨时只处理人声所在的 FC 声道")
    O(g, "ff_lc", "只取左声道", "flag", False, hint="左右声道反相时有用")
    O(g, "ff_invert", "反相混合为单声道", "flag", False, hint="左右声道反相时保留反相内容")
    O(g, "ff_mp3", "MP3 中转滤波", "flag", False, hint="转 MP3 再转回（老式降噪做法）")
    O(g, "ff_sync", "时间戳同步", "flag", False, hint="按时间戳拉伸/压缩采样（mp4/mkv 等）")
    O(g, "ff_rnndn_sh", "RNN 非语音抑制（SH）", "flag", False, hint="较激进，会丢掉歌声")
    O(g, "ff_rnndn_xiph", "RNN 非语音抑制（Xiph）", "flag", False, hint="抑制非语音")
    O(g, "ff_fftdn", "FFT 降噪强度", "int", 0, hint="0=关闭，12=普通强度，最大 97", lo=0, hi=97)
    O(g, "ff_tempo", "语速调整", "float", 1.0, hint="0.5~2.0，1.0=关闭；>1 加速可略快", lo=0.5, hi=2.0)
    O(g, "ff_gate", "噪声门", "flag", False, hint="压低较小的声音")
    O(g, "ff_speechnorm", "语音增强", "flag", False, hint="快速放大语音")
    O(g, "ff_loudnorm", "响度归一化", "flag", False, hint="EBU R128 标准响度")
    O(g, "ff_silence_suppress", "静音抑制", "pair", (0.0, 3.0), hint="噪声容限(dB, -70~0，0=关) / 最短静音(秒, 0.1~10)")
    O(g, "ff_lowhighpass", "50~7800Hz 带通", "flag", False, hint="只保留人声频段")
    O(g, "ff_vocal_extract", "人声分离", "choice", None,
      [("不使用", None), ("mdx_kim2（Kim_Vocal_2 模型）", "mdx_kim2")], "背景音乐吵时用；显存占用大、速度慢")
    O(g, "mdx_chunk", "人声分离分块(秒)", "int", 15, hint="越小越省显存但更慢", lo=1, hi=120)
    O(g, "voc_device", "人声分离设备", "choice", "cuda", [("cuda", "cuda"), ("cpu", "cpu")], "")
    O(g, "model_preload", "模型预加载", "choice", None,
      [("自动（默认）", None), ("True", "True"), ("False", "False")], "预加载会与 ff_vocal_extract 冲突")
    O(g, "ff_dump", "导出预处理音频", "flag", False, hint="保留 16000Hz 预处理音频和中间文件（调试用）")

    # ---------------- 高级 ----------------
    g = "高级"
    O(g, "beep_off", "完成后不响提示音", "flag", True, hint="关闭引擎结束时的蜂鸣声")
    O(g, "check_files", "先检查输入文件", "flag", False, hint="批量前检查文件错误")
    O(g, "alt_writer_off", "关闭备用字幕写入器", "flag", False, hint="开发实验选项，一般不用")
    O(g, "clip_timestamps", "只处理指定片段", "text", None, hint="如 0,60,120,180（秒，起止成对）；开启后 VAD 自动关闭")
    O(g, "diarize", "说话人分离", "choice", None,
      [("不使用", None), ("pyannote_v3.0", "pyannote_v3.0"), ("pyannote_v3.1", "pyannote_v3.1"),
       ("reverb_v1", "reverb_v1"), ("reverb_v2", "reverb_v2")], "区分不同说话人；需额外模型，离线环境可能不可用")
    O(g, "num_speakers", "说话人数量", "int", None, hint="已知人数时填写；留空=自动", lo=1, hi=50)
    O(g, "min_speakers", "最少说话人数", "int", None, hint="留空=自动", lo=1, hi=50)
    O(g, "max_speakers", "最多说话人数", "int", None, hint="留空=自动", lo=1, hi=50)
    O(g, "speaker", "说话人标签", "text", "SPEAKER", hint="字幕里替换 SPEAKER 的文字")
    O(g, "diarize_device", "说话人分离设备", "choice", "cuda", [("cuda", "cuda"), ("cpu", "cpu")], "")
    O(g, "diarize_threads", "说话人分离线程", "int", 0, hint="0=自动", lo=0, hi=64)
    O(g, "diarize_dump", "导出说话人分离结果", "flag", False, hint="")
    O(g, "diarize_only", "只做说话人分离", "flag", False, hint="不做转写，只输出说话人结果")
    O(g, "return_embeddings", "导出说话人向量", "flag", False, hint="每位说话人一个 embedding 文件")

    return schema


# ======================================================================
#                              图形界面模式
# ======================================================================
def run_gui(initial_folders, selftest=False, selftest_mode="full", demo_minutes=None):
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
    except Exception as exc:  # 没装 tkinter 时退回命令行
        print(f"[错误] 当前 Python 没有可用的图形界面组件（tkinter）：{exc}")
        print("可以改用命令行模式，例如：python whisper_batch.py \"D:\\视频\" --lang en")
        return 1

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    settings_path = SCRIPT_DIR / "设置.json"
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except Exception:
        settings = {}
    if not isinstance(settings, dict):
        settings = {}

    saved_model_dir = str(settings.get("model_dir") or "")
    models = available_models(saved_model_dir or None)
    if not models and saved_model_dir and saved_model_dir != str(MODEL_DIR):
        # 之前自定义的模型目录现在用不了了，退回默认目录
        models = available_models(None)
        saved_model_dir = ""

    if not ENGINE.is_file() or not models:
        root = tk.Tk()
        root.withdraw()
        if not ENGINE.is_file():
            messagebox.showerror("找不到引擎", f"找不到 Faster-Whisper 引擎（默认位置是 PotPlayer 的引擎目录）：\n{ENGINE}\n\n可以先用 PotPlayer 的“生成字幕（Whisper）”让它自动下载引擎，或自行安装 Faster-Whisper-XXL。")
        else:
            messagebox.showerror("找不到模型", f"在 {saved_model_dir or MODEL_DIR} 里没找到可用的 Whisper 模型（需要 model.bin 文件）。\n\n请先在 PotPlayer 里下载一个 Whisper 模型，或在窗口里改选“模型文件夹”。")
        root.destroy()
        return 1

    BG = "#f4f5f7"
    FG = "#1f2937"
    HINT = "#6b7280"
    FONT = ("Microsoft YaHei UI", 10)
    FONT_B = ("Microsoft YaHei UI", 10, "bold")
    FONT_S = ("Microsoft YaHei UI", 9)

    root = tk.Tk()
    root.title("Whisper 批量字幕生成器")
    # 窗口改窄改高：给中间的参数区留出足够的纵向空间
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    win_w, win_h = 820, min(930, max(640, sh - 80))
    root.geometry(f"{win_w}x{win_h}+{max(0, (sw - win_w) // 2)}+{max(0, (sh - win_h) // 2 - 16)}")
    root.minsize(740, 640)
    root.configure(bg=BG)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=FG, font=FONT)
    style.configure("TLabelframe", background=BG, foreground=FG)
    style.configure("TLabelframe.Label", background=BG, foreground="#111827", font=FONT_B)
    style.configure("TCheckbutton", background=BG, foreground=FG, font=FONT)
    style.configure("TRadiobutton", background=BG, foreground=FG, font=FONT)
    style.configure("TButton", font=FONT, padding=(10, 5))
    style.configure("Accent.TButton", font=("Microsoft YaHei UI", 11, "bold"), padding=(18, 9), foreground="#ffffff", background="#2563eb", borderwidth=0)
    style.map("Accent.TButton", background=[("active", "#1d4ed8"), ("disabled", "#a5c0f5")], foreground=[("disabled", "#ffffff")])
    style.configure("TCombobox", padding=4, font=FONT)
    style.configure("TNotebook", background=BG, borderwidth=0)
    style.configure("TNotebook.Tab", font=FONT, padding=(12, 6), background="#e5e7eb", foreground="#374151")
    style.map("TNotebook.Tab", background=[("selected", "#ffffff")], foreground=[("selected", "#111827")])
    style.configure("Horizontal.TProgressbar", troughcolor="#e5e7eb", background="#2563eb", thickness=10)

    schema = build_schema(models)

    # ---------- 顶部标题 ----------
    header = ttk.Frame(root, padding=(18, 12, 18, 4))
    header.pack(fill="x")
    ttk.Label(header, text="Whisper 批量字幕生成器", font=("Microsoft YaHei UI", 15, "bold"), foreground="#111827").pack(anchor="w")
    ttk.Label(header, text="Faster-Whisper 的图形界面 · 默认复用本机引擎和模型 · 默认一次只处理一个视频，不卡电脑 · 可测出本机最佳并行数", foreground=HINT, font=FONT_S).pack(anchor="w", pady=(2, 0))

    body = ttk.Frame(root, padding=(18, 4, 18, 10))
    body.pack(fill="both", expand=True)

    # ---------- 视频来源：直接多选具体文件（拖动框选多项，右键移除选中） ----------
    lf_dir = ttk.LabelFrame(body, text=" 要处理的视频（可多选；拖动可框选多项，右键移除） ", padding=(12, 6, 12, 8))
    lf_dir.pack(fill="x")
    paths = []

    def norm_path(p):
        return os.path.normpath(str(p).strip().strip('"').strip("'"))

    def last_dir():
        """上次选视频时用过的文件夹，作为文件对话框的起始位置"""
        for p in reversed(paths):
            if os.path.isdir(p):
                return p
            if os.path.isfile(p):
                return str(Path(p).parent)
        saved = str(settings.get("last_dir") or "")
        if saved and os.path.isdir(saved):
            return saved
        return str(Path.home())

    list_wrap = ttk.Frame(lf_dir)
    list_wrap.pack(side="left", fill="both", expand=True)
    path_list = tk.Listbox(list_wrap, height=3, font=FONT, activestyle="none", selectmode="extended",
                           bg="#ffffff", fg=FG, relief="flat", highlightthickness=1, highlightbackground="#d1d5db")
    path_list.pack(side="left", fill="both", expand=True)
    pl_scroll = ttk.Scrollbar(list_wrap, orient="vertical", command=path_list.yview)
    path_list.configure(yscrollcommand=pl_scroll.set)
    pl_scroll.pack(side="left", fill="y")

    def refresh_paths():
        path_list.delete(0, "end")
        for p in paths:
            path_list.insert("end", "  " + p)

    def add_paths(items):
        for item in items:
            p = norm_path(item)
            if p and p not in paths:
                paths.append(p)
        refresh_paths()

    def choose_files():
        picked = filedialog.askopenfilenames(
            title="选择视频文件（按住 Ctrl 或 Shift 可一次多选）", initialdir=last_dir(),
            filetypes=[("视频文件", "*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.ts *.m4v *.webm *.rmvb *.rm *.mpg *.mpeg *.m2ts *.mts *.3gp *.f4v *.ogv *.vob"), ("所有文件", "*.*")],
        )
        if picked:
            add_paths(list(picked))

    def remove_selected():
        sel = list(path_list.curselection())
        for idx in reversed(sel):
            if 0 <= idx < len(paths):
                paths.pop(idx)
        refresh_paths()

    def clear_paths():
        paths.clear()
        refresh_paths()

    # 按钮只保留“添加视频文件”和“清空”，窄条排列，不再占一大块横向空间；移除改由右键菜单完成
    side = ttk.Frame(lf_dir)
    side.pack(side="left", fill="y", padx=(8, 0))
    add_files_btn = ttk.Button(side, text="添加视频文件…", command=choose_files)
    add_files_btn.pack(anchor="w")
    clear_btn = ttk.Button(side, text="清空", command=clear_paths)
    clear_btn.pack(anchor="w", pady=(4, 0))

    def popup_path_menu(event):
        if str(path_list.cget("state")) == "disabled":
            return "break"
        idx = path_list.nearest(event.y)
        bbox = path_list.bbox(idx) if 0 <= idx < len(paths) else None
        # 右键点在未选中的项上时，先改成只选中这一项（像资源管理器一样）
        if bbox and bbox[1] <= event.y <= bbox[1] + bbox[3]:
            if idx not in path_list.curselection():
                path_list.selection_clear(0, "end")
                path_list.selection_set(idx)
                path_list.activate(idx)
        sel_n = len(path_list.curselection())
        path_menu.delete(0, "end")
        if sel_n:
            path_menu.add_command(label=f"移除选中的 {sel_n} 项", command=remove_selected)
        else:
            path_menu.add_command(label="移除选中（未选中任何项）", state="disabled")
        path_menu.add_separator()
        path_menu.add_command(label="清空列表", command=clear_paths, state="normal" if paths else "disabled")
        try:
            path_menu.tk_popup(event.x_root, event.y_root)
        finally:
            path_menu.grab_release()
        return "break"

    path_menu = tk.Menu(root, tearoff=0)
    path_list.bind("<Button-3>", popup_path_menu)

    # 初始路径：拖到 bat 上的文件/文件夹，或上次使用的路径
    init_paths = [norm_path(p) for p in initial_folders if str(p).strip()]
    if not init_paths:
        saved_paths = settings.get("last_paths")
        if isinstance(saved_paths, list) and saved_paths:
            init_paths = [str(p) for p in saved_paths]
        elif settings.get("last_folder"):
            init_paths = [str(settings["last_folder"])]
    add_paths(init_paths)

    # ---------- 选项卡 ----------
    notebook = ttk.Notebook(body)
    notebook.pack(fill="both", expand=True, pady=(10, 0))

    class ScrollFrame(ttk.Frame):
        def __init__(self, parent):
            super().__init__(parent)
            self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0)
            self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
            self.inner = ttk.Frame(self.canvas, padding=(14, 10))
            self.window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
            self.canvas.configure(yscrollcommand=self.vsb.set)
            self.canvas.pack(side="left", fill="both", expand=True)
            self.vsb.pack(side="right", fill="y")
            self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
            self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.window, width=e.width))

        def scroll_by(self, event):
            try:
                num = getattr(event, "num", None)
                if num == 4:
                    step = -1
                elif num == 5:
                    step = 1
                else:
                    step = -1 if getattr(event, "delta", 0) > 0 else 1
                self.canvas.yview_scroll(step, "units")
            except Exception:
                pass

        def _on_wheel(self, event):
            self.scroll_by(event)
            return "break"

    tabs = {}
    for gname in GROUPS:
        sf = ScrollFrame(notebook)
        notebook.add(sf, text=f"  {gname}  ")
        sf.inner.columnconfigure(2, weight=1)
        tabs[gname] = sf.inner

    # ---------- 参数控件 ----------
    fields = {}   # key -> dict(param, var, ...)

    def display_of(param, value):
        for disp, val in param["choices"]:
            if val == value:
                return disp
        return param["choices"][0][0] if param["choices"] else ""

    def scroll_page_at(widget, event):
        """把滚轮事件转交给所在选项卡的滚动区域"""
        p = widget
        while p is not None:
            if isinstance(p, ScrollFrame):
                p.scroll_by(event)
                return "break"
            p = getattr(p, "master", None)
        return "break"

    def block_combo_wheel(combo):
        """鼠标只是停在单选下拉框上时，滚轮不再偷偷改选项（防误触），而是滚动页面；
        只有手动点开下拉列表后，才在列表里用滚轮翻选项。"""
        def _on_wheel(event):
            try:
                pop = combo.tk.call("ttk::combobox::PopdownWindow", combo)
                if pop and combo.tk.call("winfo", "exists", pop) and combo.tk.call("winfo", "ismapped", pop):
                    return "break"
            except Exception:
                pass
            return scroll_page_at(combo, event)
        combo.bind("<MouseWheel>", _on_wheel)

    def on_any_wheel(event):
        """全局滚轮：鼠标在哪个选项卡区域上，就滚哪个区域（不依赖 Enter/Leave 绑定，鼠标停在标签、按钮上也有效）"""
        w = getattr(event, "widget", None)
        if isinstance(w, tk.Listbox):
            return None   # 视频列表、下拉列表自己滚动
        return scroll_page_at(w, event)

    root.bind_all("<MouseWheel>", on_any_wheel, add="+")

    def add_param_row(parent, row, p):
        ttk.Label(parent, text=p["label"]).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
        kind = p["kind"]
        d = p["default"]
        entry = {"param": p}
        if kind == "flag":
            var = tk.BooleanVar(value=bool(d))
            w = ttk.Checkbutton(parent, text="启用", variable=var)
            entry["var"] = var
        elif kind == "bool":
            var = tk.BooleanVar(value=bool(d))
            w = ttk.Checkbutton(parent, text="开启", variable=var)
            entry["var"] = var
        elif kind == "choice":
            disp_to_val = {disp: val for disp, val in p["choices"]}
            var = tk.StringVar(value=display_of(p, d))
            w = ttk.Combobox(parent, textvariable=var, values=[disp for disp, _ in p["choices"]], state="readonly", width=30)
            block_combo_wheel(w)
            entry["var"] = var
            entry["map"] = disp_to_val
        elif kind == "tri":
            disp_to_val = {"默认（不设置）": None, "是（True）": True, "否（False）": False}
            var = tk.StringVar(value="默认（不设置）")
            w = ttk.Combobox(parent, textvariable=var, values=list(disp_to_val.keys()), state="readonly", width=18)
            block_combo_wheel(w)
            entry["var"] = var
            entry["map"] = disp_to_val
        elif kind == "pair":
            var1 = tk.StringVar(value=str(d[0]))
            var2 = tk.StringVar(value=str(d[1]))
            box = ttk.Frame(parent)
            e1 = ttk.Entry(box, textvariable=var1, width=7, font=FONT)
            e1.pack(side="left")
            ttk.Label(box, text=" dB  /  静音 ").pack(side="left")
            e2 = ttk.Entry(box, textvariable=var2, width=7, font=FONT)
            e2.pack(side="left")
            ttk.Label(box, text=" 秒").pack(side="left")
            w = box
            entry["var1"] = var1
            entry["var2"] = var2
        else:  # int / float / text
            var = tk.StringVar(value="" if d is None else str(d))
            width = 12 if kind in ("int", "float") else 30
            w = ttk.Entry(parent, textvariable=var, width=width, font=FONT)
            entry["var"] = var
        w.grid(row=row, column=1, sticky="w", pady=4)
        if p["hint"]:
            ttk.Label(parent, text=p["hint"], foreground=HINT, font=FONT_S, wraplength=240, justify="left").grid(row=row, column=2, sticky="w", padx=(12, 0), pady=4)
        entry["widget"] = w
        fields[p["key"]] = entry

    row_count = {g: 0 for g in GROUPS}
    for p in schema:
        parent = tabs[p["group"]]
        add_param_row(parent, row_count[p["group"]], p)
        row_count[p["group"]] += 1

    # ---------- 基础页里的特殊行：模型目录/跳过/输出 ----------
    basic = tabs["基础"]
    r = row_count["基础"]
    ttk.Separator(basic, orient="horizontal").grid(row=r, column=0, columnspan=3, sticky="ew", pady=8)
    r += 1

    # 模型文件夹（可自定义，不再绑定 PotPlayer 的目录）
    model_dir_var = tk.StringVar(value=saved_model_dir or str(MODEL_DIR))
    ttk.Label(basic, text="模型文件夹").grid(row=r, column=0, sticky="w", padx=(0, 12), pady=4)
    box = ttk.Frame(basic)
    box.grid(row=r, column=1, columnspan=2, sticky="w", pady=4)
    model_dir_entry = ttk.Entry(box, textvariable=model_dir_var, width=30, font=FONT)
    model_dir_entry.pack(side="left", ipady=3)

    def apply_model_dir(new_dir):
        new_dir = (new_dir or "").strip().strip('"').strip("'")
        found = available_models(new_dir or None)
        if not found:
            messagebox.showwarning("提示", f"这个文件夹里没找到可用的 Whisper 模型：\n{new_dir}\n\n需要包含 faster-whisper-xxx 子文件夹，且里面有 model.bin。")
            return False
        f = fields.get("model")
        if f is not None:
            ordered = [m for m in ("large-v3-turbo", "tiny") if m in found] + [m for m in sorted(found) if m not in ("large-v3-turbo", "tiny")]
            choices = [(MODEL_LABELS.get(m, m), m) for m in ordered]
            old_val = f["map"].get(f["var"].get())
            f["param"]["choices"] = choices
            f["map"] = {d: v for d, v in choices}
            w = f.get("widget")
            if w is not None:
                try:
                    w.configure(values=[d for d, _ in choices])
                except Exception:
                    pass
            if old_val not in found:
                f["var"].set(choices[0][0])
        append_log(f"模型文件夹已切换：{new_dir}（可用模型：{', '.join(sorted(found))}）\n", "dim")
        try:
            update_auto_info()   # 模型目录/列表变了，重新判断当前模型的实测结果是否还对得上
        except Exception:
            pass
        return True

    def choose_model_dir():
        cur = model_dir_var.get().strip().strip('"')
        init = cur if os.path.isdir(cur) else str(Path.home())
        picked = filedialog.askdirectory(title="选择模型文件夹（里面是 faster-whisper-xxx 子文件夹）", initialdir=init, mustexist=True)
        if picked:
            if apply_model_dir(picked):
                model_dir_var.set(os.path.normpath(picked))

    model_dir_btn = ttk.Button(box, text="选择…", command=choose_model_dir)
    model_dir_btn.pack(side="left", padx=(8, 0))
    reload_models_btn = ttk.Button(box, text="重新扫描", command=lambda: apply_model_dir(model_dir_var.get()))
    reload_models_btn.pack(side="left", padx=(6, 0))
    ttk.Label(box, text="默认是 PotPlayer 的 Model 目录", foreground=HINT, font=FONT_S, wraplength=130, justify="left").pack(side="left", padx=(10, 0))
    r += 1

    recursive_var = tk.BooleanVar(value=bool(settings.get("recursive", True)))
    skip_var = tk.BooleanVar(value=bool(settings.get("skip_existing", True)))
    force_var = tk.BooleanVar(value=bool(settings.get("force", False)))
    output_dir_var = tk.StringVar(value=settings.get("output_dir", ""))
    format_vars = {}
    saved_formats = settings.get("formats", ["srt"])
    for fmt in FORMAT_ORDER:
        format_vars[fmt] = tk.BooleanVar(value=(fmt in saved_formats))
    if not any(v.get() for v in format_vars.values()):
        format_vars["srt"].set(True)

    ttk.Label(basic, text="文件夹与跳过").grid(row=r, column=0, sticky="w", padx=(0, 12), pady=4)
    box = ttk.Frame(basic)
    box.grid(row=r, column=1, columnspan=2, sticky="w", pady=4)
    chk_recursive = ttk.Checkbutton(box, text="包含子文件夹", variable=recursive_var)
    chk_recursive.pack(side="left", padx=(0, 8))
    chk_skip = ttk.Checkbutton(box, text="已有字幕自动跳过", variable=skip_var)
    chk_skip.pack(side="left", padx=(0, 8))
    chk_force = ttk.Checkbutton(box, text="已有字幕也重新生成", variable=force_var)
    chk_force.pack(side="left")
    ttk.Label(box, text="“重新生成”优先于“自动跳过”", foreground=HINT, font=FONT_S, wraplength=140, justify="left").pack(side="left", padx=(10, 0))
    r += 1

    ttk.Label(basic, text="输出格式").grid(row=r, column=0, sticky="w", padx=(0, 12), pady=4)
    box = ttk.Frame(basic)
    box.grid(row=r, column=1, columnspan=2, sticky="w", pady=4)
    fmt_widgets = []
    for fmt in FORMAT_ORDER:
        label = "all（全部）" if fmt == "all" else fmt
        cb = ttk.Checkbutton(box, text=label, variable=format_vars[fmt])
        cb.pack(side="left", padx=(0, 6))
        fmt_widgets.append(cb)
    ttk.Label(box, text="srt 才能被 PotPlayer 自动加载；勾 all 会输出全部格式", foreground=HINT, font=FONT_S, wraplength=150, justify="left").pack(side="left", padx=(10, 0))
    r += 1

    ttk.Label(basic, text="输出文件夹").grid(row=r, column=0, sticky="w", padx=(0, 12), pady=4)
    box = ttk.Frame(basic)
    box.grid(row=r, column=1, columnspan=2, sticky="w", pady=4)
    out_entry = ttk.Entry(box, textvariable=output_dir_var, width=30, font=FONT)
    out_entry.pack(side="left", ipady=3)

    def choose_out_dir():
        cur = output_dir_var.get().strip().strip('"')
        fld = ""
        for p in paths:
            if os.path.isdir(p):
                fld = p
                break
        init = cur if os.path.isdir(cur) else (fld if fld and os.path.isdir(fld) else str(Path.home()))
        picked = filedialog.askdirectory(title="选择字幕输出文件夹", initialdir=init, mustexist=False)
        if picked:
            output_dir_var.set(os.path.normpath(picked))

    out_btn = ttk.Button(box, text="选择…", command=choose_out_dir)
    out_btn.pack(side="left", padx=(8, 0))
    ttk.Label(box, text="留空=输出到视频旁边（PotPlayer 自动加载）", foreground=HINT, font=FONT_S, wraplength=160, justify="left").pack(side="left", padx=(10, 0))
    r += 1

    # 同时处理视频数：自动（本机实测/显存估算）或手动固定
    ttk.Label(basic, text="同时处理视频数").grid(row=r, column=0, sticky="w", padx=(0, 12), pady=4)
    box = ttk.Frame(basic)
    box.grid(row=r, column=1, sticky="w", pady=4)
    parallel_choices = {
        "自动（推荐 · 按实测结果）": "auto",
        "固定 1 个（最稳，最不占资源）": 1,
        "固定 2 个": 2,
        "固定 3 个": 3,
        "固定 4 个": 4,
    }
    saved_parallel = settings.get("parallel", "auto")
    parallel_var = tk.StringVar(value=next((d for d, v in parallel_choices.items() if v == saved_parallel),
                                           list(parallel_choices)[0]))
    parallel_combo = ttk.Combobox(box, textvariable=parallel_var, values=list(parallel_choices.keys()),
                                  state="readonly", width=26)
    block_combo_wheel(parallel_combo)
    parallel_combo.pack(side="left")
    bench_btn = ttk.Button(box, text="测试最佳并行数", command=lambda: app.run_benchmark())
    bench_btn.pack(side="left", padx=(8, 0))
    auto_info_var = tk.StringVar(value="")
    ttk.Label(basic, textvariable=auto_info_var, foreground=HINT, font=FONT_S, wraplength=210, justify="left").grid(
        row=r, column=2, sticky="w", padx=(12, 0), pady=4)
    r += 1

    def current_ui_opts():
        """不经过校验，直接从当前界面读出模型/设备/精度/模型目录，用于判断实测结果是否还适用于当前选择"""
        def val(key, default=""):
            f = fields.get(key)
            if not f:
                return default
            try:
                if "map" in f:
                    return f["map"].get(f["var"].get(), default)
                return f["var"].get() if isinstance(f["var"].get(), str) else default
            except Exception:
                return default
        return argparse.Namespace(
            model=val("model"), device=val("device", "cuda"), compute=val("compute", "int8"),
            model_dir=model_dir_var.get().strip().strip('"') or None,
        )

    def update_auto_info(opts=None):
        """旁边那行提示：只显示“当前模型/设备”对应的实测结果；换了模型没测过就明确说没测过"""
        mode = parallel_choices.get(parallel_var.get(), "auto")
        if mode != "auto":
            auto_info_var.set(f"手动固定同时 {mode} 个；点“测试最佳并行数”可看本机实测速度")
            return
        cur = opts if opts is not None else current_ui_opts()
        cur_model = str(getattr(cur, "model", "") or "")
        rec = find_jobs_record(settings, jobs_signature(cur))
        if rec:
            auto_info_var.set(f"自动：当前「{rec.get('model') or cur_model}」上次实测最佳同时 {rec.get('jobs')} 个")
        else:
            auto_info_var.set(f"自动：当前「{cur_model}」还没实测过，先按空闲显存估算；点“测试最佳并行数”测一次更准")

    parallel_combo.bind("<<ComboboxSelected>>", lambda e: update_auto_info())
    for _key in ("model", "device", "compute"):
        _f = fields.get(_key)
        _w = _f.get("widget") if _f else None
        if _w is not None:
            _w.bind("<<ComboboxSelected>>", lambda e: update_auto_info(), add="+")
    try:
        model_dir_var.trace_add("write", lambda *a: update_auto_info())
    except Exception:
        pass
    update_auto_info()

    # ---------- 进度（两条进度条紧挨着：上=当前视频真实进度 0~100%，下=整批总进度） ----------
    prog_frame = ttk.Frame(body)
    prog_frame.pack(fill="x", pady=(6, 0))
    status_var = tk.StringVar(value="选好视频和参数后，点下面的“开始生成字幕”。")
    ttk.Label(prog_frame, textvariable=status_var, foreground="#374151").pack(anchor="w")
    file_progress = ttk.Progressbar(prog_frame, mode="determinate", maximum=100, value=0)
    file_progress.pack(fill="x", pady=(3, 0))
    info_row = ttk.Frame(prog_frame)
    info_row.pack(fill="x", pady=(2, 2))
    detail_var = tk.StringVar(value="")
    ttk.Label(info_row, textvariable=detail_var, foreground="#4b5563", font=FONT_S).pack(side="left")
    overall_var = tk.StringVar(value="总进度：等待开始")
    ttk.Label(info_row, textvariable=overall_var, foreground=HINT, font=FONT_S).pack(side="right")
    progress = ttk.Progressbar(prog_frame, mode="determinate", maximum=1, value=0)
    progress.pack(fill="x")

    # ---------- 日志 ----------
    log_frame = ttk.Frame(body)
    log_frame.pack(fill="x", pady=(6, 0))
    log_text = tk.Text(log_frame, height=3, bg="#ffffff", fg=FG, relief="flat", font=FONT_S,
                       wrap="word", padx=8, pady=5, highlightthickness=1, highlightbackground="#e5e7eb", state="disabled")
    log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=log_text.yview)
    log_text.configure(yscrollcommand=log_scroll.set)
    log_scroll.pack(side="right", fill="y")
    log_text.pack(side="left", fill="both", expand=True)
    log_text.tag_configure("ok", foreground="#15803d")
    log_text.tag_configure("fail", foreground="#b91c1c")
    log_text.tag_configure("warn", foreground="#b45309")
    log_text.tag_configure("dim", foreground="#6b7280")
    log_text.tag_configure("head", font=("Microsoft YaHei UI", 9, "bold"), foreground="#111827")

    # ---------- 底部按钮 ----------
    btn_frame = ttk.Frame(body)
    start_btn = ttk.Button(btn_frame, text="开始生成字幕", style="Accent.TButton", command=lambda: app.start())
    start_btn.pack(side="left")
    stop_btn = ttk.Button(btn_frame, text="停止", command=lambda: app.stop(), state="disabled")
    stop_btn.pack(side="left", padx=(10, 0))
    ttk.Separator(btn_frame, orient="vertical").pack(side="left", fill="y", padx=12, pady=2)
    ttk.Label(btn_frame, text="试看前").pack(side="left")
    try:
        saved_minutes = float(settings.get("demo_minutes", 5) or 5)
    except (TypeError, ValueError):
        saved_minutes = 5.0
    demo_min_var = tk.StringVar(value=("%g" % saved_minutes))
    demo_min_entry = ttk.Entry(btn_frame, textvariable=demo_min_var, width=4, font=FONT, justify="center")
    demo_min_entry.pack(side="left", padx=4, ipady=2)
    ttk.Label(btn_frame, text="分钟").pack(side="left")
    demo_btn = ttk.Button(btn_frame, text="生成试看", command=lambda: app.start_demo())
    demo_btn.pack(side="left", padx=(6, 0))
    reset_btn = ttk.Button(btn_frame, text="恢复默认参数", command=lambda: app.reset_defaults())
    reset_btn.pack(side="right")
    preview_btn = ttk.Button(btn_frame, text="预览命令", command=lambda: app.preview_cmd())
    preview_btn.pack(side="right", padx=(0, 10))
    demo_hint = ttk.Label(body, text="试看：截取开头几分钟生成字幕到“试看”文件夹，先看效果再处理完整视频。默认试看列表第一个；选中某项则试看该项。",
                          foreground=HINT, font=FONT_S, wraplength=760, justify="left")

    # ---------- 固定底部区域：进度、日志、操作按钮始终贴在窗口下方，中间参数区自适应伸缩 ----------
    for _w in (lf_dir, notebook, prog_frame, log_frame, btn_frame, demo_hint):
        _w.pack_forget()
    lf_dir.pack(side="top", fill="x")
    demo_hint.pack(side="bottom", fill="x", pady=(4, 0))
    btn_frame.pack(side="bottom", fill="x", pady=(8, 0))
    log_frame.pack(side="bottom", fill="x", pady=(6, 0))
    prog_frame.pack(side="bottom", fill="x", pady=(6, 0))
    notebook.pack(side="top", fill="both", expand=True, pady=(8, 0))

    def append_log(text, tag=None):
        log_text.configure(state="normal")
        if tag:
            log_text.insert("end", text, tag)
        else:
            log_text.insert("end", text)
        log_text.see("end")
        log_text.configure(state="disabled")

    class App:
        def __init__(self):
            self.queue = queue.Queue()
            self.running = False
            self.stop_event = threading.Event()
            self.registry = ProcRegistry()
            # 正在处理的视频：序号 -> {name, elapsed, pct, est, eta, speed, reported}
            self.active = {}
            self.completed = 0      # 本次已完成的视频数
            self.total_n = 0        # 本次待处理总数
            self.jobs_running = 1   # 本次任务实际并行数
            self.inputs = [add_files_btn, clear_btn, path_list, chk_recursive, chk_skip, chk_force,
                           out_entry, out_btn, model_dir_entry, model_dir_btn, reload_models_btn,
                           demo_min_entry, demo_btn, bench_btn] + fmt_widgets
            self.last_args = []
            self.apply_saved(settings)
            try:
                update_auto_info()   # 恢复上次保存的模型/设备后，再刷新一次“当前模型”的并行实测提示
            except Exception:
                pass

        # ---------- 设置读写 ----------
        def apply_saved(self, data):
            params = data.get("params", {}) if isinstance(data, dict) else {}
            for key, f in fields.items():
                if key not in params:
                    continue
                p = f["param"]
                kind = p["kind"]
                sv = params[key]
                try:
                    if kind in ("flag", "bool"):
                        f["var"].set(bool(sv))
                    elif kind == "choice":
                        if sv in f["map"]:
                            f["var"].set(sv)
                        else:
                            for disp, val in f["map"].items():
                                if val == sv:
                                    f["var"].set(disp)
                                    break
                    elif kind == "tri":
                        f["var"].set(sv if sv in f["map"] else "默认（不设置）")
                    elif kind == "pair":
                        f["var1"].set(str(sv[0]))
                        f["var2"].set(str(sv[1]))
                    else:
                        f["var"].set("" if sv is None else str(sv))
                except Exception:
                    pass

        def snapshot(self):
            params = {}
            for key, f in fields.items():
                kind = f["param"]["kind"]
                if kind in ("flag", "bool"):
                    params[key] = bool(f["var"].get())
                elif kind == "pair":
                    params[key] = [f["var1"].get(), f["var2"].get()]
                else:
                    params[key] = f["var"].get()
            return params

        def save_settings(self):
            try:
                dm = float(demo_min_var.get().strip() or 5)
            except ValueError:
                dm = 5.0
            data = {
                "params": self.snapshot(),
                "formats": [fmt for fmt in FORMAT_ORDER if format_vars[fmt].get()],
                "recursive": bool(recursive_var.get()),
                "skip_existing": bool(skip_var.get()),
                "force": bool(force_var.get()),
                "output_dir": output_dir_var.get().strip().strip('"'),
                "model_dir": model_dir_var.get().strip().strip('"'),
                "parallel": parallel_choices.get(parallel_var.get(), "auto"),
                "auto_jobs": settings.get("auto_jobs"),
                "auto_jobs_by_sig": settings.get("auto_jobs_by_sig"),
                "demo_minutes": dm,
                "last_dir": last_dir(),
                "last_paths": list(paths),
                "last_folder": paths[0] if paths else "",
            }
            try:
                settings_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError:
                pass

        def reset_defaults(self):
            if self.running:
                return
            for key, f in fields.items():
                p = f["param"]
                d = p["default"]
                kind = p["kind"]
                try:
                    if kind in ("flag", "bool"):
                        f["var"].set(bool(d))
                    elif kind == "choice":
                        f["var"].set(display_of(p, d))
                    elif kind == "tri":
                        f["var"].set("默认（不设置）")
                    elif kind == "pair":
                        f["var1"].set(str(d[0]))
                        f["var2"].set(str(d[1]))
                    else:
                        f["var"].set("" if d is None else str(d))
                except Exception:
                    pass
            for fmt in FORMAT_ORDER:
                format_vars[fmt].set(fmt == "srt")
            recursive_var.set(True)
            skip_var.set(True)
            force_var.set(False)
            output_dir_var.set("")
            parallel_var.set(list(parallel_choices)[0])
            update_auto_info()
            append_log("已恢复默认参数。\n", "dim")
            status_var.set("已恢复默认参数。")

        # ---------- 收集参数 ----------
        def collect(self):
            args, values, errors = [], {}, []
            for key, f in fields.items():
                p = f["param"]
                kind = p["kind"]
                d = p["default"]
                ed = p.get("edef", d)   # 引擎自带默认值：只有和它不同才需要显式传参
                if kind == "flag":
                    val = bool(f["var"].get())
                    values[key] = val
                    if not p["core"] and val:
                        args += [f"--{p['flag']}"]
                elif kind == "bool":
                    val = bool(f["var"].get())
                    values[key] = val
                    if val != ed:
                        args += [f"--{p['flag']}", "True" if val else "False"]
                elif kind == "choice":
                    val = f["map"].get(f["var"].get(), d)
                    values[key] = val
                    if not p["core"] and val != ed and val is not None:
                        args += [f"--{p['flag']}", str(val)]
                elif kind == "tri":
                    val = f["map"].get(f["var"].get())
                    values[key] = val
                    if val is not None:
                        args += [f"--{p['flag']}", "True" if val else "False"]
                elif kind in ("int", "float"):
                    raw = f["var"].get().strip()
                    if raw == "":
                        if d is None:
                            values[key] = None
                            continue
                        errors.append(f"「{p['label']}」不能为空")
                        continue
                    try:
                        val = int(raw) if kind == "int" else float(raw)
                    except ValueError:
                        errors.append(f"「{p['label']}」要填{'整数' if kind == 'int' else '数字'}，当前是：{raw}")
                        continue
                    if p["lo"] is not None and val < p["lo"]:
                        errors.append(f"「{p['label']}」不能小于 {p['lo']}")
                        continue
                    if p["hi"] is not None and val > p["hi"]:
                        errors.append(f"「{p['label']}」不能大于 {p['hi']}")
                        continue
                    values[key] = val
                    if val != ed:
                        args += [f"--{p['flag']}", str(val)]
                elif kind == "text":
                    raw = f["var"].get().strip()
                    if raw == "":
                        if d not in (None, ""):
                            errors.append(f"「{p['label']}」不能为空（可填 None 禁用）")
                            continue
                        values[key] = None
                        continue
                    values[key] = raw
                    if raw != ed:
                        args += [f"--{p['flag']}", raw]
                elif kind == "pair":
                    r1 = f["var1"].get().strip()
                    r2 = f["var2"].get().strip()
                    try:
                        n1 = float(r1) if r1 else 0.0
                        n2 = float(r2) if r2 else 3.0
                    except ValueError:
                        errors.append(f"「{p['label']}」两个值都要填数字")
                        continue
                    if not (-70 <= n1 <= 0):
                        errors.append(f"「{p['label']}」噪声容限范围是 -70 ~ 0")
                        continue
                    if not (0.1 <= n2 <= 10):
                        errors.append(f"「{p['label']}」最短静音范围是 0.1 ~ 10 秒")
                        continue
                    values[key] = (n1, n2)
                    if n1 != 0:
                        args += [f"--{p['flag']}", str(n1), str(n2)]
            return values, args, errors

        def selected_formats(self):
            if format_vars["all"].get():
                return ["all"]
            return [fmt for fmt in FORMAT_ORDER if fmt != "all" and format_vars[fmt].get()]

        def build_opts(self):
            values, args, errors = self.collect()
            if not self.selected_formats():
                errors.append("输出格式至少要勾一个")
            out_dir = output_dir_var.get().strip().strip('"').strip("'")
            if out_dir and not os.path.isdir(out_dir):
                try:
                    os.makedirs(out_dir, exist_ok=True)
                except OSError as exc:
                    errors.append(f"输出文件夹无法创建：{out_dir}（{exc}）")
            mdir = model_dir_var.get().strip().strip('"').strip("'")
            if mdir:
                found = available_models(mdir)
                if not found:
                    errors.append(f"模型文件夹里没找到可用模型（需要 faster-whisper-xxx 子文件夹和 model.bin）：{mdir}")
                elif values.get("model") and values.get("model") not in found:
                    errors.append(f"模型文件夹里没有模型「{values.get('model')}」，请点“重新扫描”或改选模型")
            if errors:
                return None, values, args, errors
            opts = argparse.Namespace(
                model=values.get("model"), lang=values.get("lang"), device=values.get("device"),
                compute=values.get("compute"), task=values.get("task", "transcribe"),
                formats=self.selected_formats(), output_dir=out_dir or None,
                postfix=bool(values.get("postfix", False)),
                force=bool(force_var.get()), skip_existing=bool(skip_var.get()),
                recursive=bool(recursive_var.get()), extra_args=args,
                model_dir=model_dir_var.get().strip().strip('"') or None,
            )
            return opts, values, args, []

        # ---------- 预览命令 ----------
        def preview_cmd(self):
            opts, _, args, errors = self.build_opts()
            if errors:
                messagebox.showerror("参数有误", "\n".join(errors))
                return
            base = next((p for p in paths if os.path.isdir(p)), r"D:\视频")
            fake = Path(base) / "示例视频.mp4"
            cmd = build_engine_cmd(fake, opts)
            text = subprocess.list2cmdline(cmd)
            win = tk.Toplevel(root)
            win.title("将执行的引擎命令")
            win.geometry("860x300")
            win.configure(bg=BG)
            ttk.Label(win, text="下面是处理每个视频时实际传给 Faster-Whisper 引擎的命令（示例视频名会替换成真实文件）：", foreground=HINT, font=FONT_S, wraplength=820, justify="left").pack(anchor="w", padx=14, pady=(12, 6))
            box = tk.Text(win, wrap="word", font=("Consolas", 9), bg="#ffffff", fg=FG, relief="flat", padx=10, pady=8, highlightthickness=1, highlightbackground="#e5e7eb")
            box.pack(fill="both", expand=True, padx=14)
            box.insert("1.0", text)
            box.configure(state="disabled")

            def copy_cmd():
                win.clipboard_clear()
                win.clipboard_append(text)
                copy_btn.configure(text="已复制")

            copy_btn = ttk.Button(win, text="复制命令", command=copy_cmd)
            copy_btn.pack(anchor="e", padx=14, pady=10)

        # ---------- 界面状态 ----------
        def set_inputs_state(self, state):
            for w in self.inputs:
                try:
                    w.configure(state=state)
                except Exception:
                    pass
            try:
                parallel_combo.configure(state="readonly" if state == "normal" else "disabled")
            except Exception:
                pass
            for tab in tabs.values():
                for child in tab.winfo_children():
                    try:
                        cls = child.winfo_class()
                        if cls == "TEntry":
                            child.configure(state=state)
                        elif cls == "TCombobox":
                            child.configure(state="readonly" if state == "normal" else "disabled")
                    except Exception:
                        pass

        # ---------- 并行数：解析 / 显存提醒 / 本机测试 ----------
        def resolve_jobs(self, opts):
            """把“同时处理视频数”的选择变成数字：自动=找当前模型/设备自己的实测记录，没测过就按空闲显存估算"""
            mode = parallel_choices.get(parallel_var.get(), "auto")
            if mode != "auto":
                return max(1, min(MAX_JOBS, int(mode)))
            rec = find_jobs_record(settings, jobs_signature(opts))
            if rec:
                try:
                    return max(1, min(MAX_JOBS, int(rec["jobs"])))
                except (TypeError, ValueError):
                    pass
            return auto_jobs_heuristic(opts)

        def confirm_jobs_memory(self, opts, jobs):
            """手动选多个时先看看显存够不够，不够就提醒（用户仍可选择继续）"""
            if jobs <= 1 or str(getattr(opts, "device", "cuda")).lower() == "cpu":
                return True
            info = gpu_memory_info()
            if not info:
                return True
            used, total = info
            free = max(0, total - used)
            need = estimate_proc_vram_mb(opts) * jobs
            if free - need >= 256:
                return True
            return messagebox.askyesno(
                "显存可能不够",
                f"当前显卡空闲显存约 {free} MB，同时处理 {jobs} 个「{opts.model}」预计需要约 {int(need)} MB。\n\n"
                "显存不够时电脑会明显变慢，个别视频也可能失败。\n"
                "建议改成“自动”，或先点“测试最佳并行数”让程序实测。\n\n仍然要继续吗？",
            )

        def begin_run(self, status_text, jobs=1):
            """开始一次任务前的界面准备"""
            self.running = True
            self.stop_event.clear()
            self.registry = ProcRegistry()
            self.active = {}
            self.completed = 0
            self.total_n = 0
            self.jobs_running = max(1, int(jobs or 1))
            log_text.configure(state="normal")
            log_text.delete("1.0", "end")
            log_text.configure(state="disabled")
            progress.configure(maximum=1, value=0)
            overall_var.set("总进度：正在准备…")
            detail_var.set("")
            try:
                file_progress.stop()
                file_progress.configure(value=0)
            except Exception:
                pass
            status_var.set(status_text)
            start_btn.configure(state="disabled", text="正在处理…")
            demo_btn.configure(state="disabled")
            stop_btn.configure(state="normal")
            self.set_inputs_state("disabled")

        def refresh_active_text(self):
            """状态行：单个任务显示真实进度/剩余时间/速度；并行时显示各任务的百分比和已用时"""
            if not self.active:
                return
            items = list(self.active.values())
            if len(items) == 1:
                a = items[0]
                head = f"已用时 {fmt_time(a['elapsed'])}"
                if not a["reported"] and a["pct"] <= 0:
                    detail_var.set(head + " ｜ 正在启动引擎…")
                    return
                bits = [head, f"进度约 {a['pct']:.0f}%" if a["est"] else f"进度 {a['pct']:.0f}%"]
                eta = a.get("eta")
                if a["pct"] < 100 and isinstance(eta, (int, float)) and eta >= 1:
                    bits.append(f"剩余约 {fmt_clock(eta)}")
                speed = a.get("speed")
                if isinstance(speed, (int, float)) and speed > 0:
                    bits.append(f"速度 {speed:.1f}×")
                if a["pct"] >= 100:
                    bits.append("正在写入字幕…")
                detail_var.set(" ｜ ".join(bits))
            else:
                parts = []
                for a in items[:4]:
                    tag = f"约{a['pct']:.0f}%" if a["est"] else f"{a['pct']:.0f}%"
                    parts.append(f"{shorten(a['name'], 18)} {tag} · {fmt_time(a['elapsed'])}")
                more = f" 等 {len(items)} 个" if len(items) > 4 else ""
                detail_var.set(f"并行 {len(items)} 个：" + " ｜ ".join(parts) + more)

        def _refresh_file_bar(self):
            """上面那条进度条：当前视频实际进度；并行时取所有在跑任务的平均进度"""
            if not self.active:
                return
            vals = [max(0.0, min(100.0, float(a["pct"]))) for a in self.active.values()]
            try:
                file_progress.configure(value=sum(vals) / len(vals))
            except Exception:
                pass

        def _refresh_overall_bar(self):
            """下面那条进度条：已完成文件数 + 在跑任务的小数进度，让整批进度连续往前走"""
            if self.total_n <= 0:
                return
            done_frac = self.completed + sum(
                max(0.0, min(100.0, float(a["pct"]))) for a in self.active.values()) / 100.0
            done_frac = min(float(self.total_n), done_frac)
            try:
                progress.configure(value=done_frac)
            except Exception:
                pass
            pct_all = int(done_frac / self.total_n * 100.0)
            par = f"，同时 {self.jobs_running} 个" if self.jobs_running > 1 else ""
            overall_var.set(f"总进度：{self.completed} / {self.total_n}（{pct_all}%{par}）")

        def start(self):
            if self.running:
                return
            if not paths:
                messagebox.showwarning("提示", "请先点“添加视频文件…”选择要处理的视频。")
                return
            missing = [p for p in paths if not os.path.exists(p)]
            if missing:
                messagebox.showerror("提示", "下面这些路径找不到了，请在列表里右键移除后再开始：\n" + "\n".join(missing[:8]))
                return
            opts, values, args, errors = self.build_opts()
            if errors:
                messagebox.showerror("参数有误", "\n".join(errors))
                return
            jobs = self.resolve_jobs(opts)
            if not self.confirm_jobs_memory(opts, jobs):
                return
            update_auto_info(opts)
            self.last_args = list(args)
            self.save_settings()
            status = "正在扫描视频…" + (f"（同时处理 {jobs} 个视频）" if jobs > 1 else "")
            self.begin_run(status, jobs)
            threading.Thread(target=self.worker, args=(list(paths), opts, jobs), daemon=True).start()

        def start_demo(self):
            if self.running:
                return
            if not paths:
                messagebox.showwarning("提示", "请先点“添加视频文件…”选择要处理的视频。")
                return
            try:
                minutes = float(demo_min_var.get().strip())
            except ValueError:
                messagebox.showerror("参数有误", "“试看前 __ 分钟”要填数字，例如 5")
                return
            if not (0.2 <= minutes <= 180):
                messagebox.showerror("参数有误", "试看时长请填 0.2 ~ 180 分钟之间的数字（默认 5 分钟）")
                return
            # 列表里选中了哪个就试看哪个；没选就试看列表里的第一个
            sel = [paths[i] for i in list(path_list.curselection()) if 0 <= i < len(paths)]
            sources = sel or [paths[0]]
            missing = [p for p in sources if not os.path.exists(p)]
            if missing:
                messagebox.showerror("提示", "下面这些路径找不到了，请在列表里右键移除后再试：\n" + "\n".join(missing[:8]))
                return
            opts, values, args, errors = self.build_opts()
            if errors:
                messagebox.showerror("参数有误", "\n".join(errors))
                return
            jobs = self.resolve_jobs(opts)
            update_auto_info(opts)
            self.last_args = list(args)
            self.save_settings()
            self.begin_run(f"正在准备试看（前 {minutes:g} 分钟）…", jobs)
            threading.Thread(target=self.demo_worker, args=(sources, opts, minutes, jobs), daemon=True).start()

        def run_benchmark(self):
            """用当前模型和参数，对列表里第一个视频的开头一小段实测 1~4 并发，挑出本机最佳并行数"""
            if self.running:
                return
            if not paths:
                messagebox.showwarning("提示", "请先添加至少一个视频文件；测试会截取其中一个视频的开头约 45 秒来跑，不会改动你的原视频和字幕。")
                return
            sample = None
            for idx in list(path_list.curselection()):
                if 0 <= idx < len(paths) and os.path.isfile(paths[idx]):
                    sample = paths[idx]
                    break
            if sample is None:
                for p in paths:
                    if os.path.isfile(p):
                        sample = p
                        break
            if sample is None:
                for p in paths:
                    if os.path.isdir(p):
                        found = find_videos([p], recursive=False)
                        if found:
                            sample = str(found[0])
                            break
            if not sample:
                messagebox.showwarning("提示", "在列表里没找到可以直接测试的视频文件，请添加一个具体视频文件或含视频的文件夹。")
                return
            opts, values, args, errors = self.build_opts()
            if errors:
                messagebox.showerror("参数有误", "\n".join(errors))
                return
            self.last_args = list(args)
            self.begin_run(f"正在测试最佳并行数（用 {opts.model} 实测 1~{MAX_JOBS} 个同时处理）…", 1)
            try:
                file_progress.configure(value=0)
            except Exception:
                pass
            threading.Thread(target=self.bench_worker, args=(sample, opts), daemon=True).start()

        def bench_worker(self, sample, opts):
            q = self.queue
            try:
                log_path = new_log_file()
                q.put(("log", f"开始测试最佳并行数：样例 {Path(sample).name}，模型 {opts.model}，设备 {opts.device}/{opts.compute}\n", "head"))
                q.put(("log", "测试只截取开头约 45 秒到临时文件夹运行，不会改动原视频和已生成的字幕。\n", "dim"))
                result = benchmark_jobs(
                    sample, opts, log_path, stop_event=self.stop_event, registry=self.registry,
                    on_progress=lambda text, pct=None: q.put(("bench_progress", text, pct)),
                )
                q.put(("done", {"bench": True, "log_path": str(log_path), **result}))
            except Exception as exc:
                import traceback
                q.put(("fatal", f"{exc}\n{traceback.format_exc()}"))

        def stop(self):
            if not self.running:
                return
            self.stop_event.set()
            status_var.set("正在停止…")
            self.registry.kill_all()

        # ---------- 后台线程：试看（截取前 N 分钟生成字幕） ----------
        def demo_worker(self, sources, opts, minutes, jobs=1):
            q = self.queue
            try:
                log_path = new_log_file()
                limit = minutes * 60.0
                q.put(("log", f"试看模式：截取每个视频的前 {minutes:g} 分钟生成字幕（模型 {opts.model}，语言 {opts.lang}，排版参数与正式生成相同）\n", "head"))
                if getattr(opts, "model_dir", None):
                    q.put(("log", f"模型文件夹：{opts.model_dir}\n", "dim"))
                videos = find_videos(sources, recursive=opts.recursive)
                if any(os.path.isdir(s) for s in sources):
                    videos = videos[:1]   # 选了文件夹时只试看里面的第一个视频，避免一下子跑太多
                if not videos:
                    q.put(("done", {"demo": True, "total": 0, "skipped": 0, "done": [], "empty": [], "failed": [], "demos": [], "stopped": False, "elapsed": 0, "log_path": str(log_path)}))
                    return
                q.put(("total", len(videos), 0, len(videos)))
                t_all = time.time()
                done, empty, failed, demos = [], [], [], []
                stopped = False
                lock = threading.Lock()
                finished = [0]
                n_total = len(videos)

                def do_one(i, v):
                    nonlocal stopped
                    if self.stop_event.is_set():
                        with lock:
                            stopped = True
                        return
                    q.put(("file_start", i, n_total, f"试看：{v.name}"))

                    def on_update(info, i=i, name=v.name):
                        q.put(("progress", i, name, info))

                    out_dir = Path(opts.output_dir) if getattr(opts, "output_dir", None) else v.parent
                    demo_dir = out_dir / "试看"
                    try:
                        demo_dir.mkdir(parents=True, exist_ok=True)
                    except OSError as exc:
                        hint = f"无法创建试看文件夹：{exc}"
                        with lock:
                            failed.append((str(v), hint))
                            finished[0] += 1
                            seq = finished[0]
                        q.put(("file_done", "fail", str(v), 0, hint, i, n_total, seq))
                        return

                    # 1) 无损截取前 N 分钟（不重新编码，几秒钟就完成）
                    clip = demo_dir / f"{v.stem}_前{minutes:g}分钟.mkv"
                    target = clip
                    cut_ok = cut_clip(v, clip, limit)
                    if not cut_ok:
                        # 截取失败就直接对原视频生成试看字幕（输出到试看文件夹）
                        try:
                            if clip.exists():
                                clip.unlink()
                        except OSError:
                            pass
                        target = v
                        q.put(("log", f"提示：截取片段失败，改为直接对原视频生成试看字幕（仍只用于试看效果）：{v.name}\n", "warn"))

                    demo_opts = argparse.Namespace(**vars(opts))
                    demo_opts.output_dir = str(demo_dir)
                    demo_opts.formats = ["srt"]
                    demo_opts.postfix = False
                    demo_opts.force = True
                    demo_opts.skip_existing = False
                    demo_opts.recursive = False

                    try:
                        status, elapsed, hint = transcribe_one(
                            target, demo_opts, log_path, on_update=on_update,
                            stop_event=self.stop_event, proc_holder=self.registry,
                        )
                    except Exception as exc:
                        status, elapsed, hint = "fail", 0.0, str(exc)
                    if status == "stopped":
                        with lock:
                            stopped = True
                        return
                    srt = demo_dir / (target.stem + ".srt")
                    with lock:
                        if status == "ok":
                            done.append(str(v))
                            demos.append({"video": str(v), "clip": str(target) if cut_ok else "", "srt": str(srt)})
                        elif status == "empty":
                            empty.append((str(v), hint))
                        else:
                            failed.append((str(v), hint))
                        finished[0] += 1
                        seq = finished[0]
                    q.put(("file_done", status, str(v), elapsed, hint, i, n_total, seq))

                with ThreadPoolExecutor(max_workers=max(1, int(jobs))) as ex:
                    list(ex.map(lambda iv: do_one(*iv), enumerate(videos, 1)))
                if self.stop_event.is_set():
                    stopped = True
                q.put(("done", {
                    "demo": True, "total": len(videos), "skipped": 0, "done": done, "empty": empty,
                    "failed": failed, "demos": demos, "stopped": stopped, "elapsed": time.time() - t_all,
                    "log_path": str(log_path),
                }))
            except Exception as exc:
                import traceback
                q.put(("fatal", f"{exc}\n{traceback.format_exc()}"))

        # ---------- 后台线程 ----------
        def worker(self, sources, opts, jobs=1):
            q = self.queue
            try:
                log_path = new_log_file()
                q.put(("log", f"模型：{opts.model}    语言：{opts.lang}    任务：{opts.task}    设备：{opts.device}/{opts.compute}    格式：{' '.join(opts.formats)}\n", "dim"))
                if getattr(opts, "model_dir", None):
                    q.put(("log", f"模型文件夹：{opts.model_dir}\n", "dim"))
                if opts.extra_args:
                    q.put(("log", "附加参数：" + " ".join(opts.extra_args) + "\n", "dim"))
                if jobs > 1:
                    q.put(("log", f"并行：同时处理 {jobs} 个视频（每个视频仍是独立引擎、独立输出，字幕质量不受影响）\n", "dim"))
                q.put(("log", f"已选路径 {len(sources)} 项，正在扫描视频…\n", "dim"))
                videos = find_videos(sources, recursive=opts.recursive)
                if not videos:
                    q.put(("done", {"total": 0, "skipped": 0, "done": [], "empty": [], "failed": [], "stopped": False, "elapsed": 0, "log_path": str(log_path)}))
                    return
                index = DirIndex()
                todo, skipped = [], 0
                for v in videos:
                    if should_skip(index, v, opts):
                        skipped += 1
                    else:
                        todo.append(v)
                q.put(("total", len(todo), skipped, len(videos)))
                if not todo:
                    q.put(("done", {"total": len(videos), "skipped": skipped, "done": [], "empty": [], "failed": [], "stopped": False, "elapsed": 0, "log_path": str(log_path)}))
                    return

                t_all = time.time()
                done, empty, failed = [], [], []
                stopped = False
                lock = threading.Lock()
                finished = [0]
                n_total = len(todo)

                def do_one(i, v):
                    nonlocal stopped
                    if self.stop_event.is_set():
                        with lock:
                            stopped = True
                        return
                    q.put(("file_start", i, n_total, str(v)))

                    def on_update(info, i=i, name=v.name):
                        q.put(("progress", i, name, info))

                    try:
                        status, elapsed, hint = transcribe_one(
                            v, opts, log_path, on_update=on_update,
                            stop_event=self.stop_event, proc_holder=self.registry,
                        )
                    except Exception as exc:
                        status, elapsed, hint = "fail", 0.0, str(exc)
                    if status == "stopped":
                        with lock:
                            stopped = True
                        return
                    with lock:
                        if status == "ok":
                            done.append(str(v))
                        elif status == "empty":
                            empty.append((str(v), hint))
                        else:
                            failed.append((str(v), hint))
                        finished[0] += 1
                        seq = finished[0]
                    q.put(("file_done", status, str(v), elapsed, hint, i, n_total, seq))

                with ThreadPoolExecutor(max_workers=max(1, int(jobs))) as ex:
                    list(ex.map(lambda iv: do_one(*iv), enumerate(todo, 1)))
                if self.stop_event.is_set():
                    stopped = True
                q.put(("done", {
                    "total": len(videos), "skipped": skipped, "done": done, "empty": empty,
                    "failed": failed, "stopped": stopped, "elapsed": time.time() - t_all,
                    "log_path": str(log_path),
                }))
            except Exception as exc:
                import traceback
                q.put(("fatal", f"{exc}\n{traceback.format_exc()}"))

        # ---------- 主线程刷新界面 ----------
        def poll(self):
            try:
                while True:
                    msg = self.queue.get_nowait()
                    kind = msg[0]
                    if kind == "log":
                        append_log(msg[1], msg[2])
                    elif kind == "total":
                        _, todo_n, skipped, total_n = msg[:4]
                        self.total_n = todo_n
                        progress.configure(maximum=max(todo_n, 1), value=0)
                        file_progress.configure(value=0)
                        if todo_n == 0:
                            overall_var.set(f"总进度：0 / 0（共 {total_n} 个视频，全部已有字幕）")
                            status_var.set(f"共 {total_n} 个视频，全部已有字幕，无需处理。")
                        else:
                            par = f"，同时处理 {self.jobs_running} 个" if self.jobs_running > 1 else ""
                            overall_var.set(f"总进度：0 / {todo_n}（共 {total_n} 个视频，跳过已有字幕 {skipped} 个{par}）")
                            status_var.set(f"共 {total_n} 个视频：已有字幕跳过 {skipped} 个，待处理 {todo_n} 个")
                            append_log(f"待处理 {todo_n} 个（跳过已有字幕 {skipped} 个），开始处理…\n", "head")
                    elif kind == "file_start":
                        _, i, n, path_str = msg
                        is_demo = path_str.startswith("试看：")
                        name = path_str[3:] if is_demo else Path(path_str).name
                        self.active[i] = {"name": name, "elapsed": 0.0, "pct": 0.0, "est": True,
                                          "eta": None, "speed": None, "reported": False}
                        if self.jobs_running > 1:
                            status_var.set(f"正在处理 {shorten(name, 34)}（同时 {self.jobs_running} 个，已完成 {self.completed}/{n}）")
                        elif is_demo:
                            status_var.set(f"正在生成试看 {i}/{n}：{shorten(name, 44)}")
                        else:
                            status_var.set(f"正在处理 {i}/{n}：{shorten(name, 46)}")
                        detail_var.set("已用时 00:00 ｜ 正在启动引擎…")
                        self._refresh_file_bar()
                        self._refresh_overall_bar()
                    elif kind == "progress":
                        # 引擎实际输出的百分比/剩余时间/速度直接驱动进度条与状态行
                        _, i, name, info = msg
                        elapsed_now = float(info.get("elapsed", 0) or 0)
                        real_pct = info.get("percent")
                        if real_pct is not None:
                            pct, est = float(real_pct), False
                            eta = info.get("eta")
                            speed = info.get("speed")
                            if not isinstance(speed, (int, float)):
                                speed = info.get("speed_est")
                        else:
                            pct, est = float(info.get("est_percent", 0.0) or 0.0), True
                            eta = info.get("est_eta", info.get("eta"))
                            speed = info.get("speed_est", info.get("speed"))
                        self.active[i] = {"name": name, "elapsed": elapsed_now, "pct": pct, "est": est,
                                          "eta": eta, "speed": speed, "reported": real_pct is not None}
                        self.refresh_active_text()
                        self._refresh_file_bar()
                        self._refresh_overall_bar()
                    elif kind == "file_done":
                        _, status, path_str, elapsed, hint, i, n, seq = msg
                        self.active.pop(i, None)
                        self.completed = max(self.completed, int(seq))
                        if self.total_n <= 0:
                            self.total_n = n
                        if self.active:
                            self._refresh_file_bar()
                        else:
                            try:
                                file_progress.configure(value=100 if status in ("ok", "empty") else 0)
                            except Exception:
                                pass
                        self._refresh_overall_bar()
                        p = Path(path_str)
                        if status == "ok":
                            append_log(f"[{self.completed}/{n}] 完成  {p.name}   （用时 {fmt_time(elapsed)}）\n", "ok")
                        elif status == "empty":
                            append_log(f"[{self.completed}/{n}] 没识别出语音，已跳过  {p.name}   （用时 {fmt_time(elapsed)}）\n", "warn")
                        else:
                            append_log(f"[{self.completed}/{n}] 失败  {p.name}   {hint}   （用时 {fmt_time(elapsed)}）\n", "fail")
                        if self.active:
                            self.refresh_active_text()
                        elif status == "ok":
                            detail_var.set(f"上一个完成，用时 {fmt_time(elapsed)}")
                        elif status == "empty":
                            detail_var.set(f"上一个没有识别出语音，用时 {fmt_time(elapsed)}")
                        else:
                            detail_var.set(f"上一个失败，用时 {fmt_time(elapsed)}")
                    elif kind == "bench_progress":
                        status_var.set("正在测试最佳并行数…")
                        detail_var.set(msg[1])
                        if len(msg) > 2 and msg[2] is not None:
                            try:
                                file_progress.configure(value=max(0.0, min(100.0, float(msg[2]))))
                            except Exception:
                                pass
                        overall_var.set("并行测试中：只跑临时片段，不会改动原视频和字幕")
                    elif kind == "fatal":
                        append_log("\n出错了：\n" + msg[1] + "\n", "fail")
                        self.finish({"total": 0, "skipped": 0, "done": [], "empty": [], "failed": [("程序异常", msg[1])], "stopped": False, "elapsed": 0, "log_path": ""})
                    elif kind == "done":
                        self.finish(msg[1])
            except queue.Empty:
                pass
            try:
                root.after(100, self.poll)
            except Exception:
                pass

        def finish(self, s):
            self.running = False
            self.active = {}
            try:
                self.registry.kill_all()
            except Exception:
                pass
            self.registry = ProcRegistry()
            self.set_inputs_state("normal")
            start_btn.configure(state="normal", text="开始生成字幕")
            demo_btn.configure(state="normal")
            stop_btn.configure(state="disabled")
            try:
                file_progress.stop()
                file_progress.configure(value=0)
            except Exception:
                pass
            if s.get("bench"):
                self.finish_bench(s)
                return
            if s.get("demo"):
                self.finish_demo(s)
                return

            done_n, skipped_n = len(s.get("done", [])), s.get("skipped", 0)
            empty, failed = s.get("empty", []), s.get("failed", [])
            if s.get("stopped"):
                append_log("\n已手动停止。已经生成的字幕会保留，下次再运行会自动跳过。\n", "warn")
                overall_var.set(f"已停止：本次完成 {done_n} 个 · 跳过 {skipped_n} 个")
                detail_var.set("")
                status_var.set(f"已停止 · 本次完成 {done_n} 个 · 跳过 {skipped_n} 个")
            elif s.get("total", 0) == 0 and not failed:
                append_log("没有找到视频文件（支持 mp4 / mkv / avi / mov / ts / webm 等）。\n", "warn")
                overall_var.set("总进度：0 / 0（没有找到视频）")
                detail_var.set("")
                status_var.set("没有找到视频文件")
            elif not done_n and not empty and not failed:
                append_log("所有视频都已经有字幕了，不需要处理。\n", "ok")
                overall_var.set(f"总进度：0 / 0（共 {s.get('total', 0)} 个视频，全部已有字幕）")
                detail_var.set("")
                status_var.set(f"全部视频都已有字幕（共 {s.get('total', 0)} 个），无需处理")
            else:
                parts = [f"成功 {done_n} 个", f"跳过 {skipped_n} 个"]
                if empty:
                    parts.append(f"无语音 {len(empty)} 个")
                if failed:
                    parts.append(f"失败 {len(failed)} 个")
                append_log("\n" + "=" * 56 + "\n", "dim")
                append_log(f"全部结束，总用时 {fmt_time(s.get('elapsed', 0))}：" + "，".join(parts) + "\n", "head")
                for v, hint in empty:
                    append_log(f"  无语音：{v}\n", "warn")
                for v, hint in failed:
                    append_log(f"  失败：{v}\n        {hint}\n", "fail")
                append_log(f"详细日志：{s.get('log_path', '')}\n", "dim")
                overall_var.set("全部结束：" + " · ".join(parts) + f" · 总用时 {fmt_time(s.get('elapsed', 0))}")
                detail_var.set("")
                status_var.set(f"全部结束 · 成功 {done_n} · 跳过 {skipped_n}" + (f" · 失败 {len(failed)}" if failed else "") + f" · 用时 {fmt_time(s.get('elapsed', 0))}")
            if selftest:
                try:
                    out = dict(s)
                    out["args"] = self.last_args
                    print("SELFTEST_RESULT " + json.dumps(out, ensure_ascii=False))
                except Exception:
                    pass
                root.after(200, root.destroy)

        def finish_bench(self, s):
            """显示“测试最佳并行数”的结果，并保存到设置里（之后自动模式就按它来）"""
            results = s.get("results") or []
            best = max(1, min(MAX_JOBS, int(s.get("best") or 1)))

            def selftest_out():
                if selftest:
                    try:
                        print("SELFTEST_RESULT " + json.dumps(
                            {"bench": True, "best": best, "results": results,
                             "auto_jobs": settings.get("auto_jobs"),
                             "auto_jobs_by_sig": settings.get("auto_jobs_by_sig"),
                             "stopped": bool(s.get("stopped"))},
                            ensure_ascii=False))
                    except Exception:
                        pass
                    root.after(200, root.destroy)

            if s.get("stopped"):
                append_log("\n已手动停止并行测试，并行设置保持不变。\n", "warn")
                overall_var.set("并行测试已停止")
                detail_var.set("")
                status_var.set("已停止测试 · 并行设置保持不变")
                update_auto_info()
                selftest_out()
                return
            ok_results = [r for r in results if r.get("ok")]
            if not ok_results:
                append_log("\n并行测试失败：用当前模型/参数没能成功生成字幕，请查看日志或换“生成试看”排查。\n", "fail")
                overall_var.set("并行测试失败")
                detail_var.set("")
                status_var.set("并行测试失败（引擎未能成功运行），并行设置保持不变")
                update_auto_info()
                selftest_out()
                return
            lines = []
            for r in results:
                line = f"同时 {r.get('jobs')} 个：{'成功' if r.get('ok') else '失败'}，用时 {float(r.get('wall', 0)):.1f} 秒"
                if r.get("peak_mb"):
                    line += f"，显存峰值 {r['peak_mb']} MB"
                if r.get("ok") and r.get("rate"):
                    line += f"（约 {r['rate'] * 60:.1f} 个/分钟）"
                lines.append(line)
            model = s.get("model") or ""
            rec = {
                "jobs": best, "sig": s.get("sig") or "", "model": model, "results": results,
                "tested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            by_sig = jobs_sig_map(settings)
            if rec["sig"]:
                by_sig[rec["sig"]] = rec
            settings["auto_jobs_by_sig"] = by_sig
            settings["auto_jobs"] = rec             # 保留“最近一次实测”，兼容旧逻辑
            parallel_var.set(list(parallel_choices)[0])   # 切回“自动”，测试结果立刻生效
            update_auto_info()
            self.save_settings()
            append_log("\n并行测试结果（片段约 %g 秒，模型 %s）：\n" % (float(s.get("clip_seconds") or 0), model), "head")
            for line in lines:
                append_log("  " + line + "\n", "dim")
            append_log(f"本机最佳：同时处理 {best} 个（只对「{model}」和当前设备/精度生效，换模型会各用各的实测结果）。已切到“自动”，下次开始就按这个数并行。\n", "ok")
            overall_var.set(f"并行测试完成：最佳同时处理 {best} 个")
            detail_var.set("")
            status_var.set(f"测试完成：本机最佳同时处理 {best} 个（{model}）")
            if not selftest:
                try:
                    messagebox.showinfo("并行测试完成",
                                        f"本机用「{model}」的最佳同时处理数是 {best} 个。\n\n"
                                        "已自动设为“自动”，点“开始生成字幕”就会按这个数并行。\n"
                                        "注意：这个结果只对当前模型/设备/精度生效，换模型后请再测一次（各模型的实测结果会分别记住）。\n\n"
                                        + "\n".join(lines))
                except Exception:
                    pass
            selftest_out()

        def finish_demo(self, s):
            done_n = len(s.get("done", []))
            empty, failed = s.get("empty", []), s.get("failed", [])
            demos = s.get("demos", [])
            if s.get("stopped"):
                append_log("\n已手动停止试看。\n", "warn")
                overall_var.set(f"试看已停止：完成 {done_n} 个")
                detail_var.set("")
                status_var.set(f"已停止试看 · 完成 {done_n} 个")
            elif s.get("total", 0) == 0:
                append_log("没有找到视频文件（支持 mp4 / mkv / avi / mov / ts / webm 等）。\n", "warn")
                overall_var.set("试看：0 / 0（没有找到视频）")
                detail_var.set("")
                status_var.set("没有找到视频文件")
            else:
                parts = [f"试看成功 {done_n} 个"]
                if empty:
                    parts.append(f"无语音 {len(empty)} 个")
                if failed:
                    parts.append(f"失败 {len(failed)} 个")
                append_log("\n" + "=" * 56 + "\n", "dim")
                append_log(f"试看生成完毕，总用时 {fmt_time(s.get('elapsed', 0))}：" + "，".join(parts) + "\n", "head")
                for d in demos:
                    append_log(f"  试看片段：{d['clip'] or '（未截取，直接用原视频）'}\n  试看字幕：{d['srt']}\n", "ok")
                for v, hint in empty:
                    append_log(f"  无语音：{v}\n", "warn")
                for v, hint in failed:
                    append_log(f"  失败：{v}\n        {hint}\n", "fail")
                append_log(f"详细日志：{s.get('log_path', '')}\n", "dim")
                overall_var.set("试看结束：" + " · ".join(parts) + f" · 用时 {fmt_time(s.get('elapsed', 0))}")
                detail_var.set("")
                status_var.set("试看生成完毕：" + "，".join(parts) + "。打开“试看”文件夹里的片段即可预览字幕效果")
                if demos and not selftest:
                    d = demos[-1]
                    try:
                        target = d["clip"] or d["video"]
                        if messagebox.askyesno("试看生成完毕", f"试看字幕已生成：\n{d['srt']}\n\n是否现在打开试看片段查看效果？"):
                            os.startfile(target)
                    except Exception:
                        pass
            if selftest:
                try:
                    out = dict(s)
                    out["args"] = self.last_args
                    print("SELFTEST_RESULT " + json.dumps(out, ensure_ascii=False))
                except Exception:
                    pass
                root.after(200, root.destroy)

        def on_close(self):
            if self.running:
                if not messagebox.askyesno("退出", "还在生成字幕，确定要停止并退出吗？\n已完成的字幕会保留，下次运行会自动跳过。"):
                    return
                self.stop_event.set()
                self.registry.kill_all()
            self.save_settings()
            root.destroy()

    app = App()
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.after(100, app.poll)
    if selftest:
        if selftest_mode == "demo":
            if demo_minutes:
                demo_min_var.set("%g" % demo_minutes)
            root.after(300, app.start_demo)
        elif selftest_mode == "bench":
            root.after(300, app.run_benchmark)
        else:
            root.after(300, app.start)
    root.mainloop()
    return 0


def main():
    setup_console()
    argv = sys.argv[1:]
    if argv and argv[0] == "--selftest":
        return run_gui(argv[1:], selftest=True)
    if argv and argv[0] == "--selftest-bench":
        return run_gui([argv[1]] if len(argv) > 1 else [], selftest=True, selftest_mode="bench")
    if argv and argv[0] == "--selftest-demo":
        dm = None
        try:
            if len(argv) > 2:
                dm = float(argv[2])
        except ValueError:
            dm = None
        return run_gui([argv[1]] if len(argv) > 1 else [], selftest=True, selftest_mode="demo", demo_minutes=dm)
    if any(a.startswith("-") for a in argv):
        return cli_main(argv)
    return run_gui(argv)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已手动中断。下次再运行会自动跳过已经生成字幕的视频。")
        sys.exit(130)
