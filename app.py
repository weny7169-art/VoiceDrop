# -*- coding: utf-8 -*-
"""
VoiceDrop —— 按一下说话，把语音直接交给 AI（可选离线语音转文字）
- 触发方式：鼠标侧键（侧键1/2）或自定义键盘热键，按一下开始、再按一下结束
- 音频模式（默认，零模型）：录音保存为 MP3/WAV → 迷你胶囊/面板卡片原生拖放进 AI 聊天框，
  支持文件剪贴板 Ctrl+V、自动贴入、压缩长空白、试听、一键补转文字
- 文字模式（可选，需 sherpa-onnx + SenseVoice 模型）：Silero VAD 分段 + 词库 + 可选 AI 润色 +
  Ctrl+V 或模拟打字输入
"""

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import re
import shutil
import struct
import subprocess
import threading
import time
import traceback
import urllib.error
import urllib.request
import sys
import uuid
import wave

import numpy as np
import sounddevice as sd

try:  # 文字模式专用，音频模式不需要
    import sherpa_onnx
    HAS_SHERPA = True
except Exception:
    sherpa_onnx = None
    HAS_SHERPA = False

APP_NAME = "VoiceDrop"
APP_VERSION = "1.0.0"
if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(os.path.abspath(sys.executable))
    BUNDLE_DIR = getattr(sys, "_MEIPASS", APP_DIR)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
    BUNDLE_DIR = APP_DIR
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
HOTWORDS_PATH = os.path.join(APP_DIR, "hotwords.json")
RECORDINGS_DIR = os.path.join(APP_DIR, "recordings")
RECORDINGS_META = os.path.join(RECORDINGS_DIR, "index.json")

# 未在 config.json 里指定模型路径时，在程序同级 models/ 目录里找
DEFAULT_MODEL_DIR = os.path.join(APP_DIR, "models", "sensevoice-onnx")
DEFAULT_VAD_MODEL = os.path.join(APP_DIR, "models", "silero_vad.onnx")

SAMPLE_RATE = 16000
AUDIO_SAMPLE_RATE = 44100
VAD_WINDOW_SIZE = 512
WM_HOTKEY = 0x0312
WM_APP_RELOAD_HOTKEY = 0x8001

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008

VK_LBUTTON = 0x01
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_SHIFT = 0x10
VK_LWIN = 0x5B
VK_V = 0x56
KEYEVENTF_KEYUP = 0x0002

WH_MOUSE_LL = 14
WM_XBUTTONDOWN = 0x020B
WM_MBUTTONDOWN = 0x0207

CF_HDROP = 15
GMEM_MOVEABLE = 0x0002
GMEM_ZEROINIT = 0x0040
DROPEFFECT_COPY = 1
DRAGDROP_S_DROP = 0x00040100
DRAGDROP_S_CANCEL = 0x00040101
DRAGDROP_S_USEDEFAULTCURSORS = 0x00040102
MK_LBUTTON = 0x0001
CREATE_NO_WINDOW = 0x08000000

ORB_SIZE = 74          # 悬浮球窗口边长（含声波光环留白）
ORB_BALL_R = 28        # 球体半径（直径 56px，正常舒适大小）
ORB_SS = 4             # 抗锯齿超采样倍数
CHROMA_KEY = "#010203"  # 透明抠图色（界面其它地方不会用到）
PANEL_W = 436
PANEL_H = 476
CAPSULE_W = 256
CAPSULE_H = 50

# 短音频（<1.5 秒）时模型常见的"空耳"结果，直接视为没说话
SHORT_HALLUC = {"yeah", "thank you", "thanks", "okay", "hi", "hello", "嗯", "啊", "呃", "额", "哦"}

DEFAULT_CONFIG = {
    "mode": "audio",   # "text" | "audio"
    "model_dir": "",    # 留空 = 程序同级 models/sensevoice-onnx
    "vad_model": "",    # 留空 = 程序同级 models/silero_vad.onnx
    "ffmpeg_path": "",  # 留空 = 自动在 PATH / 程序同级目录查找
    "use_vad": True,
    "normalize_audio": True,
    "device": None,
    "auto_copy": True,
    "auto_paste": True,
    "paste_method": "ctrl_v",   # "ctrl_v" | "type"（模拟打字，兼容禁止粘贴的输入框）
    "append_mode": False,
    "remove_fillers": True,
    "paste_delay_ms": 60,
    "trigger": {"type": "mouse", "button": 1},   # button: 1=侧键1(后退键) 2=侧键2(前进键)
    "hotkey": {"mods": 0, "vk": 0x78, "text": "F9"},
    "orb_pos": None,
    "swallow_side_button": True,
    "ai_polish": {
        "enabled": False,
        "api_base": "http://127.0.0.1:11434/v1",
        "api_key": "",
        "model": "",
        "timeout_sec": 6.0,
    },
    "audio_mode": {
        "format": "mp3",        # "mp3" | "wav"
        "popup": "capsule",     # 录完弹出："capsule" 迷你胶囊 | "panel" 展开面板 | "none" 不弹
        "auto_copy_file": True,
        "auto_paste_file": False,
        "compress_long_silence": False,
        "silence_min_sec": 1.2,   # 超过这么长的纯静音才压缩
        "silence_keep_sec": 0.35, # 压缩后保留的停顿长度
        "max_files": 20,        # 0 表示不限制
        "bitrate": "64k",
    },
}


def resolve_model_paths(cfg):
    model_dir = (cfg.get("model_dir") or "").strip() or DEFAULT_MODEL_DIR
    vad_model = (cfg.get("vad_model") or "").strip() or DEFAULT_VAD_MODEL
    return model_dir, vad_model


def stt_unavailable_reason(cfg):
    """文字模式不可用时返回原因，可用时返回空字符串"""
    if not HAS_SHERPA:
        return "未安装 sherpa-onnx（pip install -r requirements-stt.txt）"
    model_dir, _ = resolve_model_paths(cfg)
    if not os.path.exists(os.path.join(model_dir, "model.int8.onnx")):
        return "未找到 SenseVoice 模型（见 README：放到 models/ 或在 config.json 填 model_dir）"
    return ""


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    cfg["trigger"] = dict(DEFAULT_CONFIG["trigger"])
    cfg["hotkey"] = dict(DEFAULT_CONFIG["hotkey"])
    cfg["ai_polish"] = dict(DEFAULT_CONFIG["ai_polish"])
    cfg["audio_mode"] = dict(DEFAULT_CONFIG["audio_mode"])
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                stored = json.load(f)
            for k, v in stored.items():
                if k == "ai_polish" and isinstance(v, dict):
                    cfg["ai_polish"].update(v)
                elif k == "audio_mode" and isinstance(v, dict):
                    cfg["audio_mode"].update(v)
                else:
                    cfg[k] = v
            if cfg.get("mode") not in ("text", "audio"):
                cfg["mode"] = "audio"
            # 兼容旧版配置：auto_expand=True → 展开面板
            am = cfg["audio_mode"]
            if "popup" not in (stored.get("audio_mode") or {}) and "auto_expand" in am:
                am["popup"] = "panel" if am.get("auto_expand") else "capsule"
            am.pop("auto_expand", None)
            if am.get("popup") not in ("capsule", "panel", "none"):
                am["popup"] = "capsule"
            if cfg.get("paste_method") not in ("ctrl_v", "type"):
                cfg["paste_method"] = "ctrl_v"
            if not isinstance(cfg.get("trigger"), dict):
                cfg["trigger"] = dict(DEFAULT_CONFIG["trigger"])
            if not isinstance(cfg.get("hotkey"), dict) or "vk" not in cfg["hotkey"]:
                cfg["hotkey"] = dict(DEFAULT_CONFIG["hotkey"])
        except Exception:
            pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


# ---------------------------------------------------------------- 文本后处理（词库 + 去口水 + AI 润色）
class TextProcessor:
    """负责热加载 hotwords.json、术语纠错、轻度去口水词以及可选的 AI 语义润色"""

    def __init__(self, hotwords_path=HOTWORDS_PATH):
        self.hotwords_path = hotwords_path
        self._mtime = -1.0
        self._exact_rules = []   # [(compiled_regex, replacement), ...]
        self._regex_rules = []   # [(compiled_regex, replacement), ...]
        self.ai_vocab = []
        self._reload_if_needed()

    def _reload_if_needed(self):
        if not os.path.exists(self.hotwords_path):
            return
        try:
            mtime = os.path.getmtime(self.hotwords_path)
            if mtime == self._mtime:
                return
            with open(self.hotwords_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            exact = data.get("exact", {}) or {}
            exact_rules = []
            # 按原词长度倒序匹配，避免短词截断长词
            for src in sorted(exact.keys(), key=len, reverse=True):
                dst = str(exact[src])
                if not src:
                    continue
                if re.fullmatch(r"[A-Za-z0-9_.\- ]+", src):
                    pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(src) + r"(?![A-Za-z0-9_])", re.IGNORECASE)
                else:
                    pat = re.compile(re.escape(src), re.IGNORECASE)
                exact_rules.append((pat, dst))

            regex_rules = []
            for item in data.get("regex", []) or []:
                p = item.get("pattern")
                r = item.get("replacement", "")
                if p:
                    try:
                        regex_rules.append((re.compile(p), r))
                    except re.error:
                        pass

            self._exact_rules = exact_rules
            self._regex_rules = regex_rules
            self.ai_vocab = [str(x) for x in (data.get("ai_vocab") or []) if str(x).strip()]
            self._mtime = mtime
        except Exception:
            pass

    def clean_local(self, text, remove_fillers=True):
        if not text:
            return ""
        self._reload_if_needed()
        out = text.strip()

        # 1. 术语词库替换
        for pat, dst in self._exact_rules:
            out = pat.sub(lambda _m, d=dst: d, out)

        # 2. 自定义正则清洗
        for pat, dst in self._regex_rules:
            try:
                out = pat.sub(dst, out)
            except re.error:
                pass

        # 3. 轻量去口水词（仅清理明显无意义的句首/孤立语气停顿，不破坏原意）
        if remove_fillers and len(out) >= 4:
            # 去掉句首单独的 "嗯，/啊，/呃，/额，"
            cleaned = re.sub(r"^(?:嗯+|啊+|呃+|额+)[，,、\s]+", "", out)
            # 去掉句子中间被逗号夹住的孤立语气词 "，嗯，" -> "，"
            cleaned = re.sub(r"([，,。！？；])\s*(?:嗯+|啊+|呃+|额+)\s*(?=[，,。！？；])", r"\1", cleaned)
            # 合并多余连续逗号/句号
            cleaned = re.sub(r"([，,。！？；])\1+", r"\1", cleaned)
            cleaned = cleaned.strip()
            if cleaned:
                out = cleaned

        return out.strip()

    def ai_polish(self, text, ai_cfg):
        """调用本地 Ollama 或任意 OpenAI 兼容接口进行低延迟术语纠错与标点润色"""
        if not text or not ai_cfg or not ai_cfg.get("enabled"):
            return text, False, ""

        api_base = (ai_cfg.get("api_base") or "").strip().rstrip("/")
        model = (ai_cfg.get("model") or "").strip()
        api_key = (ai_cfg.get("api_key") or "").strip()
        timeout = float(ai_cfg.get("timeout_sec") or 6.0)
        if not api_base or not model:
            return text, False, "未配置 API 地址或模型"

        url = api_base if api_base.endswith("/chat/completions") else (api_base + "/chat/completions")
        self._reload_if_needed()
        vocab_hint = ("常用专有名词参考：" + "、".join(self.ai_vocab[:60]) + "。") if self.ai_vocab else ""
        sys_prompt = (
            "你是语音转文字后处理助手。只做以下最小修正：\n"
            "1. 修正同音错别字与中英文技术专有名词；\n"
            "2. 补全或修正标点符号，删除极少量的无意义口语卡顿重复；\n"
            "3. 严禁回答文本中的问题，严禁扩写或删减核心信息，严禁添加任何解释或引号。\n"
            "只输出修正后的最终纯文本。" + vocab_hint
        )

        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": max(128, int(len(text) * 2.5) + 64),
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": text},
            ],
        }
        headers = {"Content-Type": "application/json", "User-Agent": "VoiceToText/2.0"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_resp = resp.read().decode("utf-8", errors="ignore")
            obj = json.loads(raw_resp)
            content = (obj.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
            # 去掉部分思考模型可能附带的 <think>...</think>
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            # 去掉模型偶尔多包的一层引号
            if len(content) >= 2 and content[0] == content[-1] and content[0] in ('"', "'", "“", "”"):
                content = content[1:-1].strip()
            # 安全护栏：防止模型误把用户语音当指令回答导致长度暴涨
            if not content or len(content) > max(int(len(text) * 2.2) + 24, 80):
                return text, False, "润色结果异常已回退"
            return content, True, ""
        except Exception as exc:
            return text, False, str(exc)[:60]


# ---------------------------------------------------------------- 键名映射
KEYSYM_SPECIAL = {
    "space": (0x20, "Space"), "Return": (0x0D, "Enter"), "Tab": (0x09, "Tab"),
    "Escape": (0x1B, "Esc"), "Up": (0x26, "↑"), "Down": (0x28, "↓"),
    "Left": (0x25, "←"), "Right": (0x27, "→"), "Home": (0x24, "Home"),
    "End": (0x23, "End"), "Prior": (0x21, "PgUp"), "Next": (0x22, "PgDn"),
    "Insert": (0x2D, "Insert"), "Delete": (0x2E, "Delete"), "grave": (0xC0, "`"),
    "minus": (0xBD, "-"), "equal": (0xBB, "="), "bracketleft": (0xDB, "["),
    "bracketright": (0xDD, "]"), "semicolon": (0xBA, ";"), "apostrophe": (0xDE, "'"),
    "comma": (0xBC, ","), "period": (0xBE, "."), "slash": (0xBF, "/"), "backslash": (0xDC, "\\"),
}

VK_DISPLAY = {
    0x20: "Space", 0x0D: "Enter", 0x09: "Tab", 0x1B: "Esc", 0x26: "↑", 0x28: "↓",
    0x25: "←", 0x27: "→", 0x24: "Home", 0x23: "End", 0x21: "PgUp", 0x22: "PgDn",
    0x2D: "Insert", 0x2E: "Delete", 0xC0: "`", 0xBD: "-", 0xBB: "=", 0xDB: "[",
    0xDD: "]", 0xBA: ";", 0xDE: "'", 0xBC: ",", 0xBE: ".", 0xBF: "/", 0xDC: "\\",
}


def keysym_to_vk(keysym):
    if len(keysym) == 1 and keysym.isalnum():
        return ord(keysym.upper())
    if keysym.startswith("F") and keysym[1:].isdigit():
        n = int(keysym[1:])
        if 1 <= n <= 24:
            return 0x70 + n - 1
    if keysym in KEYSYM_SPECIAL:
        return KEYSYM_SPECIAL[keysym][0]
    return None


def hotkey_text(mods, vk):
    parts = []
    for flag, name in ((MOD_CONTROL, "Ctrl"), (MOD_ALT, "Alt"), (MOD_SHIFT, "Shift"), (MOD_WIN, "Win")):
        if mods & flag:
            parts.append(name)
    if 0x70 <= vk <= 0x87:
        parts.append("F%d" % (vk - 0x70 + 1))
    elif vk in VK_DISPLAY:
        parts.append(VK_DISPLAY[vk])
    elif 0x30 <= vk <= 0x5A:
        parts.append(chr(vk))
    else:
        parts.append("0x%02X" % vk)
    return "+".join(parts)


# ---------------------------------------------------------------- 识别引擎（SenseVoice + Silero VAD）
def _join_segments(parts):
    """智能拼接 VAD 切分后的多段识别文本"""
    out = ""
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if not out:
            out = p
        else:
            last_ch = out[-1]
            first_ch = p[0]
            # 英文单词之间补空格，中文/标点之间直接拼接
            if last_ch.isascii() and last_ch.isalnum() and first_ch.isascii() and first_ch.isalnum():
                out += " " + p
            else:
                out += p
    return out


class Recognizer:
    def __init__(self, model_dir, vad_model=DEFAULT_VAD_MODEL, use_vad=True, normalize_audio=True):
        self.model_dir = model_dir
        self.vad_model = vad_model
        self.use_vad = use_vad
        self.normalize_audio = normalize_audio
        self.rec = None
        self.vad_cfg = None

    def load(self):
        if not HAS_SHERPA:
            raise RuntimeError("未安装 sherpa-onnx，文字模式不可用")
        model = os.path.join(self.model_dir, "model.int8.onnx")
        tokens = os.path.join(self.model_dir, "tokens.txt")
        if not os.path.exists(model):
            raise FileNotFoundError("找不到模型文件: " + model)
        if not os.path.exists(tokens):
            raise FileNotFoundError("找不到 tokens.txt: " + tokens)
        threads = min(6, max(2, os.cpu_count() or 4))
        self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=model, tokens=tokens, num_threads=threads, use_itn=True, debug=False,
        )
        # 如果磁盘上有 Silero VAD 模型则预加载配置
        if self.use_vad and self.vad_model and os.path.exists(self.vad_model):
            try:
                vcfg = sherpa_onnx.VadModelConfig()
                vcfg.silero_vad.model = self.vad_model
                vcfg.silero_vad.threshold = 0.42
                vcfg.silero_vad.min_silence_duration = 0.45
                vcfg.silero_vad.min_speech_duration = 0.18
                vcfg.silero_vad.max_speech_duration = 20.0
                vcfg.sample_rate = SAMPLE_RATE
                vcfg.num_threads = 1
                self.vad_cfg = vcfg
            except Exception:
                self.vad_cfg = None

    def _normalize(self, samples):
        if not self.normalize_audio or len(samples) == 0:
            return samples
        peak = float(np.max(np.abs(samples)))
        # 对偏轻的人声做温和增益，避免放大纯底噪
        if 0.008 < peak < 0.30:
            gain = min(0.55 / peak, 5.0)
            samples = np.clip(samples * gain, -1.0, 1.0).astype(np.float32)
        return samples

    def _decode_chunk(self, chunk):
        stream = self.rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, chunk)
        self.rec.decode_stream(stream)
        return (stream.result.text or "").strip()

    def _split_with_vad(self, samples):
        if self.vad_cfg is None:
            return []
        try:
            dur = max(30, int(len(samples) / SAMPLE_RATE) + 15)
            vad = sherpa_onnx.VoiceActivityDetector(self.vad_cfg, buffer_size_in_seconds=dur)
            n = len(samples)
            offset = 0
            while offset < n:
                end = min(offset + VAD_WINDOW_SIZE, n)
                chunk = samples[offset:end]
                if len(chunk) < VAD_WINDOW_SIZE:
                    chunk = np.pad(chunk, (0, VAD_WINDOW_SIZE - len(chunk)), mode="constant")
                vad.accept_waveform(chunk)
                offset = end
            vad.flush()
            segs = []
            while not vad.empty():
                seg = np.asarray(vad.front.samples, dtype=np.float32)
                vad.pop()
                if len(seg) >= int(SAMPLE_RATE * 0.12):
                    segs.append(seg)
            return segs
        except Exception:
            return []

    def transcribe(self, samples):
        if self.rec is None:
            raise RuntimeError("模型尚未加载完成")
        if samples is None or len(samples) == 0:
            return ""
        raw_peak = float(np.max(np.abs(samples)))
        if raw_peak < 0.006:
            return ""
        samples = self._normalize(np.asarray(samples, dtype=np.float32))
        dur = len(samples) / SAMPLE_RATE

        # 超过 2.5 秒的语音启用 Silero VAD：裁掉前后静音并按自然停顿切分长句
        if self.vad_cfg is not None and dur >= 2.5:
            segs = self._split_with_vad(samples)
            if segs:
                parts = [self._decode_chunk(seg) for seg in segs]
                joined = _join_segments(parts)
                if joined:
                    return joined
            elif raw_peak < 0.03:
                return ""

        return self._decode_chunk(samples)


class Recorder:
    def __init__(self, device, sample_rate=SAMPLE_RATE):
        self.device = device
        self.sample_rate = sample_rate
        self.frames = []
        self.stream = None
        self.level = 0.0   # 实时音量（0~1，快升慢降），用于悬浮球声波光环

    def start(self):
        self.frames = []
        try:
            self.stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32",
                device=self.device, blocksize=1024, callback=self._callback,
            )
            self.stream.start()
        except Exception:
            if self.sample_rate != SAMPLE_RATE:
                self.sample_rate = SAMPLE_RATE
                self.stream = sd.InputStream(
                    samplerate=self.sample_rate, channels=1, dtype="float32",
                    device=self.device, blocksize=1024, callback=self._callback,
                )
                self.stream.start()
            else:
                raise

    def _callback(self, indata, frames, time_info, status):
        self.frames.append(indata.copy())
        try:
            rms = float(np.sqrt(np.mean(np.square(indata, dtype=np.float32))))
            self.level = max(rms, self.level * 0.82)
        except Exception:
            pass

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if not self.frames:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self.frames).flatten().astype(np.float32)
        self.frames = []
        return audio


# ---------------------------------------------------------------- 音频文件保存 / 解码 / 试听 / 清理
FFMPEG_OVERRIDE = ""   # 由 config.json 的 ffmpeg_path 设置


def find_ffmpeg():
    cands = []
    if FFMPEG_OVERRIDE:
        cands.append(FFMPEG_OVERRIDE)
    for base in (APP_DIR, BUNDLE_DIR):
        cands += [
            os.path.join(base, "ffmpeg.exe"),
            os.path.join(base, "bin", "ffmpeg.exe"),
            os.path.join(base, "ffmpeg", "bin", "ffmpeg.exe"),
        ]
    for cand in cands:
        if cand and os.path.isfile(cand):
            return cand
    exe = shutil.which("ffmpeg")
    if exe and os.path.exists(exe):
        return exe
    return None


def compress_long_silence(samples, sample_rate, min_silence=1.2, keep=0.35, fade=0.025):
    """只压缩「纯静音长空白」：连续超过 min_silence 秒的静音缩短到 keep 秒，拼接处做交叉淡入淡出。
    有声音的部分（包括“嗯/呃”等思考语气词）一律原样保留。返回 (新样本, 被去掉的秒数)。"""
    x = np.asarray(samples, dtype=np.float32)
    n = len(x)
    if n == 0 or not sample_rate:
        return x, 0.0
    hop = max(1, int(sample_rate * 0.02))
    nf = n // hop
    if nf < 10:
        return x, 0.0
    frames = x[: nf * hop].reshape(nf, hop).astype(np.float64)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9)
    noise_db = float(np.percentile(db, 10))
    speech_db = float(np.percentile(db, 95))
    # 若最安静的 10% 仍高于 -38 dBFS（说明整段都在说话/轻哼或环境很吵），不裁剪
    if noise_db > -38.0 or (speech_db - noise_db) < 12.0:
        return x, 0.0
    # 阈值同时受绝对上限 -36 dBFS 约束，确保轻声“嗯/呃”不会被误当成纯静音
    thr = min(max(noise_db + 0.22 * (speech_db - noise_db), noise_db + 4.0), -36.0)
    silent = db < thr

    runs = []
    i = 0
    while i < nf:
        if silent[i]:
            j = i
            while j < nf and silent[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1

    min_frames = int(round(min_silence / 0.02))
    half = int(keep * sample_rate / 2)
    fade_n = max(1, min(int(fade * sample_rate), half // 2))
    out = []
    cursor = 0
    removed = 0
    for fs, fe in runs:
        if fe - fs < min_frames:
            continue
        s = fs * hop
        e = n if fe == nf else fe * hop
        if fs == 0 and fe == nf:
            return x, 0.0
        if fs == 0:                       # 开头的长空白：只留紧贴说话前的一小段
            cursor = max(0, e - half)
            removed += cursor
            continue
        if fe == nf:                      # 结尾的长空白：只留说完后的一小段
            end_keep = min(n, s + half)
            out.append(x[cursor:end_keep])
            removed += n - end_keep
            cursor = n
            break
        head_end = s + half
        tail_start = e - half
        if tail_start - head_end <= fade_n:
            continue
        out.append(x[cursor: head_end - fade_n])
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        mixed = x[head_end - fade_n: head_end] * (1.0 - ramp) + x[tail_start: tail_start + fade_n] * ramp
        out.append(mixed.astype(np.float32))
        removed += tail_start - head_end + fade_n
        cursor = tail_start + fade_n
    if cursor < n:
        out.append(x[cursor:])
    if not out:
        return x, 0.0
    y = np.concatenate(out).astype(np.float32)
    return y, removed / float(sample_rate)


def _normalize_for_audio_file(samples):
    if len(samples) == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if 0.008 < peak < 0.45:
        gain = min(0.75 / peak, 4.0)
        samples = np.clip(samples * gain, -1.0, 1.0).astype(np.float32)
    return samples


def _load_recordings_meta():
    if not os.path.exists(RECORDINGS_META):
        return {}
    try:
        with open(RECORDINGS_META, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_recordings_meta(meta):
    try:
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        with open(RECORDINGS_META, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def save_audio_recording(samples, sample_rate, fmt="mp3", bitrate="64k", max_files=20):
    """将录制的 float32 PCM 保存为 MP3（或 WAV），返回 (filepath, duration_sec, actual_fmt)"""
    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    samples = _normalize_for_audio_file(np.asarray(samples, dtype=np.float32))
    dur = float(len(samples)) / float(sample_rate) if sample_rate else 0.0
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    base_name = "voice_" + stamp
    ffmpeg = find_ffmpeg() if fmt == "mp3" else None
    actual_fmt = "mp3" if (fmt == "mp3" and ffmpeg) else "wav"

    path = os.path.join(RECORDINGS_DIR, "%s.%s" % (base_name, actual_fmt))
    suffix = 1
    while os.path.exists(path):
        path = os.path.join(RECORDINGS_DIR, "%s_%d.%s" % (base_name, suffix, actual_fmt))
        suffix += 1

    if actual_fmt == "mp3":
        cmd = [
            ffmpeg, "-y",
            "-f", "s16le", "-ar", str(int(sample_rate)), "-ac", "1", "-i", "pipe:0",
            "-ar", "44100", "-ac", "1", "-codec:a", "libmp3lame", "-b:a", str(bitrate or "64k"),
            path,
        ]
        proc = subprocess.run(
            cmd, input=pcm16, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) == 0:
            # 转 MP3 失败时无缝降级保存 WAV
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
            actual_fmt = "wav"
            path = os.path.splitext(path)[0] + ".wav"

    if actual_fmt == "wav":
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16)

    meta = _load_recordings_meta()
    meta[os.path.basename(path)] = {
        "duration": round(dur, 2),
        "created_at": time.time(),
        "format": actual_fmt,
    }
    _save_recordings_meta(meta)
    if max_files and max_files > 0:
        prune_recordings(max_files)
    return path, dur, actual_fmt


def decode_audio_file(filepath, target_sr=SAMPLE_RATE):
    """读取 WAV 或 MP3 为单声道 float32 numpy 数组，用于试听或一键补转文字"""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".wav":
        with wave.open(filepath, "rb") as w:
            raw = w.readframes(w.getnframes())
            ch, sw, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
        if sw != 2:
            raise ValueError("只支持 16-bit WAV")
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        if sr != target_sr and len(data) > 1:
            n_out = max(1, int(len(data) * target_sr / sr))
            idx = np.linspace(0, len(data) - 1, n_out)
            data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
        return data, target_sr

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法解码该音频文件")
    proc = subprocess.run(
        [ffmpeg, "-i", filepath, "-f", "s16le", "-ar", str(int(target_sr)), "-ac", "1", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=CREATE_NO_WINDOW,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("解码音频失败")
    data = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return data, target_sr


def list_recordings():
    """扫描 recordings 目录，返回按时间倒序排列的条目列表"""
    if not os.path.isdir(RECORDINGS_DIR):
        return []
    meta = _load_recordings_meta()
    items = []
    for name in os.listdir(RECORDINGS_DIR):
        ext = os.path.splitext(name)[1].lower()
        if ext not in (".mp3", ".wav"):
            continue
        full = os.path.join(RECORDINGS_DIR, name)
        if not os.path.isfile(full):
            continue
        try:
            st = os.stat(full)
        except Exception:
            continue
        info = meta.get(name, {})
        dur = info.get("duration")
        if dur is None:
            if ext == ".wav":
                try:
                    with wave.open(full, "rb") as w:
                        dur = w.getnframes() / float(w.getframerate() or SAMPLE_RATE)
                except Exception:
                    dur = 0.0
            else:
                # 64kbps MP3 约 8000 B/s
                dur = max(0.5, st.st_size / 8000.0)
        created_at = float(info.get("created_at") or st.st_mtime)
        items.append({
            "name": name,
            "path": full,
            "size": st.st_size,
            "duration": float(dur),
            "created_at": created_at,
            "format": ext.lstrip("."),
        })
    items.sort(key=lambda x: x["created_at"], reverse=True)
    return items


def prune_recordings(max_files):
    if not max_files or max_files <= 0:
        return
    items = list_recordings()
    if len(items) <= max_files:
        return
    meta = _load_recordings_meta()
    changed = False
    for old in items[max_files:]:
        try:
            os.remove(old["path"])
        except Exception:
            pass
        if old["name"] in meta:
            del meta[old["name"]]
            changed = True
    if changed:
        _save_recordings_meta(meta)


def format_file_size(num_bytes):
    if num_bytes < 1024:
        return "%d B" % num_bytes
    if num_bytes < 1024 * 1024:
        return "%.0f KB" % (num_bytes / 1024.0)
    return "%.1f MB" % (num_bytes / (1024.0 * 1024.0))


def format_duration_short(sec):
    if sec < 60:
        return "%.1f 秒" % sec
    return "%d分%02d秒" % (int(sec // 60), int(sec % 60))


# ---------------------------------------------------------------- Windows 原生文件剪贴板 & 拖放
ole32 = ctypes.windll.ole32
shell32 = ctypes.windll.shell32


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s):
        u = uuid.UUID(s)
        g = cls()
        g.Data1, g.Data2, g.Data3 = u.fields[0], u.fields[1], u.fields[2]
        for i, b in enumerate(u.bytes[8:]):
            g.Data4[i] = b
        return g


_IID_IUnknown = _GUID.from_str("{00000000-0000-0000-C000-000000000046}")
_IID_IDropSource = _GUID.from_str("{00000121-0000-0000-C000-000000000046}")
_IID_IShellFolder = _GUID.from_str("{000214E6-0000-0000-C000-000000000046}")
_IID_IDataObject = _GUID.from_str("{0000010E-0000-0000-C000-000000000046}")

_WIN_API_READY = False


def _init_win_file_apis():
    global _WIN_API_READY
    if _WIN_API_READY:
        return
    _WIN_API_READY = True
    kernel32.GlobalAlloc.argtypes = [wt.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = wt.BOOL
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.restype = ctypes.c_void_p

    user32.OpenClipboard.argtypes = [wt.HWND]
    user32.OpenClipboard.restype = wt.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wt.BOOL
    user32.SetClipboardData.argtypes = [wt.UINT, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wt.BOOL
    user32.ReleaseCapture.argtypes = []
    user32.ReleaseCapture.restype = wt.BOOL

    ole32.OleInitialize.argtypes = [ctypes.c_void_p]
    ole32.OleInitialize.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.DoDragDrop.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)]
    ole32.DoDragDrop.restype = ctypes.c_long

    shell32.SHParseDisplayName.argtypes = [
        wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), wt.DWORD, ctypes.c_void_p,
    ]
    shell32.SHParseDisplayName.restype = ctypes.c_long
    shell32.SHBindToParent.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    shell32.SHBindToParent.restype = ctypes.c_long
    shell32.SHDoDragDrop.argtypes = [
        wt.HWND, ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD),
    ]
    shell32.SHDoDragDrop.restype = ctypes.c_long


def copy_file_to_clipboard(filepath):
    """把本地文件以 CF_HDROP 写入 Windows 剪贴板（等同于资源管理器 Ctrl+C 复制文件）"""
    _init_win_file_apis()
    abs_path = os.path.abspath(filepath)
    if not os.path.exists(abs_path):
        return False
    dropfiles_hdr = struct.pack("<IiiII", 20, 0, 0, 0, 1)  # pFiles=20, pt=(0,0), fNC=0, fWide=1
    payload = dropfiles_hdr + (abs_path + "\0\0").encode("utf-16-le")
    hglobal = kernel32.GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, len(payload))
    if not hglobal:
        return False
    ptr = kernel32.GlobalLock(hglobal)
    if not ptr:
        kernel32.GlobalFree(hglobal)
        return False
    ctypes.memmove(ptr, payload, len(payload))
    kernel32.GlobalUnlock(hglobal)

    opened = False
    for _ in range(5):
        if user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.02)
    if not opened:
        kernel32.GlobalFree(hglobal)
        return False
    try:
        user32.EmptyClipboard()
        res = user32.SetClipboardData(CF_HDROP, hglobal)
        if not res:
            kernel32.GlobalFree(hglobal)
            return False
        return True
    finally:
        user32.CloseClipboard()


class _SimpleDropSource:
    """最小 COM IDropSource 实现，作为 SHDoDragDrop 失败时的备用回退"""

    def __init__(self):
        self._ref = 1
        qi_t = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
        ar_t = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)
        qcd_t = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wt.BOOL, wt.DWORD)
        gf_t = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wt.DWORD)

        def _qi(this, riid, ppv):
            if not ppv:
                return -2147467261  # E_POINTER
            g = riid.contents
            if (ctypes.string_at(ctypes.byref(g), 16) in (
                ctypes.string_at(ctypes.byref(_IID_IUnknown), 16),
                ctypes.string_at(ctypes.byref(_IID_IDropSource), 16),
            )):
                self._ref += 1
                ppv[0] = this
                return 0
            ppv[0] = 0
            return -2147467262  # E_NOINTERFACE

        def _addref(this):
            self._ref += 1
            return self._ref

        def _release(this):
            self._ref = max(1, self._ref - 1)
            return self._ref

        def _qcd(this, esc, key_state):
            if esc:
                return DRAGDROP_S_CANCEL
            if not (key_state & MK_LBUTTON):
                return DRAGDROP_S_DROP
            return 0

        def _gf(this, effect):
            return DRAGDROP_S_USEDEFAULTCURSORS

        self._cbs = (qi_t(_qi), ar_t(_addref), ar_t(_release), qcd_t(_qcd), gf_t(_gf))

        class _VTable(ctypes.Structure):
            _fields_ = [("m%d" % i, ctypes.c_void_p) for i in range(5)]

        class _Obj(ctypes.Structure):
            _fields_ = [("lpVtbl", ctypes.POINTER(_VTable))]

        self._vtbl = _VTable(*(ctypes.cast(cb, ctypes.c_void_p).value for cb in self._cbs))
        self._obj = _Obj(ctypes.pointer(self._vtbl))
        self.ptr = ctypes.cast(ctypes.pointer(self._obj), ctypes.c_void_p)


_FALLBACK_DROP_SOURCE = None


def start_native_file_drag(filepath):
    """启动 Windows Shell 原生文件拖放（支持拖到浏览器/客户端 AI 聊天框），返回 (dropped, cancelled, err)"""
    global _FALLBACK_DROP_SOURCE
    _init_win_file_apis()
    abs_path = os.path.abspath(filepath)
    if not os.path.exists(abs_path):
        return False, False, "文件不存在"
    if not (user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000):
        return False, True, ""

    pidl = ctypes.c_void_p()
    psf = ctypes.c_void_p()
    pidl_child = ctypes.c_void_p()
    pdo = ctypes.c_void_p()
    release_proto = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)

    try:
        hr = shell32.SHParseDisplayName(abs_path, None, ctypes.byref(pidl), 0, None)
        if hr != 0 or not pidl.value:
            return False, False, "解析文件路径失败"
        hr = shell32.SHBindToParent(pidl, ctypes.byref(_IID_IShellFolder), ctypes.byref(psf), ctypes.byref(pidl_child))
        if hr != 0 or not psf.value:
            return False, False, "绑定目录失败"

        sf_vtbl = ctypes.cast(
            ctypes.cast(psf, ctypes.POINTER(ctypes.c_void_p)).contents.value,
            ctypes.POINTER(ctypes.c_void_p),
        )
        get_ui_obj = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p, wt.HWND, wt.UINT, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_GUID), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        )(sf_vtbl[10])
        hr = get_ui_obj(psf, None, 1, ctypes.byref(pidl_child), ctypes.byref(_IID_IDataObject), None, ctypes.byref(pdo))
        if hr != 0 or not pdo.value:
            return False, False, "创建拖放对象失败"

        user32.ReleaseCapture()
        effect = wt.DWORD(0)
        hr = shell32.SHDoDragDrop(None, pdo, None, DROPEFFECT_COPY, ctypes.byref(effect))
        if hr < 0:
            if _FALLBACK_DROP_SOURCE is None:
                _FALLBACK_DROP_SOURCE = _SimpleDropSource()
            effect = wt.DWORD(0)
            hr = ole32.DoDragDrop(pdo, _FALLBACK_DROP_SOURCE.ptr, DROPEFFECT_COPY, ctypes.byref(effect))

        if hr == DRAGDROP_S_DROP and effect.value != 0:
            return True, False, ""
        if hr == DRAGDROP_S_CANCEL or effect.value == 0:
            return False, True, ""
        return False, False, "拖放未完成 (0x%08X)" % (hr & 0xFFFFFFFF)
    except Exception as exc:
        return False, False, str(exc)[:60]
    finally:
        if pdo.value:
            try:
                vt = ctypes.cast(ctypes.cast(pdo, ctypes.POINTER(ctypes.c_void_p)).contents.value, ctypes.POINTER(ctypes.c_void_p))
                release_proto(vt[2])(pdo)
            except Exception:
                pass
        if psf.value:
            try:
                vt = ctypes.cast(ctypes.cast(psf, ctypes.POINTER(ctypes.c_void_p)).contents.value, ctypes.POINTER(ctypes.c_void_p))
                release_proto(vt[2])(psf)
            except Exception:
                pass
        if pidl.value:
            try:
                ole32.CoTaskMemFree(pidl)
            except Exception:
                pass


def list_input_devices():
    out = []
    try:
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0:
                out.append((idx, dev["name"]))
    except Exception:
        pass
    return out


# ---------------------------------------------------------------- 键盘/鼠标注入
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32


def _send_input_keys(keys):
    ULONG_PTR = wt.WPARAM

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                    ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                    ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]

    class INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wt.DWORD), ("u", INPUTUNION)]

    sent = 0
    for vk, up in keys:
        inp = INPUT()
        inp.type = 1
        inp.u.ki.wVk = vk
        inp.u.ki.wScan = 0
        inp.u.ki.dwFlags = KEYEVENTF_KEYUP if up else 0
        inp.u.ki.time = 0
        inp.u.ki.dwExtraInfo = 0
        sent += user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
    return sent


def send_ctrl_v():
    try:
        if _send_input_keys([(VK_CONTROL, False), (VK_V, False), (VK_V, True), (VK_CONTROL, True)]) >= 3:
            return True
    except Exception:
        pass
    user32.keybd_event(VK_CONTROL, 0, 0, 0)
    time.sleep(0.02)
    user32.keybd_event(VK_V, 0, 0, 0)
    time.sleep(0.02)
    user32.keybd_event(VK_V, 0, KEYEVENTF_KEYUP, 0)
    time.sleep(0.02)
    user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
    return True


KEYEVENTF_UNICODE = 0x0004
VK_RETURN = 0x0D


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", wt.WPARAM)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", wt.WPARAM)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("u", _INPUTUNION)]


def build_unicode_inputs(text):
    """把文本转成 SendInput 事件序列：普通字符走 KEYEVENTF_UNICODE（按 UTF-16 码元），
    换行用 Shift+Enter（避免在聊天框里误触发送）"""
    events = []

    def key(vk, up):
        ev = _INPUT()
        ev.type = 1
        ev.u.ki.wVk = vk
        ev.u.ki.wScan = 0
        ev.u.ki.dwFlags = KEYEVENTF_KEYUP if up else 0
        events.append(ev)

    for ch in (text or "").replace("\r\n", "\n").replace("\r", "\n"):
        if ch == "\n":
            key(VK_SHIFT, False)
            key(VK_RETURN, False)
            key(VK_RETURN, True)
            key(VK_SHIFT, True)
            continue
        data = ch.encode("utf-16-le")
        for i in range(0, len(data), 2):
            unit = data[i] | (data[i + 1] << 8)
            for up in (False, True):
                ev = _INPUT()
                ev.type = 1
                ev.u.ki.wVk = 0
                ev.u.ki.wScan = unit
                ev.u.ki.dwFlags = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if up else 0)
                events.append(ev)
    return events


def send_unicode_text(text, batch=48, pause=0.004):
    """模拟打字：逐字符注入 Unicode，绕开禁用 Ctrl+V 的输入框。返回实际送出的事件数"""
    events = build_unicode_inputs(text)
    sent = 0
    for i in range(0, len(events), batch):
        chunk = events[i:i + batch]
        arr = (_INPUT * len(chunk))(*chunk)
        sent += user32.SendInput(len(chunk), arr, ctypes.sizeof(_INPUT))
        time.sleep(pause)
    return sent


def acquire_single_instance():
    """同一时间只允许运行一个 VoiceDrop（避免两个实例同时抢侧键），已在运行则返回 None"""
    try:
        kernel32.CreateMutexW.restype = wt.HANDLE
        handle = kernel32.CreateMutexW(None, False, "Local\\VoiceDrop_SingleInstance")
        if kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            return None
        return handle or True
    except Exception:
        return True


def ensure_foreground(hwnd, timeout=0.5):
    if not hwnd:
        return False
    if user32.GetForegroundWindow() == hwnd:
        return True
    try:
        user32.SetForegroundWindow(hwnd)
    except Exception:
        pass
    time.sleep(0.12)
    if user32.GetForegroundWindow() == hwnd:
        return True
    try:
        fg = user32.GetForegroundWindow()
        t1 = ctypes.c_ulong(0)
        t2 = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(fg, ctypes.byref(t1))
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(t2))
        cur = kernel32.GetCurrentThreadId()
        user32.AttachThreadInput(cur, t1.value, True)
        user32.AttachThreadInput(cur, t2.value, True)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.AttachThreadInput(cur, t1.value, False)
        user32.AttachThreadInput(cur, t2.value, False)
    except Exception:
        pass
    deadline = time.time() + timeout
    while time.time() < deadline:
        if user32.GetForegroundWindow() == hwnd:
            return True
        time.sleep(0.05)
    return False


# ---------------------------------------------------------------- 鼠标侧键钩子
class MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("pt", wt.POINT), ("mouseData", wt.DWORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", wt.WPARAM)]


HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wt.WPARAM, wt.LPARAM)


class MouseSideButtonTrigger:
    """低层鼠标钩子：捕获侧键（XBUTTON1/2）按下"""

    def __init__(self):
        self.button = 1
        self.swallow = True
        self.pressed = threading.Event()
        self.hook = None
        self.thread_id = None
        self.ok = False
        self._last = 0.0
        self._proc = HOOKPROC(self._callback)  # 必须持有引用，否则会被回收
        self._lock = threading.Lock()
        try:
            user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wt.HINSTANCE, wt.DWORD]
            user32.SetWindowsHookExW.restype = wt.HHOOK
            user32.CallNextHookEx.argtypes = [wt.HHOOK, ctypes.c_int, wt.WPARAM, wt.LPARAM]
            user32.CallNextHookEx.restype = ctypes.c_ssize_t
        except Exception:
            pass

    def set_button(self, button, swallow=True):
        with self._lock:
            self.button = button
            self.swallow = swallow

    def start(self, button=1, swallow=True):
        self.set_button(button, swallow)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        self.thread_id = kernel32.GetCurrentThreadId()
        msg = wt.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
        self.hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._proc, None, 0)
        self.ok = bool(self.hook)
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            pass

    def _callback(self, nCode, wParam, lParam):
        try:
            if nCode >= 0 and wParam == WM_XBUTTONDOWN:
                data = ctypes.cast(lParam, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                button = (data.mouseData >> 16) & 0xFFFF
                with self._lock:
                    match = (self.button != 0) and (button == self.button)
                    swallow = self.swallow
                if match:
                    now = time.time()
                    if now - self._last > 0.35:
                        self._last = now
                        self.pressed.set()
                    if swallow:
                        return 1  # 吞掉事件，避免触发浏览器前进/后退
        except Exception:
            pass
        return user32.CallNextHookEx(None, nCode, wParam, lParam)


# ---------------------------------------------------------------- 键盘热键钩子
class HotkeyManager:
    def __init__(self):
        self.thread_id = None
        self.pressed = threading.Event()
        self.register_ok = False
        self.state = {"mods": 0, "vk": 0}
        self.lock = threading.Lock()

    def start(self, mods, vk):
        with self.lock:
            self.state = {"mods": mods, "vk": vk}
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        self.thread_id = kernel32.GetCurrentThreadId()
        msg = wt.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
        self._register()
        while True:
            ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if ret == 0 or ret == -1:
                break
            if msg.message == WM_HOTKEY:
                self.pressed.set()
            elif msg.message == WM_APP_RELOAD_HOTKEY:
                user32.UnregisterHotKey(None, 1)
                self._register()

    def _register(self):
        with self.lock:
            mods, vk = self.state["mods"], self.state["vk"]
        if vk:
            self.register_ok = bool(user32.RegisterHotKey(None, 1, mods, vk))
        else:
            self.register_ok = False

    def set_hotkey(self, mods, vk):
        with self.lock:
            self.state = {"mods": mods, "vk": vk}
        if self.thread_id:
            user32.PostThreadMessageW(self.thread_id, WM_APP_RELOAD_HOTKEY, 0, 0)


# ---------------------------------------------------------------- Pillow 抗锯齿渲染（悬浮球 / 迷你胶囊）
def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _rgba_to_chromakey_rgb(img_rgba, base_rgb=(18, 22, 28), key_rgb=(1, 2, 3), alpha_cut=88):
    """把抗锯齿 RGBA 图转为适配 Windows -transparentcolor 的 RGB 图，消除外圈黑边/毛刺"""
    arr = np.asarray(img_rgba, dtype=np.uint8)
    a = arr[:, :, 3:4].astype(np.float32) / 255.0
    fg = arr[:, :, :3].astype(np.float32)
    bg = np.array(base_rgb, dtype=np.float32).reshape(1, 1, 3)
    comp = np.clip(fg * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
    mask = arr[:, :, 3] < alpha_cut
    comp[mask] = key_rgb
    from PIL import Image
    return Image.fromarray(comp, mode="RGB")


def render_orb_image(kind, ring_hex, level=0.0):
    """4x 超采样绘制抗锯齿透明悬浮球（含声波脉冲环与麦克风图标）"""
    from PIL import Image, ImageDraw
    S = ORB_SIZE * ORB_SS
    c = S // 2
    r = ORB_BALL_R * ORB_SS
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    ring_rgb = _hex_to_rgb(ring_hex)
    key_rgb = _hex_to_rgb(CHROMA_KEY)

    if kind == "recording":
        # 外圈声波脉冲环（随实时麦克风音量平滑伸缩）
        lv = max(0.0, min(1.0, float(level)))
        pulse_r = r + int((2.5 + lv * 6.5) * ORB_SS)
        d.ellipse([c - pulse_r, c - pulse_r, c + pulse_r, c + pulse_r],
                  fill=(ring_rgb[0], ring_rgb[1], ring_rgb[2], int(65 + lv * 85)))
        # 红色主球体 + 细内高光
        d.ellipse([c - r, c - r, c + r, c + r], fill=(*ring_rgb, 255))
        d.ellipse([c - r + 2 * ORB_SS, c - r + 2 * ORB_SS,
                   c + r - 2 * ORB_SS, c + r - 2 * ORB_SS],
                  outline=(255, 220, 210, 90), width=ORB_SS)
    else:
        # 柔和外发光晕环
        glow_r = r + int(2.6 * ORB_SS)
        d.ellipse([c - glow_r, c - glow_r, c + glow_r, c + glow_r],
                  fill=(*ring_rgb, 55))
        # 深色球体底 + 清晰亮色圆环
        fill_rgb = (24, 32, 44)
        d.ellipse([c - r, c - r, c + r, c + r], fill=(*fill_rgb, 255),
                  outline=(*ring_rgb, 255), width=int(2.4 * ORB_SS))
        # 顶部细微内圈高光
        ir = r - int(3.2 * ORB_SS)
        d.arc([c - ir, c - ir, c + ir, c + ir], start=210, end=330,
              fill=(255, 255, 255, 45), width=ORB_SS)

        if kind in ("idle", "done"):
            # 精致抗锯齿麦克风图标（随球体半径等比缩放）
            sc = (ORB_BALL_R / 22.0) * ORB_SS
            ic = (228, 236, 245, 255)
            # 麦头胶囊
            d.rounded_rectangle(
                [c - int(4.2 * sc), c - int(10.5 * sc),
                 c + int(4.2 * sc), c + int(1.5 * sc)],
                radius=int(4.2 * sc), fill=ic,
            )
            # U 型托架
            d.arc(
                [c - int(8.2 * sc), c - int(5.5 * sc),
                 c + int(8.2 * sc), c + int(6.5 * sc)],
                start=0, end=180, fill=ic, width=int(2.1 * sc),
            )
            # 底座竖杆 + 横杠
            d.line([c, c + int(6.5 * sc), c, c + int(11.0 * sc)],
                   fill=ic, width=int(2.1 * sc))
            d.line([c - int(5.2 * sc), c + int(11.0 * sc),
                    c + int(5.2 * sc), c + int(11.0 * sc)],
                   fill=ic, width=int(2.1 * sc))

    small = img.resize((ORB_SIZE, ORB_SIZE), Image.LANCZOS)
    return _rgba_to_chromakey_rgb(small, base_rgb=ring_rgb if kind == "recording" else (24, 32, 44),
                                  key_rgb=key_rgb, alpha_cut=85)


def render_app_icon_rgba(size=256, ring_hex="#7c6cf6"):
    """生成满幅高清晰度应用图标（供桌面快捷方式和 .exe 使用，不留多余黑边/白边）"""
    from PIL import Image, ImageDraw
    S = size * 2
    c = S // 2
    r = int(S * 0.45)
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ring_rgb = _hex_to_rgb(ring_hex)
    fill_rgb = (24, 32, 44)
    d.ellipse([c - r, c - r, c + r, c + r], fill=(*fill_rgb, 255),
              outline=(*ring_rgb, 255), width=max(4, int(S * 0.055)))
    sc = r / 22.0
    ic = (232, 240, 248, 255)
    d.rounded_rectangle(
        [c - int(4.2 * sc), c - int(10.5 * sc), c + int(4.2 * sc), c + int(1.5 * sc)],
        radius=int(4.2 * sc), fill=ic,
    )
    d.arc(
        [c - int(8.2 * sc), c - int(5.5 * sc), c + int(8.2 * sc), c + int(6.5 * sc)],
        start=0, end=180, fill=ic, width=max(3, int(2.2 * sc)),
    )
    d.line([c, c + int(6.5 * sc), c, c + int(11.0 * sc)], fill=ic, width=max(3, int(2.2 * sc)))
    d.line([c - int(5.2 * sc), c + int(11.0 * sc), c + int(5.2 * sc), c + int(11.0 * sc)],
           fill=ic, width=max(3, int(2.2 * sc)))
    return img.resize((size, size), Image.LANCZOS)


def render_capsule_bg_image(w, h, border_hex="#7c6cf6", fill_hex="#1d2532"):
    """绘制圆角抗锯齿迷你胶囊背景"""
    from PIL import Image, ImageDraw
    ss = 3
    img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = 2 * ss
    rad = (h // 2 - 2) * ss
    d.rounded_rectangle(
        [pad, pad, w * ss - pad - 1, h * ss - pad - 1],
        radius=rad,
        fill=(*_hex_to_rgb(fill_hex), 255),
        outline=(*_hex_to_rgb(border_hex), 255),
        width=int(1.6 * ss),
    )
    small = img.resize((w, h), Image.LANCZOS)
    return _rgba_to_chromakey_rgb(small, base_rgb=_hex_to_rgb(fill_hex),
                                  key_rgb=_hex_to_rgb(CHROMA_KEY), alpha_cut=90)


# ---------------------------------------------------------------- GUI
def run_gui(cfg):
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    BG = "#12161c"
    PANEL = "#1b222b"
    CARD = "#222b36"
    CARD_NEW = "#263142"
    CARD_HOVER = "#2d3a4d"
    CAPSULE_BG = "#1d2532"
    FG = "#d7e0ea"
    MUTED = "#7d8896"
    ACCENT = "#2f9e8f"
    AUDIO_ACCENT = "#7c6cf6"
    REC = "#e0533d"
    OK = "#4bb543"
    WARN = "#c9a227"

    root = tk.Tk()
    root.title(APP_NAME)
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.configure(bg=CHROMA_KEY)
    try:
        root.attributes("-transparentcolor", CHROMA_KEY)
    except Exception:
        pass

    _init_win_file_apis()
    ole_inited = False
    try:
        ole_inited = ole32.OleInitialize(None) in (0, 1)
    except Exception:
        pass

    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()

    pos = cfg.get("orb_pos")
    if isinstance(pos, (list, tuple)) and len(pos) == 2:
        ox, oy = int(pos[0]), int(pos[1])
    else:
        ox, oy = sw - ORB_SIZE - 40, sh - ORB_SIZE - 120
    ox = max(0, min(ox, sw - ORB_SIZE))
    oy = max(0, min(oy, sh - ORB_SIZE))

    root.geometry("%dx%d+%d+%d" % (ORB_SIZE, ORB_SIZE, ox, oy))

    font_ui = ("Microsoft YaHei UI", 9)
    font_small = ("Microsoft YaHei UI", 8)
    font_bold = ("Microsoft YaHei UI", 9, "bold")
    font_text = ("Microsoft YaHei UI", 10)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=FG, arrowcolor=FG)
    style.map("TCombobox",
              fieldbackground=[("readonly", PANEL)], foreground=[("readonly", FG)],
              selectbackground=[("readonly", PANEL)], selectforeground=[("readonly", FG)],
              background=[("readonly", PANEL)])
    root.option_add("*TCombobox*Listbox.background", PANEL)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "white")

    # ---------------- 悬浮球（无方框透明抗锯齿 + 声波脉冲）
    orb = tk.Canvas(root, width=ORB_SIZE, height=ORB_SIZE, bg=CHROMA_KEY, highlightthickness=0, cursor="hand2")
    orb.pack()

    orb_img_cache = {}
    orb_img_item = orb.create_image(ORB_SIZE // 2, ORB_SIZE // 2)
    orb_text = orb.create_text(ORB_SIZE / 2, ORB_SIZE / 2, text="", fill="#ffffff",
                               font=("Microsoft YaHei UI", 10, "bold"))

    def _set_orb_frame(kind, ring_hex, level=0.0, text=""):
        bucket = int(max(0.0, min(1.0, level)) * 10) if kind == "recording" else 0
        key = (kind, ring_hex, bucket)
        photo = orb_img_cache.get(key)
        if photo is None:
            pil_img = render_orb_image(kind, ring_hex, level=bucket / 10.0)
            photo = ImageTk.PhotoImage(pil_img)
            orb_img_cache[key] = photo
        orb.itemconfigure(orb_img_item, image=photo)
        orb.itemconfigure(orb_text, text=text)

    # ---------------- 展开面板
    panel = tk.Frame(root, bg=BG)

    head = tk.Frame(panel, bg=BG)
    head.pack(fill="x", padx=10, pady=(8, 4))
    status_var = tk.StringVar(value="加载模型…")
    status_lbl = tk.Label(head, textvariable=status_var, bg=BG, fg=MUTED, font=font_ui, anchor="w")
    status_lbl.pack(side="left", fill="x", expand=True)

    collapse_btn = tk.Button(head, text="—", font=font_ui, bg=BG, fg=MUTED, relief="flat", bd=0,
                             activebackground=BG, activeforeground=FG, padx=6, cursor="hand2")
    collapse_btn.pack(side="right")

    mode_bar = tk.Frame(head, bg=PANEL, padx=2, pady=2)
    mode_bar.pack(side="right", padx=(6, 4))
    mode_text_btn = tk.Button(mode_bar, text="文字", font=font_small, bg=ACCENT, fg="white",
                              relief="flat", bd=0, padx=8, pady=1, cursor="hand2")
    mode_text_btn.pack(side="left")
    mode_audio_btn = tk.Button(mode_bar, text="音频", font=font_small, bg=PANEL, fg=MUTED,
                               relief="flat", bd=0, padx=8, pady=1, cursor="hand2")
    mode_audio_btn.pack(side="left", padx=(2, 0))

    # 动作按钮行（左侧共享录音按钮，右侧按模式切换）
    btn_row = tk.Frame(panel, bg=BG)
    btn_row.pack(fill="x", padx=10, pady=(0, 5))

    rec_btn = tk.Button(btn_row, text="● 录音", font=font_bold,
                        bg=ACCENT, fg="white", relief="flat", bd=0, padx=10, pady=5, cursor="hand2")
    rec_btn.pack(side="left")

    text_actions = tk.Frame(btn_row, bg=BG)
    copy_btn = tk.Button(text_actions, text="复制", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                         padx=9, pady=5, cursor="hand2")
    copy_btn.pack(side="left", padx=(6, 0))
    clear_btn = tk.Button(text_actions, text="清空", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                          padx=9, pady=5, cursor="hand2")
    clear_btn.pack(side="left", padx=(6, 0))
    ai_cfg_btn = tk.Button(text_actions, text="润色设置", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                           padx=8, pady=5, cursor="hand2")
    ai_cfg_btn.pack(side="right")
    hotword_btn = tk.Button(text_actions, text="词库", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                            padx=9, pady=5, cursor="hand2")
    hotword_btn.pack(side="right", padx=(0, 6))

    audio_actions = tk.Frame(btn_row, bg=BG)
    open_dir_btn = tk.Button(audio_actions, text="文件夹", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                             padx=8, pady=5, cursor="hand2")
    open_dir_btn.pack(side="left", padx=(6, 0))
    clear_audio_btn = tk.Button(audio_actions, text="清空", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                                padx=8, pady=5, cursor="hand2")
    clear_audio_btn.pack(side="left", padx=(6, 0))
    fmt_btn = tk.Button(audio_actions, text="MP3", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                        padx=8, pady=5, cursor="hand2")
    fmt_btn.pack(side="right")
    popup_btn = tk.Button(audio_actions, text="弹窗:胶囊", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                          padx=8, pady=5, cursor="hand2")
    popup_btn.pack(side="right", padx=(0, 6))

    # 主内容容器（按模式切换文字区 / 音频卡片列表区）
    body_holder = tk.Frame(panel, bg=BG)
    body_holder.pack(fill="both", expand=True, padx=10, pady=(0, 4))

    # --- 文字模式内容区
    text_body = tk.Frame(body_holder, bg=BG)
    text_frame = tk.Frame(text_body, bg=PANEL)
    text_frame.pack(fill="both", expand=True, pady=(0, 4))
    txt = tk.Text(text_frame, wrap="word", font=font_text, bg=PANEL, fg=FG, insertbackground=FG,
                  relief="flat", bd=0, padx=8, pady=6, height=6, undo=True)
    txt.pack(side="left", fill="both", expand=True)
    sb = tk.Scrollbar(text_frame, command=txt.yview)
    sb.pack(side="right", fill="y")
    txt.configure(yscrollcommand=sb.set)

    # 最近历史下拉（一键回看/复制最近 10 条）
    hist_row = tk.Frame(text_body, bg=BG)
    hist_row.pack(fill="x")
    tk.Label(hist_row, text="历史:", bg=BG, fg=MUTED, font=font_ui).pack(side="left", padx=(0, 4))
    hist_var = tk.StringVar(value="（暂无记录）")
    hist_box = ttk.Combobox(hist_row, textvariable=hist_var, values=[], state="readonly",
                            font=font_ui)
    hist_box.pack(side="left", fill="x", expand=True)

    # --- 音频模式内容区
    audio_body = tk.Frame(body_holder, bg=BG)
    audio_tip = tk.Label(
        audio_body,
        text="按住录音卡片直接拖入 AI 聊天框 · 单击复制文件可 Ctrl+V 粘贴",
        bg="#181f29", fg="#9eaec2", font=font_small, anchor="w", padx=8, pady=4,
    )
    audio_tip.pack(fill="x", pady=(0, 4))

    audio_list_wrap = tk.Frame(audio_body, bg=PANEL)
    audio_list_wrap.pack(fill="both", expand=True)
    audio_canvas = tk.Canvas(audio_list_wrap, bg=PANEL, highlightthickness=0, bd=0)
    audio_sb = tk.Scrollbar(audio_list_wrap, orient="vertical", command=audio_canvas.yview)
    audio_canvas.configure(yscrollcommand=audio_sb.set)
    audio_canvas.pack(side="left", fill="both", expand=True)
    audio_sb.pack(side="right", fill="y")

    audio_list_frame = tk.Frame(audio_canvas, bg=PANEL)
    audio_win_id = audio_canvas.create_window((0, 0), window=audio_list_frame, anchor="nw")

    def _on_audio_list_cfg(_e=None):
        audio_canvas.configure(scrollregion=audio_canvas.bbox("all"))

    def _on_audio_canvas_cfg(e):
        audio_canvas.itemconfigure(audio_win_id, width=e.width)

    audio_list_frame.bind("<Configure>", _on_audio_list_cfg)
    audio_canvas.bind("<Configure>", _on_audio_canvas_cfg)

    def _on_audio_wheel(e):
        try:
            if not audio_canvas.winfo_exists():
                return
            if audio_list_frame.winfo_reqheight() > audio_canvas.winfo_height():
                audio_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
        except Exception:
            pass

    audio_list_wrap.bind("<Enter>", lambda _e: audio_canvas.bind_all("<MouseWheel>", _on_audio_wheel))
    audio_list_wrap.bind("<Leave>", lambda _e: audio_canvas.unbind_all("<MouseWheel>"))

    # 底部设备与触发设置（共享）
    row1 = tk.Frame(panel, bg=BG)
    row1.pack(fill="x", padx=10, pady=(2, 3))

    dev_var = tk.StringVar()
    devices = list_input_devices()
    dev_labels = ["系统默认"] + ["%d  %s" % (i, n) for i, n in devices]
    dev_box = ttk.Combobox(row1, textvariable=dev_var, values=dev_labels, state="readonly",
                           width=26, font=font_ui)
    dev_box.pack(side="left")
    cur_dev = cfg.get("device")
    if cur_dev is None:
        dev_var.set("系统默认")
    else:
        m = [d for d in dev_labels if d.startswith(str(cur_dev) + "  ")]
        dev_var.set(m[0] if m else "系统默认")

    trig_var = tk.StringVar()
    trig_labels = ["鼠标侧键1", "鼠标侧键2", "键盘热键"]
    trig_box = ttk.Combobox(row1, textvariable=trig_var, values=trig_labels, state="readonly",
                            width=10, font=font_ui)
    trig_box.pack(side="right")

    trig = cfg.get("trigger", {})
    if trig.get("type") == "mouse":
        trig_var.set("鼠标侧键1" if int(trig.get("button", 1)) == 1 else "鼠标侧键2")
    else:
        trig_var.set("键盘热键")

    row2 = tk.Frame(panel, bg=BG)
    row2.pack(fill="x", padx=10, pady=(0, 8))

    auto_copy_var = tk.BooleanVar(value=bool(cfg.get("auto_copy", True)))
    auto_paste_var = tk.BooleanVar(value=bool(cfg.get("auto_paste", True)))
    type_mode_var = tk.BooleanVar(value=(cfg.get("paste_method", "ctrl_v") == "type"))
    append_var = tk.BooleanVar(value=bool(cfg.get("append_mode", False)))
    filler_var = tk.BooleanVar(value=bool(cfg.get("remove_fillers", True)))
    ai_polish_var = tk.BooleanVar(value=bool(cfg.get("ai_polish", {}).get("enabled", False)))

    audio_cfg = cfg.setdefault("audio_mode", dict(DEFAULT_CONFIG["audio_mode"]))
    audio_auto_paste_var = tk.BooleanVar(value=bool(audio_cfg.get("auto_paste_file", False)))
    audio_compress_var = tk.BooleanVar(value=bool(audio_cfg.get("compress_long_silence", False)))
    audio_auto_copy_var = tk.BooleanVar(value=bool(audio_cfg.get("auto_copy_file", True)))
    audio_limit_var = tk.BooleanVar(value=(int(audio_cfg.get("max_files", 20) or 0) > 0))
    mode_var = tk.StringVar(value=cfg.get("mode", "audio") if cfg.get("mode") in ("text", "audio") else "audio")

    def persist_options():
        cfg["mode"] = mode_var.get()
        cfg["auto_copy"] = bool(auto_copy_var.get())
        cfg["auto_paste"] = bool(auto_paste_var.get())
        cfg["paste_method"] = "type" if type_mode_var.get() else "ctrl_v"
        cfg["append_mode"] = bool(append_var.get())
        cfg["remove_fillers"] = bool(filler_var.get())
        cfg["ai_polish"]["enabled"] = bool(ai_polish_var.get())
        cfg["audio_mode"]["auto_paste_file"] = bool(audio_auto_paste_var.get())
        cfg["audio_mode"]["compress_long_silence"] = bool(audio_compress_var.get())
        cfg["audio_mode"]["auto_copy_file"] = bool(audio_auto_copy_var.get())
        cfg["audio_mode"]["max_files"] = 20 if audio_limit_var.get() else 0
        save_config(cfg)

    hk_btn = tk.Button(row2, text="热键", font=font_ui, bg=PANEL, fg=FG, relief="flat", bd=0,
                       padx=7, pady=3, cursor="hand2")
    hk_btn.pack(side="right")

    text_opts = tk.Frame(row2, bg=BG)
    for text, var in (
        ("复制", auto_copy_var),
        ("粘贴", auto_paste_var),
        ("打字", type_mode_var),
        ("追加", append_var),
        ("去口水", filler_var),
        ("润色", ai_polish_var),
    ):
        tk.Checkbutton(text_opts, text=text, variable=var, command=persist_options,
                       bg=BG, fg=MUTED, selectcolor=BG,
                       activebackground=BG, activeforeground=FG, font=font_small,
                       bd=0, highlightthickness=0).pack(side="left", padx=(0, 3))

    audio_opts = tk.Frame(row2, bg=BG)
    for text, var in (
        ("自动贴入", audio_auto_paste_var),
        ("压长空白", audio_compress_var),
        ("复制文件", audio_auto_copy_var),
        ("留20条", audio_limit_var),
    ):
        tk.Checkbutton(audio_opts, text=text, variable=var, command=persist_options,
                       bg=BG, fg=MUTED, selectcolor=BG,
                       activebackground=BG, activeforeground=FG, font=font_small,
                       bd=0, highlightthickness=0).pack(side="left", padx=(0, 6))

    model_dir, vad_model = resolve_model_paths(cfg)
    state = {
        "mode": mode_var.get(),
        "expanded": False,
        "recording": False,
        "busy": False,
        "started_at": 0.0,
        "recorder": None,
        "recognizer": Recognizer(
            model_dir,
            vad_model=vad_model,
            use_vad=bool(cfg.get("use_vad", True)),
            normalize_audio=bool(cfg.get("normalize_audio", True)),
        ),
        "stt_reason": stt_unavailable_reason(cfg),
        "processor": TextProcessor(HOTWORDS_PATH),
        "history": [],
        "recordings": [],
        "playing_path": None,
        "play_token": 0,
        "in_drag": False,
        "clear_confirm_until": 0.0,
        "capsule": None,
        "capsule_path": None,
        "capsule_play_btn": None,
        "target_hwnd": 0,
        "last_target": 0,
        "ox": ox,
        "oy": oy,
    }

    def mode_accent():
        return AUDIO_ACCENT if state["mode"] == "audio" else ACCENT

    def own_hwnds():
        ids = set()
        for w in (root, state.get("capsule")):
            if w is None:
                continue
            try:
                ids.add(int(w.winfo_id()))
                ids.add(int(w.winfo_toplevel().winfo_id()))
            except Exception:
                pass
        return ids

    def set_status(text, color=MUTED):
        status_var.set(text)
        status_lbl.configure(fg=color)

    def copy_to_clipboard(text):
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()

    # ---------------- 迷你完成胶囊（录完贴在悬浮球旁，拖走即收起）
    capsule_bg_cache = {}

    def close_capsule():
        w = state.get("capsule")
        state["capsule"] = None
        state["capsule_path"] = None
        state["capsule_play_btn"] = None
        if w is not None:
            try:
                w.destroy()
            except Exception:
                pass

    def _sync_capsule_play_btn():
        btn = state.get("capsule_play_btn")
        cp = state.get("capsule_path")
        if btn is None or not cp:
            return
        try:
            if not btn.winfo_exists():
                return
            is_p = (state["playing_path"] == cp)
            btn.configure(text=("■" if is_p else "▶"),
                          bg=(AUDIO_ACCENT if is_p else PANEL),
                          fg=("white" if is_p else FG))
        except Exception:
            pass

    def show_capsule(filepath, dur, actual_fmt, saved_sec=0.0):
        close_capsule()
        if state["expanded"]:
            return
        w, h = CAPSULE_W, CAPSULE_H
        ox_now = int(root.winfo_x())
        oy_now = int(root.winfo_y())
        # 悬浮球靠右则胶囊在左，靠左则在右
        if ox_now + ORB_SIZE + 8 + w <= sw:
            cx = ox_now + ORB_SIZE + 8
        else:
            cx = max(8, ox_now - w - 8)
        cy = max(8, min(sh - h - 8, oy_now + (ORB_SIZE - h) // 2))

        cap = tk.Toplevel(root)
        cap.overrideredirect(True)
        cap.attributes("-topmost", True)
        cap.configure(bg=CHROMA_KEY)
        try:
            cap.attributes("-transparentcolor", CHROMA_KEY)
        except Exception:
            pass
        cap.geometry("%dx%d+%d+%d" % (w, h, cx, cy))

        cvs = tk.Canvas(cap, width=w, height=h, bg=CHROMA_KEY, highlightthickness=0, bd=0)
        cvs.pack(fill="both", expand=True)

        bg_photo = capsule_bg_cache.get((w, h))
        if bg_photo is None:
            bg_photo = ImageTk.PhotoImage(render_capsule_bg_image(w, h, AUDIO_ACCENT, CAPSULE_BG))
            capsule_bg_cache[(w, h)] = bg_photo
        cvs.create_image(0, 0, anchor="nw", image=bg_photo)

        inner = tk.Frame(cap, bg=CAPSULE_BG)
        cvs.create_window(12, h // 2, anchor="w", window=inner, width=w - 24, height=h - 12)

        # 右侧按钮：播放 / 展开列表 / 关闭
        btns = tk.Frame(inner, bg=CAPSULE_BG)
        btns.pack(side="right")

        pbtn = tk.Button(btns, text="▶", font=font_small, bg=PANEL, fg=FG,
                         relief="flat", bd=0, width=2, pady=1, cursor="hand2",
                         command=lambda p=filepath: toggle_play_recording(p))
        pbtn.pack(side="left", padx=(0, 3))

        ebtn = tk.Button(btns, text="☰", font=font_small, bg=PANEL, fg=FG,
                         relief="flat", bd=0, width=2, pady=1, cursor="hand2",
                         command=lambda: (close_capsule(), expand()))
        ebtn.pack(side="left", padx=(0, 3))

        xbtn = tk.Button(btns, text="×", font=font_small, bg=CAPSULE_BG, fg=MUTED,
                         activebackground=REC, activeforeground="white",
                         relief="flat", bd=0, width=2, pady=1, cursor="hand2",
                         command=close_capsule)
        xbtn.pack(side="left")

        # 左侧拖拽区
        drag_box = tk.Frame(inner, bg=CAPSULE_BG, cursor="hand2")
        drag_box.pack(side="left", fill="both", expand=True, padx=(0, 4))

        dur_s = format_duration_short(dur)
        sub_txt = ("压%.1fs · 拖进聊天框" % saved_sec) if saved_sec >= 0.4 else ("%s · 按住拖进聊天框" % actual_fmt.upper())
        l1 = tk.Label(drag_box, text="⠿ 语音 %s" % dur_s, bg=CAPSULE_BG, fg=FG,
                      font=font_bold, anchor="w", cursor="hand2")
        l1.pack(fill="x")
        l2 = tk.Label(drag_box, text=sub_txt, bg=CAPSULE_BG, fg=MUTED,
                      font=font_small, anchor="w", cursor="hand2")
        l2.pack(fill="x")

        cap_drag = {"x": 0, "y": 0, "dragging": False}

        def _cap_down(e):
            cap_drag["x"], cap_drag["y"] = e.x_root, e.y_root
            cap_drag["dragging"] = False

        def _cap_move(e):
            if cap_drag["dragging"] or state["in_drag"]:
                return
            if abs(e.x_root - cap_drag["x"]) + abs(e.y_root - cap_drag["y"]) >= 5:
                cap_drag["dragging"] = True
                state["in_drag"] = True
                l2.configure(text="移到 AI 聊天框松手…", fg=AUDIO_ACCENT)
                cap.update_idletasks()
                dropped, cancelled, err = start_native_file_drag(filepath)
                state["in_drag"] = False
                if dropped:
                    close_capsule()
                    set_status("已拖放到目标窗口！", OK)
                elif err:
                    try:
                        l2.configure(text="拖放失败，可 Ctrl+V", fg=REC)
                    except Exception:
                        pass
                else:
                    try:
                        l2.configure(text=sub_txt, fg=MUTED)
                    except Exception:
                        pass

        def _cap_up(_e):
            if not cap_drag["dragging"] and not state["in_drag"]:
                if copy_file_to_clipboard(filepath):
                    try:
                        l2.configure(text="已复制，可 Ctrl+V 粘贴", fg=OK)
                    except Exception:
                        pass

        for wgt in (drag_box, l1, l2):
            wgt.bind("<ButtonPress-1>", _cap_down)
            wgt.bind("<B1-Motion>", _cap_move)
            wgt.bind("<ButtonRelease-1>", _cap_up)

        state["capsule"] = cap
        state["capsule_path"] = filepath
        state["capsule_play_btn"] = pbtn
        _sync_capsule_play_btn()

    # ---------------- 音频预览播放
    def stop_preview_playback(refresh_ui=True):
        if state["playing_path"] is not None:
            state["play_token"] += 1
            state["playing_path"] = None
            try:
                sd.stop()
            except Exception:
                pass
            if refresh_ui and state["mode"] == "audio":
                render_audio_cards()
            _sync_capsule_play_btn()

    def toggle_play_recording(filepath):
        if state["recording"]:
            return
        if state["playing_path"] == filepath:
            stop_preview_playback(refresh_ui=True)
            set_status("已停止试听", MUTED)
            return

        stop_preview_playback(refresh_ui=False)
        token = state["play_token"] + 1
        state["play_token"] = token
        state["playing_path"] = filepath
        render_audio_cards()
        _sync_capsule_play_btn()
        set_status("正在试听…", AUDIO_ACCENT)

        def _play():
            try:
                data, sr = decode_audio_file(filepath, target_sr=AUDIO_SAMPLE_RATE)
                if state["play_token"] != token:
                    return
                sd.play(data, samplerate=sr)
                sd.wait()
                if state["play_token"] == token:
                    root.after(0, lambda: _on_play_finished(token))
            except Exception as exc:
                err = str(exc)[:40]
                if state["play_token"] == token:
                    root.after(0, lambda: _on_play_error(token, err))

        threading.Thread(target=_play, daemon=True).start()

    def _on_play_finished(token):
        if state["play_token"] == token:
            state["playing_path"] = None
            if state["mode"] == "audio":
                render_audio_cards()
            _sync_capsule_play_btn()
            set_status("试听结束", MUTED)

    def _on_play_error(token, err):
        if state["play_token"] == token:
            state["playing_path"] = None
            if state["mode"] == "audio":
                render_audio_cards()
            _sync_capsule_play_btn()
            set_status("试听失败: " + err, REC)

    # ---------------- 音频文件列表 & 原生拖拽卡片
    def delete_recording(filepath):
        if state["playing_path"] == filepath:
            stop_preview_playback(refresh_ui=False)
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception as exc:
            set_status("删除失败: " + str(exc)[:30], REC)
            return
        meta = _load_recordings_meta()
        bn = os.path.basename(filepath)
        if bn in meta:
            del meta[bn]
            _save_recordings_meta(meta)
        refresh_audio_list()
        set_status("已删除录音", MUTED)

    def transcribe_recording_on_demand(filepath):
        if state["busy"]:
            return
        if state["recognizer"].rec is None:
            set_status(state.get("stt_reason") or "语音模型还在加载，稍后再试…", WARN)
            return
        stop_preview_playback(refresh_ui=True)
        state["busy"] = True
        draw_busy()
        set_status("正在将该录音转为文字…", WARN)
        use_fillers = bool(filler_var.get())
        ai_cfg = dict(cfg.get("ai_polish", {}))
        ai_cfg["enabled"] = bool(ai_polish_var.get())

        def _worker():
            try:
                t0 = time.time()
                samples, _ = decode_audio_file(filepath, target_sr=SAMPLE_RATE)
                raw_text = state["recognizer"].transcribe(samples)
                text = ""
                if raw_text:
                    text = state["processor"].clean_local(raw_text, remove_fillers=use_fillers)
                    if ai_cfg.get("enabled") and text:
                        text, _, _ = state["processor"].ai_polish(text, ai_cfg)
                cost = time.time() - t0
                root.after(0, lambda: _on_ondemand_transcribe(text, cost))
            except Exception as exc:
                err = str(exc)[:50]
                root.after(0, lambda: _on_ondemand_error(err))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_ondemand_transcribe(text, cost):
        state["busy"] = False
        if not text:
            draw_idle()
            set_status("该录音未识别出文字", MUTED)
            return
        push_history(text)
        txt.delete("1.0", "end")
        txt.insert("1.0", text)
        copy_to_clipboard(text)
        draw_done()
        set_status("已转文字并复制（%.1f秒 · 点「文字」查看）" % cost, OK)

    def _on_ondemand_error(err):
        state["busy"] = False
        draw_idle()
        set_status("转文字失败: " + err, REC)

    def render_audio_cards():
        for child in audio_list_frame.winfo_children():
            child.destroy()

        items = state["recordings"]
        if not items:
            empty = tk.Frame(audio_list_frame, bg=PANEL)
            empty.pack(fill="both", expand=True, padx=16, pady=42)
            tk.Label(empty, text="🎙  音频模式已就绪", bg=PANEL, fg=FG, font=font_bold).pack(pady=(0, 6))
            tk.Label(
                empty,
                text="按鼠标侧键 / 热键开始说话，说完再按一次结束\n自动生成 MP3 卡片，直接拖进 AI 聊天框即可",
                bg=PANEL, fg=MUTED, font=font_ui, justify="center",
            ).pack()
            audio_canvas.yview_moveto(0)
            return

        for idx, item in enumerate(items):
            is_newest = (idx == 0)
            base_bg = CARD_NEW if is_newest else CARD
            bar_color = AUDIO_ACCENT if is_newest else "#3b4859"
            fp = item["path"]

            card = tk.Frame(audio_list_frame, bg=base_bg)
            card.pack(fill="x", padx=6, pady=(6 if idx == 0 else 4, 0))

            stripe = tk.Frame(card, bg=bar_color, width=3)
            stripe.pack(side="left", fill="y")

            # 右侧操作按钮区
            acts = tk.Frame(card, bg=base_bg)
            acts.pack(side="right", padx=(4, 6), pady=6)

            is_playing = (state["playing_path"] == fp)
            play_btn = tk.Button(
                acts, text=("■" if is_playing else "▶"), font=font_small,
                bg=(AUDIO_ACCENT if is_playing else PANEL), fg=("white" if is_playing else FG),
                relief="flat", bd=0, width=2, pady=2, cursor="hand2",
                command=lambda p=fp: toggle_play_recording(p),
            )
            play_btn.pack(side="left", padx=(0, 3))

            cp_btn = tk.Button(
                acts, text="复制", font=font_small, bg=PANEL, fg=FG,
                relief="flat", bd=0, padx=5, pady=2, cursor="hand2",
                command=lambda p=fp: _copy_audio_file(p),
            )
            cp_btn.pack(side="left", padx=(0, 3))

            tr_btn = tk.Button(
                acts, text="转字", font=font_small, bg=PANEL, fg=FG,
                relief="flat", bd=0, padx=5, pady=2, cursor="hand2",
                command=lambda p=fp: transcribe_recording_on_demand(p),
            )
            tr_btn.pack(side="left", padx=(0, 3))

            del_btn = tk.Button(
                acts, text="×", font=font_small, bg=PANEL, fg=MUTED,
                activebackground=REC, activeforeground="white",
                relief="flat", bd=0, width=2, pady=2, cursor="hand2",
                command=lambda p=fp: delete_recording(p),
            )
            del_btn.pack(side="left")

            # 左侧可拖拽区
            drag_area = tk.Frame(card, bg=base_bg, cursor="hand2")
            drag_area.pack(side="left", fill="both", expand=True, padx=(8, 4), pady=5)

            ts_str = time.strftime("%m-%d %H:%M:%S", time.localtime(item["created_at"]))
            dur_str = format_duration_short(item["duration"])
            size_str = format_file_size(item["size"])
            tag_prefix = "⠿ " + ("【最新】" if is_newest else "")
            line1 = tk.Label(
                drag_area,
                text="%s%s  ·  %s" % (tag_prefix, ts_str, dur_str),
                bg=base_bg, fg=FG, font=font_bold if is_newest else font_ui, anchor="w", cursor="hand2",
            )
            line1.pack(fill="x")
            line2 = tk.Label(
                drag_area,
                text="%s  ·  %s  ·  按住拖到聊天框" % (item["format"].upper(), size_str),
                bg=base_bg, fg=MUTED, font=font_small, anchor="w", cursor="hand2",
            )
            line2.pack(fill="x")

            def _bind_card_drag(widgets, path, normal_bg, frame_card, frame_acts):
                local = {"x": 0, "y": 0, "dragging": False}

                def _set_bg(c):
                    try:
                        frame_card.configure(bg=c)
                        frame_acts.configure(bg=c)
                        for w in widgets:
                            w.configure(bg=c)
                    except Exception:
                        pass

                def _on_enter(_e):
                    if not state["in_drag"]:
                        _set_bg(CARD_HOVER)

                def _on_leave(_e):
                    if not state["in_drag"]:
                        _set_bg(normal_bg)

                def _on_down(e):
                    local["x"], local["y"] = e.x_root, e.y_root
                    local["dragging"] = False

                def _on_move(e):
                    if local["dragging"] or state["in_drag"]:
                        return
                    if abs(e.x_root - local["x"]) + abs(e.y_root - local["y"]) >= 5:
                        local["dragging"] = True
                        state["in_drag"] = True
                        set_status("拖放中：移到 AI 聊天框松手即可…", AUDIO_ACCENT)
                        root.update_idletasks()
                        dropped, cancelled, err = start_native_file_drag(path)
                        state["in_drag"] = False
                        _set_bg(normal_bg)
                        if dropped:
                            set_status("已拖放到目标窗口！", OK)
                        elif err:
                            set_status("拖放失败: %s（可点复制后 Ctrl+V）" % err, REC)
                        else:
                            set_status("拖放已取消", MUTED)

                def _on_up(_e):
                    if not local["dragging"] and not state["in_drag"]:
                        _copy_audio_file(path)

                for w in widgets:
                    w.bind("<Enter>", _on_enter)
                    w.bind("<Leave>", _on_leave)
                    w.bind("<ButtonPress-1>", _on_down)
                    w.bind("<B1-Motion>", _on_move)
                    w.bind("<ButtonRelease-1>", _on_up)

            _bind_card_drag((drag_area, line1, line2), fp, base_bg, card, acts)

        audio_canvas.update_idletasks()
        audio_canvas.configure(scrollregion=audio_canvas.bbox("all"))

    def _copy_audio_file(filepath):
        if copy_file_to_clipboard(filepath):
            set_status("已复制音频文件 · 可 Ctrl+V 粘贴或按住拖动", OK)
        else:
            set_status("复制文件失败", REC)

    def refresh_audio_list(scroll_top=False):
        state["recordings"] = list_recordings()
        render_audio_cards()
        if scroll_top:
            audio_canvas.yview_moveto(0)

    def open_recordings_dir():
        try:
            os.makedirs(RECORDINGS_DIR, exist_ok=True)
            os.startfile(RECORDINGS_DIR)
            set_status("已打开录音文件夹", OK)
        except Exception as exc:
            set_status("打不开文件夹: " + str(exc)[:30], REC)

    def on_clear_audio():
        if not state["recordings"]:
            set_status("录音列表为空", MUTED)
            return
        now = time.time()
        if now > state["clear_confirm_until"]:
            state["clear_confirm_until"] = now + 3.0
            clear_audio_btn.configure(text="确认清空", bg=REC, fg="white")
            set_status("3 秒内再点一次「确认清空」将删除全部录音", WARN)
            root.after(3100, lambda: clear_audio_btn.configure(text="清空", bg=PANEL, fg=FG) if time.time() > state["clear_confirm_until"] else None)
            return
        state["clear_confirm_until"] = 0.0
        clear_audio_btn.configure(text="清空", bg=PANEL, fg=FG)
        stop_preview_playback(refresh_ui=False)
        for item in list(state["recordings"]):
            try:
                if os.path.exists(item["path"]):
                    os.remove(item["path"])
            except Exception:
                pass
        _save_recordings_meta({})
        refresh_audio_list(scroll_top=True)
        set_status("已清空全部录音", MUTED)

    def toggle_audio_format():
        cur = cfg["audio_mode"].get("format", "mp3")
        nxt = "wav" if cur == "mp3" else "mp3"
        if nxt == "mp3" and not find_ffmpeg():
            set_status("未检测到 ffmpeg，继续使用 WAV", WARN)
            nxt = "wav"
        cfg["audio_mode"]["format"] = nxt
        save_config(cfg)
        fmt_btn.configure(text=nxt.upper())
        set_status("录音格式已切换为 " + nxt.upper(), OK)

    POPUP_LABELS = {"capsule": "弹窗:胶囊", "panel": "弹窗:面板", "none": "弹窗:不弹"}

    def cycle_audio_popup():
        order = ("capsule", "panel", "none")
        cur = cfg["audio_mode"].get("popup", "capsule")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "capsule"
        cfg["audio_mode"]["popup"] = nxt
        save_config(cfg)
        popup_btn.configure(text=POPUP_LABELS[nxt])
        tips = {"capsule": "录完弹出迷你拖拽胶囊", "panel": "录完自动展开完整面板", "none": "录完不弹窗，保持悬浮球"}
        set_status(tips[nxt], OK)

    # ---------------- 历史记录
    def push_history(text):
        hist = state["history"]
        hist.insert(0, text)
        if len(hist) > 10:
            del hist[10:]
        labels = ["%d. %s" % (i + 1, (h.replace("\n", " ")[:28] + ("…" if len(h) > 28 else ""))) for i, h in enumerate(hist)]
        hist_box.configure(values=labels)
        if labels:
            hist_var.set(labels[0])

    def on_pick_history(*_):
        idx = hist_box.current()
        if 0 <= idx < len(state["history"]):
            val = state["history"][idx]
            txt.delete("1.0", "end")
            txt.insert("1.0", val)
            copy_to_clipboard(val)
            set_status("已还原并复制历史记录", OK)

    hist_box.bind("<<ComboboxSelected>>", on_pick_history)

    # ---------------- 外观状态（抗锯齿透明圆球 + 声波脉冲）
    def draw_idle():
        _set_orb_frame("idle", mode_accent(), level=0.0, text="")

    def draw_recording(level=0.0, sec_text="0"):
        _set_orb_frame("recording", REC, level=level, text=sec_text)

    def draw_busy():
        _set_orb_frame("busy", WARN, level=0.0, text="…")

    def draw_done():
        _set_orb_frame("done", OK, level=0.0, text="")
        root.after(1200, lambda: draw_idle() if (not state["recording"] and not state["busy"]) else None)

    # ---------------- 模式切换（文字模式 <-> 音频模式）
    def set_mode(new_mode, announce=True):
        if new_mode not in ("text", "audio"):
            return
        if state["recording"] or state["busy"]:
            set_status("录音或处理中，请稍后切换模式", WARN)
            return
        if new_mode != "audio":
            stop_preview_playback(refresh_ui=False)
            close_capsule()
        state["mode"] = new_mode
        mode_var.set(new_mode)
        cfg["mode"] = new_mode
        save_config(cfg)

        if new_mode == "text":
            mode_text_btn.configure(bg=ACCENT, fg="white")
            mode_audio_btn.configure(bg=PANEL, fg=MUTED)
            audio_actions.pack_forget()
            text_actions.pack(side="left", fill="x", expand=True)
            audio_body.pack_forget()
            text_body.pack(fill="both", expand=True)
            audio_opts.pack_forget()
            text_opts.pack(side="left", fill="x", expand=True)
            rec_btn.configure(bg=ACCENT)
            if announce:
                if state["recognizer"].rec is None:
                    reason = state.get("stt_reason")
                    if reason:
                        set_status(reason, WARN)
                    else:
                        set_status("文字模式 · 模型加载中…", MUTED)
                else:
                    set_status("已切换文字模式 · 按触发键开始", ACCENT)
        else:
            mode_text_btn.configure(bg=PANEL, fg=MUTED)
            mode_audio_btn.configure(bg=AUDIO_ACCENT, fg="white")
            text_actions.pack_forget()
            audio_actions.pack(side="left", fill="x", expand=True)
            text_body.pack_forget()
            audio_body.pack(fill="both", expand=True)
            text_opts.pack_forget()
            audio_opts.pack(side="left", fill="x", expand=True)
            rec_btn.configure(bg=AUDIO_ACCENT)
            cur_fmt = cfg["audio_mode"].get("format", "mp3")
            if cur_fmt == "mp3" and not find_ffmpeg():
                cur_fmt = "wav"
            fmt_btn.configure(text=cur_fmt.upper())
            popup_btn.configure(text=POPUP_LABELS.get(cfg["audio_mode"].get("popup", "capsule"), "弹窗:胶囊"))
            refresh_audio_list(scroll_top=True)
            if announce:
                set_status("已切换音频模式 · 录完直接拖进 AI 聊天框", AUDIO_ACCENT)
        draw_idle()

    mode_text_btn.configure(command=lambda: set_mode("text"))
    mode_audio_btn.configure(command=lambda: set_mode("audio"))
    open_dir_btn.configure(command=open_recordings_dir)
    clear_audio_btn.configure(command=on_clear_audio)
    fmt_btn.configure(command=toggle_audio_format)
    popup_btn.configure(command=cycle_audio_popup)

    set_mode(state["mode"], announce=False)

    # ---------------- 展开/收起
    def expand():
        close_capsule()
        if state["expanded"]:
            return
        state["expanded"] = True
        x = min(int(root.winfo_x()), sw - PANEL_W)
        y = min(int(root.winfo_y()), sh - PANEL_H)
        x = max(0, x)
        y = max(0, y)
        try:
            root.attributes("-transparentcolor", "")
        except Exception:
            pass
        root.configure(bg=BG)
        orb.pack_forget()
        panel.pack(fill="both", expand=True)
        root.geometry("%dx%d+%d+%d" % (PANEL_W, PANEL_H, x, y))
        root.lift()
        root.update_idletasks()
        if state["mode"] == "audio":
            refresh_audio_list()

    def collapse():
        if not state["expanded"]:
            return
        state["expanded"] = False
        x, y = int(root.winfo_x()), int(root.winfo_y())
        x = max(0, min(x, sw - ORB_SIZE))
        y = max(0, min(y, sh - ORB_SIZE))
        state["ox"], state["oy"] = x, y
        panel.pack_forget()
        root.configure(bg=CHROMA_KEY)
        try:
            root.attributes("-transparentcolor", CHROMA_KEY)
        except Exception:
            pass
        orb.pack()
        root.geometry("%dx%d+%d+%d" % (ORB_SIZE, ORB_SIZE, x, y))
        if state["recording"]:
            draw_recording(0.0, "%d" % int(time.time() - state["started_at"]))
        elif state["busy"]:
            draw_busy()
        else:
            draw_idle()

    # ---------------- 拖动 + 点击判定
    drag = {"x": 0, "y": 0, "moved": False}

    def on_press(event):
        drag["x"], drag["y"] = event.x_root, event.y_root
        drag["moved"] = False

    def on_motion(event):
        dx = event.x_root - drag["x"]
        dy = event.y_root - drag["y"]
        if abs(dx) + abs(dy) > 4:
            drag["moved"] = True
            root.geometry("+%d+%d" % (root.winfo_x() + dx, root.winfo_y() + dy))
            drag["x"], drag["y"] = event.x_root, event.y_root

    def on_release(event):
        if not drag["moved"]:
            if state["expanded"]:
                return
            expand()
        if not state["expanded"]:
            state["ox"], state["oy"] = root.winfo_x(), root.winfo_y()
            save_pos()

    orb.bind("<ButtonPress-1>", on_press)
    orb.bind("<B1-Motion>", on_motion)
    orb.bind("<ButtonRelease-1>", on_release)
    head.bind("<ButtonPress-1>", on_press)
    head.bind("<B1-Motion>", on_motion)
    status_lbl.bind("<ButtonPress-1>", on_press)
    status_lbl.bind("<B1-Motion>", on_motion)

    def save_pos():
        cfg["orb_pos"] = [state["ox"], state["oy"]]
        save_config(cfg)

    # ---------------- 打开词库 / AI 润色设置
    def open_hotwords():
        try:
            if not os.path.exists(HOTWORDS_PATH):
                ex = os.path.join(APP_DIR, "hotwords.example.json")
                if os.path.exists(ex):
                    shutil.copyfile(ex, HOTWORDS_PATH)
                else:
                    with open(HOTWORDS_PATH, "w", encoding="utf-8") as f:
                        json.dump({"exact": {}, "regex": [], "ai_vocab": []}, f, ensure_ascii=False, indent=2)
            os.startfile(HOTWORDS_PATH)
            set_status("已打开词库，保存后自动生效", OK)
        except Exception as exc:
            set_status("打不开词库: " + str(exc), REC)

    def open_ai_settings():
        dlg = tk.Toplevel(root)
        dlg.title("AI 润色设置（OpenAI 兼容 / 本地 Ollama）")
        dlg.geometry("430x270")
        dlg.configure(bg=BG)
        dlg.attributes("-topmost", True)
        dlg.grab_set()

        ai_cfg = cfg["ai_polish"]
        base_var = tk.StringVar(value=ai_cfg.get("api_base", ""))
        key_var = tk.StringVar(value=ai_cfg.get("api_key", ""))
        model_var = tk.StringVar(value=ai_cfg.get("model", ""))
        to_var = tk.StringVar(value=str(ai_cfg.get("timeout_sec", 6.0)))

        def add_row(label, var, show=None):
            f = tk.Frame(dlg, bg=BG)
            f.pack(fill="x", padx=14, pady=4)
            tk.Label(f, text=label, width=9, anchor="w", bg=BG, fg=MUTED, font=font_ui).pack(side="left")
            e = tk.Entry(f, textvariable=var, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", font=font_ui)
            if show:
                e.configure(show=show)
            e.pack(side="left", fill="x", expand=True, ipady=3)

        add_row("API 地址", base_var)
        add_row("API Key", key_var, show="*")
        add_row("模型名称", model_var)
        add_row("超时(秒)", to_var)

        preset_row = tk.Frame(dlg, bg=BG)
        preset_row.pack(fill="x", padx=14, pady=(6, 2))
        tk.Label(preset_row, text="快捷预设:", bg=BG, fg=MUTED, font=font_ui).pack(side="left")

        def set_ollama():
            base_var.set("http://127.0.0.1:11434/v1")
            key_var.set("")
            model_var.set("qwen2.5:7b")
            to_var.set("8.0")

        def set_deepseek():
            base_var.set("https://api.deepseek.com/v1")
            model_var.set("deepseek-chat")
            to_var.set("6.0")

        tk.Button(preset_row, text="本地 Ollama", command=set_ollama, bg=PANEL, fg=FG,
                  relief="flat", font=font_ui, padx=8, pady=2, cursor="hand2").pack(side="left", padx=6)
        tk.Button(preset_row, text="DeepSeek API", command=set_deepseek, bg=PANEL, fg=FG,
                  relief="flat", font=font_ui, padx=8, pady=2, cursor="hand2").pack(side="left")

        msg_var = tk.StringVar(value="提示：未开 AI 润色时也会自动使用本地词库 + 去口水")
        msg_lbl = tk.Label(dlg, textvariable=msg_var, bg=BG, fg=MUTED, font=font_ui, anchor="w")
        msg_lbl.pack(fill="x", padx=14, pady=(6, 4))

        act = tk.Frame(dlg, bg=BG)
        act.pack(fill="x", padx=14, pady=(4, 10))

        def save_and_close():
            try:
                tval = max(1.5, float(to_var.get().strip() or 6.0))
            except ValueError:
                tval = 6.0
            cfg["ai_polish"] = {
                "enabled": bool(ai_polish_var.get()),
                "api_base": base_var.get().strip(),
                "api_key": key_var.get().strip(),
                "model": model_var.get().strip(),
                "timeout_sec": tval,
            }
            save_config(cfg)
            set_status("AI 润色配置已保存", OK)
            dlg.destroy()

        def test_conn():
            msg_var.set("正在测试连接…")
            msg_lbl.configure(fg=WARN)
            test_cfg = {
                "enabled": True,
                "api_base": base_var.get().strip(),
                "api_key": key_var.get().strip(),
                "model": model_var.get().strip(),
                "timeout_sec": max(2.0, float(to_var.get().strip() or 6.0)),
            }

            def _t():
                out, ok, err = state["processor"].ai_polish("帮我查一下吉特哈布涨薪榜", test_cfg)
                if ok:
                    dlg.after(0, lambda: (msg_var.set("连接成功 → " + out), msg_lbl.configure(fg=OK)))
                else:
                    dlg.after(0, lambda: (msg_var.set("失败: " + err), msg_lbl.configure(fg=REC)))

            threading.Thread(target=_t, daemon=True).start()

        tk.Button(act, text="测试连接", command=test_conn, bg=PANEL, fg=FG,
                  relief="flat", font=font_ui, padx=10, pady=4, cursor="hand2").pack(side="left")
        tk.Button(act, text="保存", command=save_and_close, bg=ACCENT, fg="white",
                  relief="flat", font=font_ui, padx=14, pady=4, cursor="hand2").pack(side="right")

    # ---------------- 右键菜单
    menu = tk.Menu(root, tearoff=0, bg=PANEL, fg=FG, activebackground=ACCENT, activeforeground="white", bd=0)
    menu.add_command(label="展开面板", command=lambda: expand() if not state["expanded"] else None)
    menu.add_command(label="收起", command=collapse)
    menu.add_separator()
    menu.add_radiobutton(label="文字模式（转写粘贴）", variable=mode_var, value="text", command=lambda: set_mode("text"))
    menu.add_radiobutton(label="音频模式（录音拖拽）", variable=mode_var, value="audio", command=lambda: set_mode("audio"))
    menu.add_command(label="打开录音文件夹", command=open_recordings_dir)
    menu.add_separator()
    menu.add_command(label="编辑术语词库", command=open_hotwords)
    menu.add_command(label="AI 润色设置", command=open_ai_settings)
    menu.add_separator()
    menu.add_command(label="退出", command=lambda: quit_app())

    def show_menu(event):
        menu.tk_popup(event.x_root, event.y_root)

    orb.bind("<Button-3>", show_menu)
    head.bind("<Button-3>", show_menu)
    status_lbl.bind("<Button-3>", show_menu)

    # ---------------- 模型加载（可选：纯音频模式零模型秒开）
    def load_worker():
        reason = stt_unavailable_reason(cfg)
        if reason:
            state["stt_reason"] = reason
            def _no_stt():
                if state["mode"] == "audio":
                    set_status("音频模式就绪 · 按触发键开始", AUDIO_ACCENT)
                else:
                    set_status(reason, WARN)
            root.after(0, _no_stt)
            return
        try:
            state["recognizer"].load()
            state["stt_reason"] = ""
            vad_tag = " · VAD" if state["recognizer"].vad_cfg is not None else ""
            def _ready():
                if state["mode"] == "audio":
                    set_status("音频模式就绪 · 按触发键开始", AUDIO_ACCENT)
                else:
                    set_status("就绪%s · 按触发键开始" % vad_tag)
            root.after(0, _ready)
        except Exception as exc:
            err = str(exc)
            state["stt_reason"] = "模型加载失败: " + err
            def _fail():
                if state["mode"] == "audio":
                    set_status("音频模式就绪（文字模型未加载）", AUDIO_ACCENT)
                else:
                    set_status("模型加载失败: " + err, REC)
            root.after(0, _fail)

    if state["mode"] == "audio":
        set_status("音频模式就绪 · 按触发键开始", AUDIO_ACCENT)
    threading.Thread(target=load_worker, daemon=True).start()

    # ---------------- 音频模式保存流水线（可选长空白压缩 + 自动贴入 + 迷你胶囊）
    def do_save_audio(samples, sample_rate):
        fmt = cfg["audio_mode"].get("format", "mp3")
        bitrate = cfg["audio_mode"].get("bitrate", "64k")
        max_files = 20 if audio_limit_var.get() else 0
        do_compress = bool(audio_compress_var.get())
        min_sil = float(cfg["audio_mode"].get("silence_min_sec", 1.2) or 1.2)
        keep_sil = float(cfg["audio_mode"].get("silence_keep_sec", 0.35) or 0.35)

        def worker():
            try:
                proc_samples = samples
                saved_sec = 0.0
                if do_compress:
                    proc_samples, saved_sec = compress_long_silence(
                        samples, sample_rate, min_silence=min_sil, keep=keep_sil
                    )
                path, dur, actual_fmt = save_audio_recording(
                    proc_samples, sample_rate, fmt=fmt, bitrate=bitrate, max_files=max_files
                )
                root.after(0, lambda: on_audio_saved(path, dur, actual_fmt, saved_sec))
            except Exception as exc:
                err = str(exc)[:60]
                root.after(0, lambda: finish_error("保存录音失败: " + err))

        threading.Thread(target=worker, daemon=True).start()

    def on_audio_saved(path, dur, actual_fmt, saved_sec=0.0):
        state["busy"] = False
        rec_btn.configure(text="● 录音", bg=mode_accent(), state="normal")
        draw_done()

        want_paste = bool(audio_auto_paste_var.get())
        copied = False
        if audio_auto_copy_var.get() or want_paste:
            copied = copy_file_to_clipboard(path)

        refresh_audio_list(scroll_top=True)
        popup_mode = cfg["audio_mode"].get("popup", "capsule")
        cut_tag = ("，已压%.1fs空白" % saved_sec) if saved_sec >= 0.4 else ""

        if want_paste and copied:
            target = state.get("target_hwnd") or state.get("last_target") or 0

            def _paste_audio():
                try:
                    if target and target not in own_hwnds():
                        ensure_foreground(target)
                    time.sleep(max(0, cfg.get("paste_delay_ms", 60)) / 1000.0)
                    if user32.GetForegroundWindow() in own_hwnds():
                        root.after(0, lambda: (
                            set_status("已复制 %s（%s%s）· 切到聊天框 Ctrl+V" % (actual_fmt.upper(), format_duration_short(dur), cut_tag), OK),
                            show_capsule(path, dur, actual_fmt, saved_sec) if (popup_mode == "capsule" and not state["expanded"]) else None,
                        ))
                        return
                    send_ctrl_v()
                    root.after(0, lambda: set_status(
                        "已自动贴入 %s（%s%s）" % (actual_fmt.upper(), format_duration_short(dur), cut_tag), OK
                    ))
                except Exception as exc:
                    msg = str(exc)[:40]
                    root.after(0, lambda: set_status("自动贴入失败: " + msg, REC))

            threading.Thread(target=_paste_audio, daemon=True).start()
            return

        if popup_mode == "panel":
            expand()
            root.lift()
        elif popup_mode == "capsule" and not state["expanded"]:
            show_capsule(path, dur, actual_fmt, saved_sec)

        hint = "拖放或 Ctrl+V" if copied else "按住拖进聊天框"
        set_status("已保存 %s（%s%s）· %s" % (actual_fmt.upper(), format_duration_short(dur), cut_tag, hint), OK)

    # ---------------- 转录 → 纠错/润色 → 复制 → 粘贴
    def do_transcribe(samples, dur):
        use_fillers = bool(filler_var.get())
        ai_cfg = dict(cfg.get("ai_polish", {}))
        ai_cfg["enabled"] = bool(ai_polish_var.get())

        def worker():
            try:
                t0 = time.time()
                raw_text = state["recognizer"].transcribe(samples)

                # 极短片段空耳过滤
                if raw_text and dur < 1.5 and raw_text.strip().lower().rstrip(".!。，,") in SHORT_HALLUC:
                    raw_text = ""

                polished_flag = False
                ai_err = ""
                if raw_text:
                    text = state["processor"].clean_local(raw_text, remove_fillers=use_fillers)
                    if ai_cfg.get("enabled") and text:
                        root.after(0, lambda: set_status("AI 润色中…", WARN))
                        text, polished_flag, ai_err = state["processor"].ai_polish(text, ai_cfg)
                else:
                    text = ""

                cost = time.time() - t0
                root.after(0, lambda: show_result(text, cost, dur, polished_flag, ai_err))
            except Exception as exc:
                root.after(0, lambda: finish_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def finish_error(msg):
        state["busy"] = False
        rec_btn.configure(text="● 录音", bg=mode_accent(), state="normal")
        draw_idle()
        set_status(msg if ("失败" in msg or "出错" in msg) else ("识别出错: " + msg), REC)

    def show_result(text, cost, dur=0.0, polished=False, ai_err=""):
        state["busy"] = False
        rec_btn.configure(text="● 录音", bg=mode_accent(), state="normal")

        if not text:
            draw_idle()
            set_status("没识别到内容", MUTED)
            return

        push_history(text)

        if append_var.get():
            existing = txt.get("1.0", "end").strip()
            txt.delete("1.0", "end")
            txt.insert("1.0", (existing + "\n" + text).strip() if existing else text)
        else:
            txt.delete("1.0", "end")
            txt.insert("1.0", text)

        clip = txt.get("1.0", "end").strip() if append_var.get() else text
        if auto_copy_var.get() or auto_paste_var.get():
            copy_to_clipboard(clip)

        draw_done()
        tag = " · AI润色" if polished else (" · 已回退本地" if ai_err else "")

        if not auto_paste_var.get():
            set_status(("已复制" if auto_copy_var.get() else "已识别") + "（%.1f秒%s）" % (cost, tag), OK)
            return

        target = state.get("target_hwnd") or state.get("last_target") or 0
        use_typing = bool(type_mode_var.get())

        def paste_worker():
            try:
                if target and target not in own_hwnds():
                    ensure_foreground(target)
                time.sleep(max(0, cfg.get("paste_delay_ms", 60)) / 1000.0)
                if user32.GetForegroundWindow() in own_hwnds():
                    root.after(0, lambda: set_status("文字在剪贴板，回目标窗口 Ctrl+V", OK))
                    return
                if use_typing:
                    send_unicode_text(clip)
                    root.after(0, lambda: set_status("已模拟输入（%.1f秒%s）" % (cost, tag), OK))
                else:
                    send_ctrl_v()
                    root.after(0, lambda: set_status("已粘贴（%.1f秒%s）" % (cost, tag), OK))
            except Exception as exc:
                msg = str(exc)
                root.after(0, lambda: set_status("粘贴失败: " + msg, REC))

        threading.Thread(target=paste_worker, daemon=True).start()

    # ---------------- 录音开关
    def pick_device():
        sel = dev_var.get()
        if sel == "系统默认" or not sel:
            return None
        try:
            return int(sel.split("  ")[0])
        except Exception:
            return None

    def on_pick_device(*_):
        cfg["device"] = pick_device()
        save_config(cfg)

    dev_box.bind("<<ComboboxSelected>>", on_pick_device)

    def toggle_record(event=None):
        if state["busy"]:
            return
        is_audio_mode = (state["mode"] == "audio")
        if (not is_audio_mode) and state["recognizer"].rec is None:
            set_status(state.get("stt_reason") or "模型还在加载…", WARN)
            return

        if not state["recording"]:
            close_capsule()
            stop_preview_playback(refresh_ui=True)
            try:
                sr = AUDIO_SAMPLE_RATE if is_audio_mode else SAMPLE_RATE
                rec = Recorder(pick_device(), sample_rate=sr)
                rec.start()
            except Exception as exc:
                set_status("打不开麦克风: " + str(exc), REC)
                return
            fg = user32.GetForegroundWindow()
            if fg and fg not in own_hwnds():
                state["target_hwnd"] = fg
                state["last_target"] = fg
            else:
                state["target_hwnd"] = state.get("last_target", 0)
            state["recorder"] = rec
            state["recording"] = True
            state["started_at"] = time.time()
            rec_btn.configure(text="■ 停止", bg=REC)
            draw_recording(0.0, "0")
            set_status("录音中…" + ("（音频模式）" if is_audio_mode else ""), REC)
            tick()
        else:
            state["recording"] = False
            rec = state["recorder"]
            rec_sr = rec.sample_rate if rec else SAMPLE_RATE
            samples = rec.stop() if rec else np.zeros(0, dtype=np.float32)
            state["recorder"] = None
            state["busy"] = True
            draw_busy()
            dur = len(samples) / float(rec_sr) if len(samples) else 0.0
            peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
            if dur < 0.35 or peak < 0.008:
                state["busy"] = False
                rec_btn.configure(text="● 录音", bg=mode_accent(), state="normal")
                draw_idle()
                set_status("没检测到声音", MUTED)
                return
            if is_audio_mode:
                rec_btn.configure(text="保存中…", bg=PANEL, state="disabled")
                set_status("正在生成录音文件…", WARN)
                do_save_audio(samples, rec_sr)
            else:
                rec_btn.configure(text="识别中…", bg=PANEL, state="disabled")
                set_status("识别中…", WARN)
                do_transcribe(samples, dur)

    def tick():
        if state["recording"]:
            el = time.time() - state["started_at"]
            if state["expanded"]:
                set_status("录音中 %02d:%04.1f" % (int(el // 60), el % 60), REC)
            else:
                rec = state.get("recorder")
                lv = min(1.0, (rec.level if rec else 0.0) * 6.5)
                draw_recording(lv, "%d" % int(el))
            root.after(75, tick)

    def on_copy(event=None):
        if state["mode"] == "audio":
            if state["recordings"]:
                _copy_audio_file(state["recordings"][0]["path"])
            else:
                set_status("暂无录音可复制", MUTED)
            return
        t = txt.get("1.0", "end").strip()
        if t:
            copy_to_clipboard(t)
            set_status("已复制", OK)

    def on_clear(event=None):
        txt.delete("1.0", "end")
        set_status("已清空", MUTED)

    # ---------------- 改键盘热键
    def change_hotkey():
        dlg = tk.Toplevel(root)
        dlg.title("设置键盘热键")
        dlg.geometry("340x130")
        dlg.configure(bg=BG)
        dlg.attributes("-topmost", True)
        dlg.grab_set()
        tk.Label(dlg, text="请直接按下组合键", bg=BG, fg=FG, font=("Microsoft YaHei UI", 11)).pack(pady=(14, 4))
        hint = tk.Label(dlg, text="例如 F10 / Ctrl+Alt+V", bg=BG, fg=MUTED, font=font_ui)
        hint.pack()
        captured = {"done": False}

        def on_key(event):
            if captured["done"]:
                return
            vk = keysym_to_vk(event.keysym)
            if vk is None:
                hint.configure(text="这个键不支持，换一个", fg=REC)
                return
            mods = 0
            if user32.GetAsyncKeyState(VK_CONTROL) & 0x8000:
                mods |= MOD_CONTROL
            if user32.GetAsyncKeyState(VK_MENU) & 0x8000:
                mods |= MOD_ALT
            if user32.GetAsyncKeyState(VK_SHIFT) & 0x8000:
                mods |= MOD_SHIFT
            if user32.GetAsyncKeyState(VK_LWIN) & 0x8000:
                mods |= MOD_WIN
            captured["done"] = True
            text = hotkey_text(mods, vk)
            cfg["hotkey"] = {"mods": mods, "vk": vk, "text": text}
            save_config(cfg)
            if cfg.get("trigger", {}).get("type") == "hotkey":
                keyhk.set_hotkey(mods, vk)
            root.after(100, lambda: set_status("键盘热键已改为 " + text, OK))
            dlg.destroy()

        dlg.bind("<KeyPress>", on_key)
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        dlg.focus_force()

    rec_btn.configure(command=toggle_record)
    copy_btn.configure(command=on_copy)
    clear_btn.configure(command=on_clear)
    hotword_btn.configure(command=open_hotwords)
    ai_cfg_btn.configure(command=open_ai_settings)
    collapse_btn.configure(command=collapse)
    hk_btn.configure(command=change_hotkey)
    root.bind("<Control-Return>", on_copy)

    # ---------------- 触发方式（启动时严格按配置只启用一种）
    mousehk = MouseSideButtonTrigger()
    keyhk = HotkeyManager()
    is_mouse_mode = (cfg.get("trigger", {}).get("type", "mouse") == "mouse")
    init_btn = int(cfg.get("trigger", {}).get("button", 1)) if is_mouse_mode else 0
    init_swallow = bool(cfg.get("swallow_side_button", True)) if is_mouse_mode else False
    mousehk.start(button=init_btn, swallow=init_swallow)
    if is_mouse_mode:
        keyhk.start(0, 0)
    else:
        keyhk.start(cfg["hotkey"]["mods"], cfg["hotkey"]["vk"])

    def apply_trigger(*_):
        sel = trig_var.get()
        if sel in ("鼠标侧键1", "鼠标侧键2"):
            button = 1 if sel == "鼠标侧键1" else 2
            cfg["trigger"] = {"type": "mouse", "button": button}
            mousehk.set_button(button, bool(cfg.get("swallow_side_button", True)))
            keyhk.set_hotkey(0, 0)
            set_status("触发方式：%s" % sel, OK)
        else:
            mousehk.set_button(0, False)
            cfg["trigger"] = {"type": "hotkey"}
            keyhk.set_hotkey(cfg["hotkey"]["mods"], cfg["hotkey"]["vk"])
            set_status("触发方式：键盘热键 %s" % cfg["hotkey"]["text"], OK)
        save_config(cfg)

    trig_box.bind("<<ComboboxSelected>>", apply_trigger)

    def poll_triggers():
        if mousehk.pressed.is_set():
            mousehk.pressed.clear()
            toggle_record()
        if keyhk.pressed.is_set():
            keyhk.pressed.clear()
            toggle_record()
        root.after(80, poll_triggers)

    poll_triggers()

    def check_mouse_hook():
        if cfg.get("trigger", {}).get("type") == "mouse" and not mousehk.ok:
            set_status("鼠标钩子没装上，改用键盘热键", REC)

    root.after(1500, check_mouse_hook)

    def quit_app():
        try:
            close_capsule()
            stop_preview_playback(refresh_ui=False)
            cfg["mode"] = state["mode"]
            cfg["device"] = pick_device()
            cfg["auto_copy"] = bool(auto_copy_var.get())
            cfg["auto_paste"] = bool(auto_paste_var.get())
            cfg["paste_method"] = "type" if type_mode_var.get() else "ctrl_v"
            cfg["append_mode"] = bool(append_var.get())
            cfg["remove_fillers"] = bool(filler_var.get())
            cfg["ai_polish"]["enabled"] = bool(ai_polish_var.get())
            cfg["audio_mode"]["auto_paste_file"] = bool(audio_auto_paste_var.get())
            cfg["audio_mode"]["compress_long_silence"] = bool(audio_compress_var.get())
            cfg["audio_mode"]["auto_copy_file"] = bool(audio_auto_copy_var.get())
            cfg["audio_mode"]["max_files"] = 20 if audio_limit_var.get() else 0
            cfg["orb_pos"] = [int(root.winfo_x()), int(root.winfo_y())] if not state["expanded"] else cfg.get("orb_pos")
            save_config(cfg)
        except Exception:
            pass
        try:
            root.destroy()
        finally:
            if ole_inited:
                try:
                    ole32.OleUninitialize()
                except Exception:
                    pass

    root.protocol("WM_DELETE_WINDOW", quit_app)
    root.bind("<Escape>", lambda e: (close_capsule(), collapse()))
    root.mainloop()


# ---------------------------------------------------------------- CLI
def transcribe_file(cfg, audio_path):
    if not HAS_SHERPA:
        raise RuntimeError("未安装 sherpa-onnx，无法使用离线转文字")
    model_dir, vad_model = resolve_model_paths(cfg)
    data, _ = decode_audio_file(audio_path, target_sr=SAMPLE_RATE)
    rec = Recognizer(
        model_dir,
        vad_model=vad_model,
        use_vad=bool(cfg.get("use_vad", True)),
        normalize_audio=bool(cfg.get("normalize_audio", True)),
    )
    rec.load()
    proc = TextProcessor(HOTWORDS_PATH)
    raw_text = rec.transcribe(data)
    return proc.clean_local(raw_text, remove_fillers=bool(cfg.get("remove_fillers", True)))


def main():
    global FFMPEG_OVERRIDE
    parser = argparse.ArgumentParser(prog=APP_NAME)
    parser.add_argument("--transcribe", help="识别指定音频文件（自测）")
    args = parser.parse_args()

    cfg = load_config()
    FFMPEG_OVERRIDE = (cfg.get("ffmpeg_path") or "").strip()

    if args.transcribe:
        print("TRANSCRIPT:", transcribe_file(cfg, args.transcribe))
        return

    mutex = acquire_single_instance()
    if mutex is None:
        return

    try:
        run_gui(cfg)
    except Exception:
        with open(os.path.join(APP_DIR, "error.log"), "a", encoding="utf-8") as f:
            f.write("\n" + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
            f.write(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
