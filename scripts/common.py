"""四重奏各脚本共用的小工具：读配置、读写音频、时间换算、打印。

只依赖标准库（tomllib 要 Python 3.11 以上）；numpy、soundfile 在用到的函数里才导入，
这样 sq.py 用系统自带的 python3 也能读配置、选解释器。"""
import sys
if sys.version_info < (3, 11):
    sys.exit(f'四重奏需要 Python 3.11 以上，现在用的是 {sys.version_info[0]}.{sys.version_info[1]}（{sys.executable}）。\n'
             '装一个新的再跑，比如在技能目录里 uv venv --python 3.12 .venv，然后用 .venv/bin/python scripts/sq.py doctor。')
import json, os, subprocess, tomllib
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
SR = 48000
AUDIO_EXT = ('.wav', '.aif', '.aiff', '.flac', '.mp3', '.m4a', '.ogg', '.caf', '.opus')

_CFG = None


def expand(p):
    """'~/x' → 绝对路径；空字符串原样返回。"""
    return str(Path(os.path.expanduser(str(p)))) if p else p


def config_path():
    for c in (os.environ.get('SICHONGZOU_CONFIG'), SKILL / 'config.toml'):
        if c and Path(c).exists():
            return Path(c)
    return SKILL / 'config.example.toml'


def cfg():
    """读配置。顺序：环境变量 SICHONGZOU_CONFIG 指的文件 → 技能目录的 config.toml → config.example.toml。"""
    global _CFG
    if _CFG is None:
        p = config_path()
        with open(p, 'rb') as f:
            _CFG = tomllib.load(f)
        _CFG['_path'] = str(p)
        if p.name == 'config.example.toml':
            print('提示：还没有 config.toml，先用 config.example.toml 的默认值（复制一份再改路径）。', file=sys.stderr)
    return _CFG


def section(name):
    return cfg().get(name, {})


def libraries():
    """配置里的本机音效库：[{name, path, license, license_note, credit, db, ...}]，路径已展开。"""
    out = []
    for L in cfg().get('library', []):
        L = dict(L); L['path'] = expand(L['path'])
        out.append(L)
    return out


def resolve(p, base=None):
    """声音文件的路径。可以写 'lib:库名/库里的相对路径'（换电脑只改配置，不改事件表）、'~/…'、绝对路径，
    或相对事件表所在目录（base）的路径。"""
    s = str(p)
    if s.startswith('lib:'):
        name, _, rest = s[4:].partition('/')
        for L in libraries():
            if L['name'] == name:
                return str(Path(L['path']) / rest)
        raise SystemExit(f'配置里没有叫 {name} 的本机库：{s}')
    q = Path(os.path.expanduser(s))
    if not q.is_absolute() and base is not None:
        q = Path(base) / q
    return str(q)


def index_dir():
    d = Path(expand(section('paths').get('index_dir', '~/.cache/sichongzou')))
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------- 模型：本机有就离线，没有才下载 ----------
# 第一次要下多大：2026-12 在作者电脑上量的。换成别的模型就只报名字，不写大小
SIZES = {'laion/larger_clap_general': '约 750 MB', 'appautomaton/openmoss-sound-effect-mlx': '约 4.4 GB',
         'appautomaton/openmoss-audio-tokenizer-mlx': '约 1.9 GB', 'acestep-v15-xl-sft': '约 19 GB', 'acestep-5Hz-lm-4B': '约 8 GB',
         'acestep-v15-turbo': '约 4.5 GB', 'acestep-5Hz-lm-1.7B': '约 3.5 GB', 'Qwen3-Embedding-0.6B': '约 1 GB', 'vae': '约 0.3 GB'}


def has_weights(d):
    """目录里有没有下完整的权重。分成几块的，index.json 里列的每一块都要在，下到一半断掉的不算。"""
    d = Path(d); ix = [p for p in d.rglob('*.index.json') if p.exists()]
    if ix:
        return any(all((p.parent / f).exists() for f in set(load_json(p).get('weight_map', {}).values())) for p in ix)
    return any(p.suffix in ('.safetensors', '.bin', '.npz') and p.exists() for p in d.rglob('*'))


def hf_cached(repo):
    """Hugging Face 的模型本机有没有（写的是本地目录就看那个目录）。"""
    if Path(expand(repo)).is_dir():
        return True
    hub = os.environ.get('HF_HUB_CACHE') or os.path.join(os.environ.get('HF_HOME') or '~/.cache/huggingface', 'hub')
    return bool(repo) and has_weights(Path(expand(hub)) / ('models--' + repo.replace('/', '--')) / 'snapshots')


def offline_or_download(missing):
    """missing 是本机还没有的模型。一个都不缺就离线跑，免得每次联网问一遍；缺了才放行下载，先说清要下什么。
    要在导入 transformers、huggingface_hub 之前调用：它们一导入就把离线开关定下来了。"""
    if not missing:
        os.environ.setdefault('HF_HUB_OFFLINE', '1'); return
    what = '、'.join(m + (f'（{SIZES[m]}）' if m in SIZES else '') for m in missing)
    if os.environ.get('HF_HUB_OFFLINE', '').lower() in ('1', 'true', 'yes', 'on'):
        sys.exit(f'本机还没有 {what}，可是设了 HF_HUB_OFFLINE，下载不了。去掉这个环境变量再跑一次。')
    print(f'本机还没有 {what}，现在开始下载。只有第一次要下，下完就能离线用。\n'
          '连不上 huggingface.co 的话，先停下来，设好 HF_ENDPOINT=https://hf-mirror.com（国内镜像）再跑。', flush=True)


# ---------- 音频读写 ----------
def ffmpeg(*a, check=True):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', *map(str, a)], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f'ffmpeg 出错：{" ".join(map(str, a))[:200]}\n{r.stderr[-800:]}')
    return r


def probe_duration(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def read_audio(path, sr=SR, mono=False, ss=None, t=None):
    """用 ffmpeg 解码成 float32：mono=True 返回一维，否则 (n, 2)。ss / t 只读其中一段（秒）。"""
    import numpy as np
    cut = (['-ss', f'{ss:.4f}'] if ss is not None else []) + (['-t', f'{t:.4f}'] if t is not None else [])
    ch = 1 if mono else 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', *cut, '-i', str(path), '-vn', '-ac', str(ch), '-ar', str(sr),
                          '-f', 'f32le', '-'], capture_output=True).stdout
    a = np.frombuffer(raw, np.float32).astype(np.float64)
    return a if mono else a.reshape(-1, 2)


def write_wav(path, a, sr=SR, subtype='PCM_24'):
    """写 wav（默认 24 bit）。目标是软链接时先删链接，免得写穿到链接指向的文件。"""
    import numpy as np, soundfile as sf
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    sf.write(str(path), np.asarray(a, dtype=np.float32), sr, subtype=subtype)
    return path


def to_stereo(a):
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    return np.stack([a, a], 1) if a.ndim == 1 else (np.repeat(a, 2, 1) if a.shape[1] == 1 else a[:, :2])


def db(x):
    import math
    return 20 * math.log10(max(float(x), 1e-12))


def undb(d):
    return 10 ** (d / 20)


# ---------- 时间 ----------
def mmss(t):
    t = max(0.0, float(t))
    return '%d:%05.2f' % (t // 60, t % 60)


def load_json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def _plain(o):
    """numpy 的数和数组（比较结果常是 numpy.bool_）转成普通 Python 值，json 才写得出来。"""
    if hasattr(o, 'item') and getattr(o, 'ndim', 1) == 0:
        return o.item()
    if hasattr(o, 'tolist'):
        return o.tolist()
    raise TypeError(f'{type(o).__name__} 写不进 json')


def save_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_plain), encoding='utf-8')
    return p


def rel(p, base=None):
    """打印用的短路径。"""
    try:
        return str(Path(p).resolve().relative_to(Path(base or os.getcwd()).resolve()))
    except ValueError:
        return str(p).replace(str(Path.home()), '~')


def font_prop():
    from matplotlib import font_manager
    cands = [section('search').get('font', ''), '/Library/Fonts/Arial Unicode.ttf', '/System/Library/Fonts/Hiragino Sans GB.ttc',
             '/System/Library/Fonts/STHeiti Medium.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    for c in cands:
        if c and Path(c).exists():
            font_manager.fontManager.addfont(c)
            return font_manager.FontProperties(fname=c)
    return None
