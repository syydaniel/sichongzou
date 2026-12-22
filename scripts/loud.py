"""响度测量（ITU-R BS.1770-4 / EBU R128），纯 numpy + scipy，不用每次都叫 ffmpeg。

  integrated(x)       整体响度 LUFS（400 毫秒块、75% 重叠、-70 绝对门限、-10 相对门限）
  momentary(x)        每 100 毫秒一个点的瞬时响度（400 毫秒窗）
  short_term(x)       每 100 毫秒一个点的短时响度（3 秒窗）
  momentary_max(x)    最大瞬时响度（短音效按它校准，不看峰值）
  true_peak(x)        真峰值 dBTP（4 倍过采样）；tp_curve 每个样本的真峰值，limiter_gain 限幅增益曲线
  gated_mean(x, mask) 只量 mask 为真的那些 100 毫秒点（比如「人声在说话的时候」）
x 是 (n,) 或 (n, 2) 的 48 kHz float。和 ffmpeg ebur128 对过：差 0.1 LU 以内。"""
import numpy as np

SR = 48000
HOP = 0.1


def _k(x, sr=SR):
    if sr != 48000:
        raise ValueError('loud.py 只处理 48 kHz（先重采样）')
    b1, a1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]
    b2, a2 = [1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]
    from scipy.signal import lfilter
    return lfilter(b2, a2, lfilter(b1, a1, x, axis=0), axis=0)


def _power(x):
    """K 加权以后每个样本各声道平方之和（立体声两声道权重都是 1）。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    z = _k(x)
    return (z ** 2).sum(1)


def _blocks(p, win_s, hop_s=HOP, sr=SR):
    w, h = int(win_s * sr), int(hop_s * sr)
    if len(p) < w:
        p = np.pad(p, (0, w - len(p)))
    c = np.concatenate([[0.0], np.cumsum(p)])
    starts = np.arange(0, len(p) - w + 1, h)
    return (c[starts + w] - c[starts]) / w


def lufs(ms):
    return -0.691 + 10 * np.log10(np.maximum(ms, 1e-20))


def momentary(x):
    return lufs(_blocks(_power(x), 0.4))


def short_term(x):
    return lufs(_blocks(_power(x), 3.0))


def momentary_max(x):
    x = np.asarray(x, dtype=np.float64)
    pad = ((0, int(0.6 * SR)),) + (((0, 0),) if x.ndim == 2 else ())
    return float(momentary(np.pad(x, pad)).max())


def _gate(ms):
    L = lufs(ms)
    ms = ms[L > -70]
    if not len(ms):
        return float('-inf')
    rel = lufs(ms.mean()) - 10
    ms = ms[lufs(ms) > rel]
    return float(lufs(ms.mean())) if len(ms) else float('-inf')


def blocks(x):
    """每个 momentary 点（400 毫秒窗、100 毫秒一步）的均方值：算一次，之后按需要挑点做门限平均（gate）。"""
    return _blocks(_power(x), 0.4)


def gate(ms):
    return _gate(np.asarray(ms))


def integrated(x):
    return _gate(_blocks(_power(x), 0.4))


def gated_mean(x, mask_hop):
    """mask_hop：每 100 毫秒一个布尔值（和 momentary 的点一一对应，长度不够的按 False）。
    只在这些点上做 BS.1770 的门限平均，返回 LUFS。用来量「说话时的配乐」这类。"""
    ms = _blocks(_power(x), 0.4)
    m = np.zeros(len(ms), bool); k = min(len(m), len(mask_hop)); m[:k] = np.asarray(mask_hop[:k], bool)
    if not m.any():
        return float('-inf')
    return _gate(ms[m])


def true_peak(x):
    return float(20 * np.log10(float(tp_curve(x).max()) + 1e-12))


def tp_curve(x, chunk_s=10.0, pad=64):
    """每个样本处 4 倍过采样以后的最大绝对值（分块算，长片子也不占太多内存）。"""
    from scipy.signal import resample_poly
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x); step = int(chunk_s * SR); out = np.empty(n, np.float32)
    for s in range(0, n, step):
        a = max(0, s - pad); b = min(n, s + step + pad)
        y = np.abs(resample_poly(np.asarray(x[a:b], np.float64), 4, 1, axis=0)).max(1)
        y = y[: (b - a) * 4].reshape(-1, 4).max(1)
        out[s:min(n, s + step)] = y[s - a: s - a + min(step, n - s)]
    return out


def limiter_gain(x, ceil_db, look_ms=5.0, rel_ms=120.0):
    """真峰值限幅的增益曲线（每个样本一个 0–1 的数）：提前 look_ms 压下去、rel_ms 放回来。不用压时返回 None。"""
    import math
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    need = np.minimum(1.0, 10 ** (ceil_db / 20) / np.maximum(tp_curve(x), 1e-9))
    if need.min() >= 1.0:
        return None
    L = max(2, int(look_ms * SR / 1000)); B = 48
    g = uniform_filter1d(minimum_filter1d(need, size=2 * L + 1), size=L)
    nb = int(math.ceil(len(g) / B)); gb = np.pad(g, (0, nb * B - len(g)), constant_values=1.0).reshape(nb, B).min(1)
    a = math.exp(-1 / rel_ms); out = np.empty(nb); s = 1.0
    for i, v in enumerate(gb):
        s = min(1 - (1 - s) * a, v); out[i] = s
    gs = np.interp(np.arange(len(g)), (np.arange(nb) + 0.5) * B, out)
    return np.minimum(gs, g).astype(np.float32)


def hop_times(n_points):
    """momentary / short_term 第 i 个点对应的窗口中心时间（秒）。"""
    return np.arange(n_points) * HOP + 0.2
