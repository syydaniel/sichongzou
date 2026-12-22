"""效果处理：把拿到的声音改成「这个房间里的样子」。四层都会用到。

  vary(x, cents)           变调加变速（重采样，两者一起变；±30 音分以内听不出处理）
  pan(x, p)                左右位置，-1 最左、0 正中、1 最右（等功率）
  lowpass / highpass       巴特沃斯滤波
  glass(x)                 隔着玻璃：高频被挡住（低通）、整体小一点
  distance(x, d)           距离：越远越小（1/距离）、越闷（随时间变化的低通）；d 可以是常数，也可以是 [[秒, 米], …]
  room_ir(size)            房间的冲激响应（按房间尺寸和吸声算混响时间，早期反射 + 指数衰减的尾巴，高频衰减得更快）
  reverb(x, ir, wet)       卷积混响（scipy.signal.fftconvolve）
  fade(x, fin, fout)       淡入淡出（秒）
全部是 48 kHz 立体声 (n, 2) 的 numpy 数组进、出。"""
import numpy as np

SR = 48000
C_SOUND = 343.0


def st(x):
    x = np.asarray(x, dtype=np.float64)
    return np.stack([x, x], 1) if x.ndim == 1 else (np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2])


def vary(x, cents):
    """重采样：cents 为正时音高变高、长度变短。"""
    if abs(cents) < 0.5:
        return x
    from scipy.signal import resample_poly
    f = 2 ** (cents / 1200)
    up = 1000; down = int(round(1000 * f))
    return resample_poly(x, up, down, axis=0)


def pan(x, p):
    x = st(x)
    p = float(np.clip(p, -1, 1))
    m = x.mean(1)
    side = (x[:, 0] - x[:, 1]) / 2
    l, r = np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)
    return np.stack([m * l * np.sqrt(2) + side, m * r * np.sqrt(2) - side], 1)


def _sos(kind, hz, order):
    from scipy.signal import butter
    return butter(order, np.clip(hz, 20, SR / 2 - 100), kind, fs=SR, output='sos')


def lowpass(x, hz, order=4):
    from scipy.signal import sosfilt
    return sosfilt(_sos('lowpass', hz, order), x, axis=0)


def highpass(x, hz, order=2):
    from scipy.signal import sosfilt
    return sosfilt(_sos('highpass', hz, order), x, axis=0)


def glass(x, cutoff=1800.0, loss_db=-5.0):
    """隔着单层玻璃：2 kHz 以上被挡掉大半，整体小 5 dB 左右。双层玻璃把 cutoff 降到 900 左右、loss_db 到 -12。"""
    y = lowpass(x, cutoff, 4)
    y = y + 0.08 * lowpass(highpass(x, cutoff, 2), cutoff * 2.2, 2)   # 留一点点高频，玻璃不是砖墙
    return y * 10 ** (loss_db / 20)


def dist_cutoff(m):
    """距离 → 低通截止频率：1 米 16 kHz，10 米 6 kHz，100 米 1.6 kHz，1000 米 600 Hz（对数插值）。"""
    m = np.clip(np.asarray(m, dtype=np.float64), 0.3, 3000)
    return np.interp(np.log10(m), [-0.5, 0, 1, 2, 3, 3.5], [18000, 16000, 6000, 1600, 600, 450])


def tvlp(x, fc, block=256):
    """随时间变化的一阶低通：每 block 个样本换一次系数，状态接着往下传（比逐样本循环快几百倍）。"""
    from scipy.signal import lfilter
    x = st(x); y = np.zeros_like(x); zi = np.zeros((1, 2))
    fc = np.broadcast_to(np.asarray(fc, dtype=np.float64), (len(x),))
    for s in range(0, len(x), block):
        e = min(len(x), s + block); a = np.exp(-2 * np.pi * fc[s:e].mean() / SR)
        y[s:e], zi = lfilter([1 - a], [1, -a], x[s:e], axis=0, zi=zi)
    return y


def distance(x, d, ref_m=1.0, t0=0.0, max_gain_db=6.0):
    """d：常数（米），或 [[秒, 米], …]（秒是相对这段声音开头 t0 的时间）。音量按 ref_m/距离，最多抬 max_gain_db；高频按 dist_cutoff。
    两次低通（一阶串两次）让远处更闷。"""
    x = st(x); n = len(x)
    if np.isscalar(d):
        dd = np.full(n, float(d))
    else:
        k = np.asarray(d, dtype=np.float64); t = np.arange(n) / SR + t0
        dd = np.interp(t, k[:, 0], k[:, 1])
    g = np.minimum(ref_m / np.maximum(dd, 0.05), 10 ** (max_gain_db / 20))
    fc = dist_cutoff(dd)
    return tvlp(tvlp(x * g[:, None], fc), fc)


ROOMS = {
    # 名字: (长, 宽, 高（米）, 平均吸声系数)
    'small': (3.5, 4.0, 2.7, 0.30),      # 有家具、窗帘、地毯的小书房
    'bare': (3.5, 4.0, 2.7, 0.08),       # 同样大小的空房间（瓷砖、白墙）
    'hall': (30.0, 20.0, 12.0, 0.10),    # 空旷的大厅
    'stairwell': (3.0, 6.0, 15.0, 0.05),
}


def rt60(L, W, H, alpha):
    """赛宾公式：RT60 = 0.161·V / (S·α)。"""
    V = L * W * H; S = 2 * (L * W + L * H + W * H)
    return 0.161 * V / (S * alpha)


def room_ir(size='small', seed=1, rt=None):
    """返回 (立体声冲激响应, RT60 秒)。size 可以是 ROOMS 的名字，也可以是 [长, 宽, 高, 吸声]。"""
    L, W, H, al = ROOMS[size] if isinstance(size, str) else size
    T = float(rt or rt60(L, W, H, al))
    rng = np.random.default_rng(seed)
    n = int(min(8.0, T * 1.6 + 0.1) * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    # 早期反射：六面墙的一阶镜像（声源和听者都在房间中间附近）
    for k, dim in enumerate((L, L, W, W, H, H)):
        dly = (dim * (0.55 + 0.1 * (k % 2))) / C_SOUND
        i = int(dly * SR)
        if i < n:
            g = (1 - al) * 0.7 / (1 + dly * C_SOUND)
            ir[i, k % 2] += g; ir[min(n - 1, i + int(0.0007 * SR)), 1 - k % 2] += g * 0.8
    # 晚期混响：去相关的噪声 × 指数衰减；分三段频带，高频衰减更快（空气和墙面吸掉高频）
    pre = 2 * min(L, W, H) / C_SOUND
    tail = np.zeros((n, 2))
    for lo, hi, k_rt in ((20, 500, 1.15), (500, 4000, 1.0), (4000, 20000, 0.55)):
        nz = rng.standard_normal((n, 2))
        from scipy.signal import butter, sosfilt
        band = sosfilt(butter(2, [lo, min(hi, SR / 2 - 100)], 'bandpass', fs=SR, output='sos'), nz, axis=0)
        tail += band * np.exp(-6.91 * np.clip(t - pre, 0, None) / (T * k_rt))[:, None]
    ramp = np.clip((t - pre) / 0.02, 0, 1)[:, None]
    tail *= ramp
    tail *= np.sqrt((ir ** 2).sum() * 3 + 1e-9) / np.sqrt((tail ** 2).sum() + 1e-12)
    ir += tail
    ir /= np.sqrt((ir ** 2).sum(0).mean()) + 1e-12
    return ir, T


def reverb(x, ir, wet=0.25, dry=1.0):
    """卷积混响。wet / dry 是线性增益；输出比输入长出 IR 的长度。"""
    from scipy.signal import fftconvolve
    x = st(x)
    w = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in range(2)], 1)
    out = w * wet
    out[:len(x)] += x * dry
    return out


def fade(x, fin=0.0, fout=0.0):
    x = st(x).copy(); n = len(x)
    a = min(n, int(fin * SR)); b = min(n, int(fout * SR))
    if a:
        x[:a] *= (np.sin(np.linspace(0, np.pi / 2, a)) ** 2)[:, None]
    if b:
        x[n - b:] *= (np.cos(np.linspace(0, np.pi / 2, b)) ** 2)[:, None]
    return x


def apply_chain(x, spec, t0=0.0):
    """按字典做一串处理：{"highpass": 80, "lowpass": 6000, "glass": true 或 {cutoff, loss_db}, "distance": 3 或 [[秒, 米]],
    "room": "small" 或 {"size": …, "wet": 0.2}, "pan": 0.3}。顺序固定：滤波 → 玻璃 → 距离 → 房间 → 左右。"""
    if not spec:
        return st(x)
    y = st(x)
    if spec.get('highpass'):
        y = highpass(y, spec['highpass'])
    if spec.get('lowpass'):
        y = lowpass(y, spec['lowpass'])
    g = spec.get('glass')
    if g:
        y = glass(y, **(g if isinstance(g, dict) else {}))
    if spec.get('distance') is not None:
        y = distance(y, spec['distance'], ref_m=spec.get('ref_m', 1.0), t0=t0)
    r = spec.get('room')
    if r:
        r = {'size': r} if isinstance(r, (str, list)) else r
        ir, _ = room_ir(r.get('size', 'small'), seed=r.get('seed', 1))
        n = len(y); y = reverb(y, ir, wet=r.get('wet', 0.2), dry=r.get('dry', 1.0))
        if not r.get('keep_tail', True):
            y = y[:n]
    if spec.get('pan') is not None:
        y = pan(y, spec['pan'])
    return y
