"""去掉 ACE-Step 解码器留下的「哨音」：2.5 到 18 kHz 里几条一直不变的细线（配乐听着刺耳，根子之一就在这里）。
（整理自剧组技能 juzu 的 sound/despur.py，同一作者。）
做法：整段铺底做一次 STFT，每个频点取全曲 20% 分位的「底」，比左右 ±240 Hz 的中位数高出 6 dB 以上的尖峰当作哨音，
在这几个频点上做固定的陷波（最多压 24 dB，两边各带两格渐变）。只动这些细线，音乐本身的高频跟着旋律走，不受影响。
  sq.py despur in.wav out.wav [--png 去线前后.png]     单独跑；gen_music.py 生成以后会自动先过这一步"""
import sys
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

NF, HOPS = 4096, 1024
LO, HI, THR, CAP = 2500, 18000, 6.0, 24.0


def stft(x):
    w = np.hanning(NF)
    pad = np.pad(x, (NF, NF))
    n = 1 + (len(pad) - NF) // HOPS
    idx = (np.arange(n) * HOPS)[:, None] + np.arange(NF)[None]
    return np.fft.rfft(pad[idx] * w, axis=1), len(x)


def istft(Z, L):
    w = np.hanning(NF)
    fr = np.fft.irfft(Z, NF, axis=1) * w
    n = Z.shape[0]; out = np.zeros((n - 1) * HOPS + NF); wsum = np.zeros_like(out)
    for i in range(n):
        out[i * HOPS:i * HOPS + NF] += fr[i]; wsum[i * HOPS:i * HOPS + NF] += w ** 2
    out /= np.maximum(wsum, 1e-8)
    return out[NF:NF + L]


def mask_for(x, sr):
    fr = np.fft.rfftfreq(NF, 1 / sr)
    P = sum(np.abs(stft(x[:, c])[0]) ** 2 for c in range(x.shape[1])) / x.shape[1]
    L = 10 * np.log10(P + 1e-12)
    floor = np.percentile(L, 20, axis=0)                 # 每个频点在整首里的「底」（第 20 百分位）
    ex = floor - median_filter(floor, 41)               # 比左右 ±240 Hz 的中位数高出多少
    g = np.zeros_like(ex)
    band = (fr > LO) & (fr < HI)
    pk, _ = find_peaks(np.where(band, ex, 0), height=THR, distance=2)
    for i in pk:
        cut = min(CAP, ex[i] - 2.0)
        for j, k in ((i, 1.0), (i - 1, 0.7), (i + 1, 0.7), (i - 2, 0.3), (i + 2, 0.3)):
            g[j] = min(g[j], -cut * k)
    return 10 ** (g / 20), fr, pk, ex


def despur(src, dst, png=None):
    """读 src，去哨音，写 32 位浮点到 dst；返回 (去掉几条, 最强几条的说明)。png：画一张去线前后的频谱对比。"""
    x, sr = sf.read(str(src), always_2d=True, dtype='float64')
    m, fr, pk, ex = mask_for(x, sr)
    y = np.stack([istft(stft(x[:, c])[0] * m[None], len(x)) for c in range(x.shape[1])], 1)
    sf.write(str(dst), y.astype(np.float32), sr, subtype='FLOAT')
    top = ', '.join(f'{fr[i] / 1000:.2f}k -{min(CAP, ex[i] - 2):.0f}dB' for i in sorted(pk, key=lambda i: -ex[i])[:4])
    if png:
        plot(x, y, sr, fr[pk], png)
    return len(pk), top


def plot(x, y, sr, lines_hz, png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    fig.patch.set_facecolor('#111418')
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent)); from common import font_prop
    fp = font_prop()
    for a, z, name in ((ax[0], x, '去线前'), (ax[1], y, f'去线后（去掉 {len(lines_hz)} 条一直不变的细线）')):
        a.set_facecolor('#181c22'); a.tick_params(colors='#7d8590', labelsize=8)
        with np.errstate(divide='ignore'):
            a.specgram(z.mean(1), NFFT=4096, Fs=sr, noverlap=3072, cmap='magma', vmin=-140, vmax=-40)
        a.set_ylim(2000, 18000); a.set_title(name, color='#e6edf3', fontsize=11, fontproperties=fp); a.set_xlabel('秒', color='#7d8590', fontproperties=fp)
    for h in lines_hz:
        ax[0].axhline(h, color='#4C8DFF', lw=0.5, alpha=0.6)
    fig.tight_layout(); fig.savefig(png, dpi=110, facecolor=fig.get_facecolor()); plt.close(fig)


if __name__ == '__main__':
    a = sys.argv[1:]
    png = a[a.index('--png') + 1] if '--png' in a else None
    pos = [v for i, v in enumerate(a) if not v.startswith('--') and (i == 0 or a[i - 1] != '--png')]
    n, top = despur(pos[0], pos[1], png); print(f'去掉 {n} 条哨音；最强：{top}' + (f'；对比图 {png}' if png else ''))
