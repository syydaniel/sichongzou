"""声音文件的几项测量：长度、峰值、起音、3 kHz 以上的能量占比、开头在哪、是一下还是一片。

起音的量法：在最响的那一点往前找，包络（希尔伯特包络，2 毫秒平滑）最后一次低于峰值 -40 dB 的位置算起点，
起点到峰值的毫秒数就是起音。往前最多找 1 秒，找不到（一直很响，比如雨声）记 1000，表示「没有明显的起音」。
升余弦 8 毫秒起音的合成音这样量出来约 6.4 毫秒，所以「太快」的提醒线定在 6 毫秒。

3 kHz 以上的占比：整条文件的功率谱（Welch，4096 点）里 3 kHz 以上的能量占全部的百分比。
柔和音效的上限参考 10%（纸张录音低通到 3 kHz 以后约 9%，听着不扎）。"""
import numpy as np

SR = 48000


def envelope(m, sr=SR, smooth_ms=2.0):
    from scipy.signal import hilbert
    k = max(1, int(sr * smooth_ms / 1000))
    return np.convolve(np.abs(hilbert(m)), np.ones(k) / k, 'same')


def attack_ms(m, sr=SR, floor_db=-40.0, search_s=1.0):
    """返回 (起音毫秒, 峰值所在秒)。m 是单声道。"""
    if len(m) < 16:
        return 0.0, 0.0
    pk_raw = int(np.argmax(np.abs(m)))
    a = max(0, pk_raw - int(search_s * sr)); b = min(len(m), pk_raw + int(0.05 * sr))
    e = envelope(m[a:b], sr)
    pk = int(np.argmax(e)); thr = e[pk] * 10 ** (floor_db / 20)
    below = np.where(e[:pk] < thr)[0]
    if not len(below):
        return 1000.0, (a + pk) / sr
    return 1000.0 * (pk - below[-1]) / sr, (a + pk) / sr


def hf_share(m, sr=SR, lo=3000.0):
    """lo Hz 以上的能量占比（%）。"""
    from scipy.signal import welch
    if len(m) < 256:
        return 0.0
    f, p = welch(m, sr, nperseg=min(4096, len(m)))
    return float(100 * p[f >= lo].sum() / (p.sum() + 1e-20))


def onset_s(m, sr=SR, rel_db=-30.0, frame_ms=5.0, over_floor_db=10.0):
    """声音「开头」的时刻（秒）：摆音效时用它把开头对到画面那一帧。
    门限取两者里高的那个：峰值 -30 dB；底噪（各帧电平的第 10 百分位）+10 dB。
    后一条是给带底子的录音用的：比如雷声录音里一直有雨，只按峰值算，开头会被雨提前触发。"""
    if not len(m):
        return 0.0
    k = max(1, int(sr * frame_ms / 1000)); n = len(m) // k
    if n == 0:
        return 0.0
    fr = np.sqrt((m[:n * k].reshape(n, k) ** 2).mean(1))
    floor = np.percentile(fr, 10)
    thr = max(fr.max() * 10 ** (rel_db / 20), floor * 10 ** (over_floor_db / 20))
    i = int(np.argmax(fr >= thr))
    return i * k / sr


def hit_times(m, sr=SR, rise_db=12.0, floor_rel_db=-35.0, min_gap=0.06, frame_ms=5.0):
    """一条录音里每一「下」的开头（秒）：5 毫秒帧的电平比前 50 毫秒的最低点高出 rise_db，
    而且不低于整条峰值 floor_rel_db。两下至少隔 min_gap 秒。切打字、脚步这类多下的录音用。"""
    k = max(1, int(sr * frame_ms / 1000)); n = len(m) // k
    if n < 4:
        return [0.0]
    fr = 20 * np.log10(np.sqrt((m[:n * k].reshape(n, k) ** 2).mean(1)) + 1e-9)
    top = fr.max(); out = []; w = max(1, int(0.05 * sr / k))
    for i in range(1, n):
        lo = fr[max(0, i - w):i].min()
        if fr[i] - lo >= rise_db and fr[i] >= top + floor_rel_db and fr[i] > fr[i - 1]:
            t = i * k / sr
            if not out or t - out[-1] >= min_gap:
                out.append(t)
    return out or [onset_s(m, sr)]


def count_hits(m, sr=SR):
    return len(hit_times(m[: int(60 * sr)], sr))


def peak_s(m, sr=SR):
    e = envelope(m, sr, 3.0)
    return int(np.argmax(e)) / sr


def syllable_onsets(a, sr, n):
    """一句话里 n 个字各自起来的时刻（秒，相对文件开头），和这句收住的时刻；给「对口型挑遍」用。返回（各字起点, 句尾）。
    第一个字：只看 120–1500 Hz（元音的能量；x、s 这类擦音在高频，嘴还没张开），取能量从底升到一半的时刻。
    后面的字：连读时整句的低频能量几乎是平的，但字和字之间的辅音（w、y 这类滑音，n、m、l，塞音）会让 1–4 kHz 掉下去一截，
    正好是嘴合上的那一下。在这个频段找最深的 n-1 个谷（突出至少 3 dB、彼此隔 120 毫秒以上），每个谷之后能量回升到一半的时刻算下一个字起来。
    句尾：120–1500 Hz 能量最后一次高于最响处 -30 dB 的时刻。谷不够 n-1 个时少返回几个，调用的人按「没量全」处理。"""
    from scipy.signal import butter, sosfiltfilt, find_peaks
    a = np.asarray(a, dtype=np.float64)
    a = a.mean(1) if a.ndim > 1 else a
    hop = int(0.005 * sr); w = int(0.03 * sr)

    def env(lo, hi):
        y = sosfiltfilt(butter(4, [lo, hi], btype='band', fs=sr, output='sos'), a)
        return 10 * np.log10(np.convolve(y ** 2, np.ones(w) / w, 'same')[::hop] + 1e-12)
    lo_e, hi_e = env(120.0, 1500.0), env(1000.0, 4000.0)
    top = lo_e.max(); v = np.where(lo_e > top - 25)[0]
    if not len(v):
        return [], None
    i0 = int(v[0]); i_end = int(np.where(lo_e > top - 30)[0][-1])
    pk0 = i0 + int(np.argmax(lo_e[i0:i0 + 40])); s0 = max(0, i0 - 20); base = lo_e[s0:i0 + 1].min()
    first = s0 + int(np.argmax(lo_e[s0:pk0 + 1] >= base + 0.5 * (lo_e[pk0] - base)))
    on = [round(first * hop / sr, 3)]
    a0, a1 = first + 20, i_end - 16                      # 离第一个字 100 毫秒、句尾 80 毫秒以内的不算
    if n > 1 and a1 - a0 > 10:
        pk, props = find_peaks(-hi_e[a0:a1], prominence=3, distance=24)
        dips = sorted(sorted(zip(pk + a0, props['prominences']), key=lambda x: -x[1])[:n - 1])
        for d, _ in dips:
            seg = hi_e[d:d + 40]; half = hi_e[d] + 0.5 * (seg.max() - hi_e[d])
            on.append(round(float(d + int(np.argmax(seg >= half))) * hop / sr, 3))
    return on, round(i_end * hop / sr, 3)


def measure(m, sr=SR):
    """一整条文件的测量，进索引用。"""
    dur = len(m) / sr
    pk = float(np.abs(m).max()) if len(m) else 0.0
    rms = float(np.sqrt(np.mean(m ** 2))) if len(m) else 0.0
    atk, at_pk = attack_ms(m, sr)
    crest = 20 * np.log10((pk + 1e-12) / (rms + 1e-12))
    hits = count_hits(m, sr)
    # 一下（单个音效）、多下（一条里录了好几下，比如打字、脚步）、一片（环境声、循环、持续的声音）
    if dur > 3 and (crest < 12 or (dur > 20 and hits / dur < 0.5)):
        kind = 'bed'
    elif hits <= 2 and dur <= 12:
        kind = 'oneshot'
    else:
        kind = 'multi'
    return dict(dur=round(dur, 3), peak_db=round(20 * np.log10(pk + 1e-12), 1), rms_db=round(20 * np.log10(rms + 1e-12), 1),
                crest_db=round(float(crest), 1), attack_ms=round(atk, 1), peak_at=round(at_pk, 3),
                hf3k_pct=round(hf_share(m, sr), 2), onset=round(onset_s(m, sr), 3), hits=hits, kind=kind)
