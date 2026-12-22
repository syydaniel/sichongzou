"""混音和体检：四层按规则定电平、互相让路，出四条分轨、成片声音、体检报告和来源授权表。

  sq.py mix 事件表.json [--sound sound/] [--preview 180] [--pin] [--no-fix]

读进来的东西：
  人声  事件表 vo 每句的 file（默认 <sound>/vo/<id>.wav），从 from 那一秒开始放；不拉伸，长了就往后占
  配乐  事件表 music.sections 每段的 file 和 in（秒；写 "tail" 就用这首的最后一段，让曲子的结尾落在这段的结尾）
  音效  <sound>/work/sfx.wav、<sound>/work/sfx_key.wav、<sound>/sfx_placed.json（sq.py place 出的）
  环境  <sound>/work/amb.wav、<sound>/amb_segments.json（sq.py amb 出的）

规则（数都在 config 的 [mix]；事件表里写 "mix": {…} 只改这一期；细节见 reference/四层规则.md）：
  人声  低切 70 Hz、2.8 kHz +2 dB、2.5:1 轻压，每句的有声部分统一到 voice_level；
        再用快速限幅把每句的真峰值压到「这句的响度 + vo_peak_over_lufs（15 dB）」以内（爆破音）。其他层都拿它比。
  配乐  统一管结果：说话时比人声低 music_under_voice_lu（15 LU，允许 13–18；explain 段 18）；
        一段里没人说话时比人声基准低 music_alone_lu（8 LU）。侧链只小幅让路（duck_db 2 dB，起音 20 ms、释放 900 ms），
        所以停顿时回升不超过 2 dB。每 30 秒一个窗口复查，超出范围的窗口自动重压或抬起（--no-fix 只报告）。
  音效  摆放时已经按「比人声低 10 LU」校过，这里只体检：数量、密度、最扎耳的几个、合并、对齐。
  环境  比同一时段的配乐低 amb_under_music_lu（7 LU）；那一段没有配乐就按「配乐本该在的电平」算。
        两句话之间空当超过 amb_gap_s（1.5 秒）抬 amb_gap_lift_db（2.5 dB）。电平变化的地方尽量落在剪辑点上。
  合在一起  整片 target_lufs（-16），真峰值不超过 max_true_peak（-1.5 dBTP）：同一条增益曲线乘到四条分轨上，
        所以四条分轨加起来就是 mix.wav。最后用「手机外放」（单声道、350 Hz–7 kHz）量人声比其余三层高多少。

输出：
  <sound>/stems/vo.wav music.wav sfx.wav amb.wav   四条分轨，48 kHz、24 bit、和整片一样长
  <sound>/mix.wav、<sound>/体检报告.md、<sound>/体检.json、<sound>/来源与授权.csv、<sound>/鸣谢.txt（有要署名的才写）
  <sound>/work/phone.wav（手机外放模拟）、<sound>/work/电平.json（每段用的增益，--pin 时沿用，只改一段时其他段钉住不动）
  <sound>/work/推子.json（每层每帧的增益和响度，做调音台画面用）
  --preview 180：另出 <sound>/mix_前180秒.wav（第三个试听点：前三分钟样片）"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, section, read_audio, write_wav, save_json, mmss, rel, probe_duration, resolve  # noqa: E402
import events as EV, features, fx, loud  # noqa: E402
from ledger import Book, merge_csv  # noqa: E402

BLK = 48                                          # 1 毫秒一块
LAYERS = ('vo', 'music', 'sfx', 'amb')
CN = dict(vo='人声', music='配乐', sfx='音效', amb='环境声')


# ---------- 小工具 ----------
def path_of(p, base):
    return Path(resolve(p, base))


def fit(x, n):
    x = np.asarray(x, np.float32)
    return x[:n] if len(x) >= n else np.pad(x, ((0, n - len(x)), (0, 0)))


def place(dst, x, t):
    i = int(round(t * SR)); s = max(0, i); e = min(len(dst), i + len(x))
    if e > s:
        dst[s:e] += x[s - i:e - i]
    return s, e


def peaking(x, f0, gain_db, q=1.0):
    from scipy.signal import lfilter
    A = 10 ** (gain_db / 40); w = 2 * math.pi * f0 / SR; al = math.sin(w) / (2 * q)
    b = np.array([1 + al * A, -2 * math.cos(w), 1 - al * A]); a = np.array([1 + al / A, -2 * math.cos(w), 1 - al / A])
    return lfilter(b / a[0], a / a[0], x, axis=0)


def block_db(x):
    """每 1 毫秒一个 RMS（dBFS，两个声道取大的）。"""
    m = np.abs(x).max(1) if x.ndim == 2 else np.abs(x)
    n = int(math.ceil(len(m) / BLK)); m = np.pad(m, (0, n * BLK - len(m))).astype(np.float64)
    return 20 * np.log10(np.sqrt((m.reshape(n, BLK) ** 2).mean(1)) + 1e-9)


def follow(v, att_ms, rel_ms):
    """一阶跟随（单位是块，也就是毫秒）：往上走用 att，往下走用 rel。"""
    aA = math.exp(-1 / max(att_ms, 1e-3)); aR = math.exp(-1 / max(rel_ms, 1e-3))
    out = np.empty(len(v)); e = float(v[0]) if len(v) else 0.0
    for i, x in enumerate(v):
        e = aA * e + (1 - aA) * x if x > e else aR * e + (1 - aR) * x
        out[i] = e
    return out


def to_samples(g_blk, n):
    return np.interp(np.arange(n), (np.arange(len(g_blk)) + 0.5) * BLK, g_blk).astype(np.float32)


def blk_times(nb):
    return (np.arange(nb) + 0.5) * BLK / SR


def compress(x, thr_db, ratio=2.5, att=10, rel_=120):
    env = follow(block_db(x), att, rel_)
    gr = np.where(env > thr_db, (env - thr_db) * (1 - 1 / ratio), 0.0)
    return x * to_samples(10 ** (-gr / 20), len(x))[:, None]


def hop_mask(t0, n, spans, pad=0.0):
    """一段从片子 t0 秒开始、n 个样本的数组：它的每个 momentary 点（400 毫秒窗、100 毫秒一步）是不是在说话。"""
    w, h = int(0.4 * SR), int(loud.HOP * SR)
    k = (max(n, w) - w) // h + 1
    c = t0 + loud.hop_times(k); m = np.zeros(k, bool)
    for s in spans:
        m |= (c >= s[0] - pad) & (c <= s[1] + pad)
    return m


def seg(x, a, b):
    return x[max(0, int(round(a * SR))): max(0, int(round(b * SR)))]


def rms_db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-12)) if len(x) else -120.0


def phone(x):
    """手机外放：单声道，350 Hz 以下和 7 kHz 以上基本没有，2.5 kHz 附近略突出。"""
    m = np.asarray(x, np.float64).mean(1)
    return peaking(fx.lowpass(fx.highpass(m, 350, 4), 7000, 4), 2500, 3.0, 0.8)


def mark(ok):
    return '✅' if ok else '⚠️'


# ---------- 各层 ----------
def build_vo(E, M, base, sound, N, book):
    level = float(M['voice_level']); vo = np.zeros((N, 2), np.float32); spans, log, missing = [], [], []
    for L in E.get('vo', []):
        p = path_of(L['file'], base) if L.get('file') else sound / 'vo' / f"{L['id']}.wav"
        if not p.exists():
            missing.append(L['id']); continue
        x = read_audio(str(p), SR).astype(np.float64)
        chain = M.get('vo_chain', True) and L.get('process', True)
        if chain:
            x = peaking(fx.highpass(x, 70, 2), 2800, 2.0, 1.0)
            x = x * 10 ** ((level - loud.integrated(x)) / 20)
            x = compress(x, level + 2, 2.5, 10, 120)
        I = loud.integrated(x); x = x * 10 ** ((level - I) / 20)
        # 峰值控制：克隆配音的爆破音常比这句自己的响度高 18–22 dB，整片推到 -16 时总限幅就得压很多。
        # 快速限幅（2 ms 提前、60 ms 放回）把真峰值压到「这句的积分响度 + vo_peak_over_lufs」以内，再把响度拉回去。
        pk_over = float(M.get('vo_peak_over_lufs', 15.0) or 0); pk0 = loud.true_peak(x) - level; pressed = 0.0
        if chain and pk_over > 0 and pk0 > pk_over:
            for _ in range(3):
                lg = loud.limiter_gain(x, loud.integrated(x) + pk_over, look_ms=2.0, rel_ms=60.0)
                if lg is None:
                    break
                pressed = max(pressed, -20 * np.log10(float(lg.min()) + 1e-12))
                x = x * lg[:, None]; x = x * 10 ** ((level - loud.integrated(x)) / 20)
        pk1 = loud.true_peak(x) - level
        x = x.astype(np.float32)
        t0 = float(L['from']) if 'from' in L else (float(L['frame']) - E.get('frame_start', 1)) / E['fps']
        place(vo, x, t0)
        act = np.where(block_db(x) > level - 27)[0]
        a0 = t0 + (act[0] * BLK / SR if len(act) else 0); a1 = t0 + ((act[-1] + 1) * BLK / SR if len(act) else len(x) / SR)
        spans.append((a0, a1, bool(L.get('key')), L['id']))
        over = a1 - float(L['to']) if 'to' in L else 0.0
        log.append(dict(id=L['id'], file=rel(p), at=round(t0, 3), speech=[round(a0, 3), round(a1, 3)], dur=round(a1 - a0, 2),
                        slot=round(float(L['to']) - t0, 2) if 'to' in L else None, over_s=round(over, 2), key=bool(L.get('key')),
                        text=L.get('text', ''), peak_over=[round(pk0, 1), round(pk1, 1)], peak_pressed_db=round(pressed, 1)))
        book.add(p, t0, note=L.get('text', '')[:40])
    spans.sort()
    return vo, spans, log, missing


def duck_curve(vo, key, M, N):
    """侧链：人声（和关键音效）响的时候，配乐最多让 duck_db。返回每块的 dB。"""
    from scipy.ndimage import maximum_filter1d
    level = float(M['voice_level'])
    on = block_db(vo) > level - 25
    if key is not None:
        on |= block_db(key) > level - 22
    on = maximum_filter1d(on.astype(np.float64), size=150)            # 字和字之间不抖
    return -float(M['duck_db']) * follow(on, float(M['duck_attack_ms']), float(M['duck_release_ms']))


def build_music(E, M, base, N, spans, v_ref, duck_blk, pin, book):
    music = np.zeros((N, 2), np.float32); log, missing = [], []
    duck = to_samples(10 ** (duck_blk / 20), N)
    gain_blk = np.full(len(duck_blk), np.nan)
    for k, s in enumerate(E.get('music', {}).get('sections', [])):
        a, b = float(s['from']), float(s['to']); key = f"{k}:{a:g}-{b:g}"
        p = path_of(s['file'], base) if s.get('file') else None
        if p is None or not p.exists():
            missing.append(key); continue
        # 起止都按「整片第几个采样」取整，再截到片长：b 落在片尾时不会多出 1 个采样
        i0 = max(0, int(round(a * SR))); i1 = min(N, int(round(b * SR))); n = i1 - i0
        if n <= 0:
            continue
        dur = probe_duration(str(p))
        tail = s.get('in') == 'tail'
        tin = max(0.0, dur - (b - a)) if tail else float(s.get('in', 0))
        x = fit(read_audio(str(p), SR, ss=tin, t=b - a), n)
        fin = float(s.get('fade_in', 0.0 if a <= 0 else 0.5))
        fout = float(s.get('fade_out', 0.12 if s.get('stop') else (0.05 if tail else 1.0)))
        x = fx.fade(x, fin, fout) * duck[i0:i1][:, None]
        m = hop_mask(a, n, spans)
        if m.sum() >= 10:
            lu = float(s.get('lu', M['music_under_voice_explain_lu'] if s.get('explain') else M['music_under_voice_lu']))
            meas = loud.gated_mean(x, m); target = v_ref - lu; mode = f'说话时低 {lu:g} LU'
        else:
            lu = float(M['music_alone_lu']); meas = loud.integrated(x); target = v_ref - lu; mode = f'这段没人说话：比人声基准低 {lu:g} LU'
        g = pin.get('music', {}).get(key, target - meas) if np.isfinite(meas) else 0.0
        x = (x * 10 ** (g / 20)).astype(np.float32)
        place(music, x, a)
        bt = blk_times(len(gain_blk)); gain_blk[(bt >= a) & (bt < b)] = g
        log.append(dict(key=key, file=rel(p), at=[a, b], tin=round(tin, 2), gain_db=round(g, 2), mode=mode, explain=bool(s.get('explain')),
                        fade=[fin, fout], pinned=key in pin.get('music', {})))
        book.add(p, a, note=s.get('mood', ''))
    return music, log, missing, gain_blk


def check_windows(vo, music, spans, E, M, fix):
    """每 check_window_s 秒一个窗口，量说话时配乐比人声低多少；超出范围的自动重压或抬起。
    整片的 momentary 点只算一次，窗口只是从里面挑点，所以窗口和整片的量法完全一致。"""
    lo, hi = M['music_under_voice_range']; win = float(M.get('check_window_s', 30)); out = []
    msv, msm = loud.blocks(vo), loud.blocks(music); smask = hop_mask(0, len(vo), spans)
    hc = loud.hop_times(len(msv))
    fix_blk = np.zeros(int(math.ceil(len(music) / BLK)))
    if not spans:
        return out, fix_blk
    expl = [(float(s['from']), float(s['to'])) for s in E.get('music', {}).get('sections', []) if s.get('explain')]
    em = np.zeros(len(hc), bool)
    for a, b in expl:
        em |= (hc >= a) & (hc < b)
    # 窗口在 explain 段的边界上切开：explain（低 18 LU）和普通段落（低 15 LU）各量各的，
    # 不然一个窗口碰到 explain 就整窗按 18 LU 衡量，重压时把 explain 前后也一起压下去，那一格的落差就没了
    t_first, end = spans[0][0], spans[-1][1]
    edges = [t_first] + sorted({x for a, b in expl for x in (a, b) if t_first < x < end}) + [end]
    for i in range(len(edges) - 1):
        t, s1, last = edges[i], edges[i + 1], i == len(edges) - 2
        while t < s1:
            w0, w1 = t, min(t + win, E['duration']); t += win
            if s1 - t < win * 0.3:                 # 最后一小截并进这个窗口
                w1 = min(E['duration'], s1 + 0.5) if last else s1; t = s1
            m = smask[:len(hc)] & (hc >= w0) & (hc < w1)
            if m.sum() < 20:
                continue
            dv = loud.gate(msv[m]); dm = loud.gate(msm[m]) if msm[m].max() > 0 else float('-inf')
            if not np.isfinite(dm):
                out.append(dict(at=[round(w0, 2), round(w1, 2)], diff=None, ok=True, note='这段说话时没有配乐')); continue
            ex = (m & em[:len(m)]).sum() > 0.5 * m.sum()   # 说话时间一多半在 explain 段里
            target = float(M['music_under_voice_explain_lu'] if ex else M['music_under_voice_lu'])
            lo_, hi_ = (target - 2, target + 2) if ex else (lo, hi)
            diff = dv - dm; ok = lo_ <= diff <= hi_
            row = dict(at=[round(w0, 2), round(w1, 2)], diff=round(diff, 1), target=target, ok=ok)
            if not ok and fix:
                corr = diff - target              # 正数：配乐太轻，抬起；负数：太响，重压
                # 0.5 秒的坡以窗口边界为中心：相邻两个窗口都改时正好交叉，不会叠加
                bt = blk_times(len(fix_blk)); r = 0.5
                ramp = np.clip(np.minimum(bt - (w0 - r / 2), (w1 + r / 2) - bt) / r, 0, 1)
                fix_blk += corr * ramp
                row['fixed_db'] = round(corr, 1)
            out.append(row)
    return out, fix_blk


def contexts(spans, dur, cuts, M):
    """把整片分成「说话」和「没人说话」两种区间；边界在 1.5 秒内有剪辑点就挪到剪辑点上。"""
    pad, alone = 1.0, float(M.get('alone_after_s', 4.0)); reg = []
    for s in spans:
        a, b = max(0.0, s[0] - pad), min(dur, s[1] + pad)
        if reg and a - reg[-1][1] < alone:
            reg[-1][1] = max(reg[-1][1], b); reg[-1][3] = s[1]
        else:
            reg.append([a, b, s[0], s[1]])
    out, t = [], 0.0
    for a, b, s0, s1 in reg:
        ca = [c for c in cuts if abs(c - a) <= 1.5 and c <= s0 - 0.2 and c >= t]
        cb = [c for c in cuts if abs(c - b) <= 1.5 and c >= s1 + 0.2]
        a2 = min(ca, key=lambda c: abs(c - a)) if ca else a; b2 = min(cb, key=lambda c: abs(c - b)) if cb else b
        if b2 >= dur - 1.0:
            b2 = dur
        if a2 - t > 0.3:
            out.append(dict(kind='alone', at=[t, a2], snap=[t in cuts or t == 0, bool(ca)]))
        elif out:
            a2 = out[-1]['at'][1] if out[-1]['kind'] == 'speech' else a2
        out.append(dict(kind='speech', at=[a2, b2], snap=[bool(ca), bool(cb) or b2 == dur]))
        t = b2
    if dur - t > 0.3 or not out:
        out.append(dict(kind='alone', at=[t, dur], snap=[True, True]))
    return out


def build_amb(amb, music, spans, E, M, v_ref, pin):
    """环境声按区间定电平，空当抬起。返回（处理后的环境声，每块的增益 dB，区间记录，空当记录）。"""
    dur = E['duration']; cuts = sorted({float(s['from']) for s in E['shots']} | {float(s['to']) for s in E['shots']})
    regs = contexts(spans, dur, cuts, M)
    nb = int(math.ceil(len(amb) / BLK)); bt = blk_times(nb); pts_t, pts_g = [], []
    under = float(M['amb_under_music_lu'])
    for R in regs:
        a, b = R['at']; key = f"{R['kind']}:{a:.2f}-{b:.2f}"
        A = loud.integrated(seg(amb, a, b))
        mus = seg(music, a, b); cover = np.mean(np.abs(mus).max(1) > 1e-4) if len(mus) else 0
        if cover >= 0.3:
            ref = loud.integrated(mus); how = f'比这段配乐（{ref:.1f} LUFS）低 {under:g} LU'
        else:
            lu = float(M['music_under_voice_lu'] if R['kind'] == 'speech' else M['music_alone_lu'])
            ref = v_ref - lu; how = f'这段没有配乐：按配乐本该在的 {ref:.1f} LUFS 再低 {under:g} LU'
        g = pin.get('amb', {}).get(key, (ref - under - A) if np.isfinite(A) else 0.0)
        R.update(key=key, gain_db=round(g, 2), amb_lufs_before=round(A, 1) if np.isfinite(A) else None, how=how,
                 pinned=key in pin.get('amb', {}))
        ra = 0.06 if R['snap'][0] else 0.6; rb = 0.06 if R['snap'][1] else 0.6
        pts_t += [a + ra / 2, b - rb / 2]; pts_g += [g, g]
    gain = np.interp(bt, pts_t, pts_g)
    gaps, lift = [], float(M['amb_gap_lift_db'])
    for p, q in zip(spans, spans[1:]):
        gap = q[0] - p[1]
        if gap > float(M['amb_gap_s']) and gap < float(M.get('alone_after_s', 4.0)) + 2.0:
            a, b = p[1] + 0.15, q[0] - 0.15
            gain += lift * np.clip(np.minimum(bt - a, b - bt) / 0.3, 0, 1)
            gaps.append(dict(at=[round(p[1], 2), round(q[0], 2)], gap_s=round(gap, 2), lift_db=lift))
    return (amb * to_samples(10 ** (gain / 20), len(amb))[:, None]).astype(np.float32), gain, regs, gaps


# ---------- 体检 ----------
def check_sfx(sound, sfx, key, E, M, v_ref):
    P = json.loads((sound / 'sfx_placed.json').read_text(encoding='utf-8')) if (sound / 'sfx_placed.json').exists() else {}
    placed = P.get('placed', []); fps = E['fps']; S = E.get('sounds', {})
    hard = [p for p in placed if not S.get(p['sound'], {}).get('harsh_ok')
            and (p['hf3k_pct'] > float(M['sfx_max_hf_pct']) or p['attack_ms'] < float(M['sfx_min_attack_ms']))]
    for p in placed:                            # 3 kHz 以上的响度 = 最大瞬时响度 + 高频占比（dB）：又亮又响的才扎耳
        mm = loud.momentary_max(seg(sfx, max(0, p['t'] - 0.05), p['t'] + 0.6))
        p['hf_lufs'] = round(mm + 10 * math.log10(max(p['hf3k_pct'], 0.01) / 100), 1)
    worst = sorted(placed, key=lambda p: -p['hf_lufs'])[:3]
    # 密度：间隔 0.5 秒以上算新的一处
    moments, last = [], -9.0
    for p in sorted(placed, key=lambda p: p['t']):
        if p['t'] - last > 0.5:
            moments.append(p['t'])
        last = p['t']
    first_min = sum(1 for t in moments if t < 60); rest = [t for t in moments if t >= 60]
    per_min = len(rest) / max(1e-9, (E['duration'] - 60) / 60) if E['duration'] > 70 else None
    # 对齐：关键音效，和量的那一段里没有别的音效在响的那些。量法和摆放时一样：
    # align 是 onset 的量声音起来的时刻，peak 的量最响处（呼呼声这类，最响处对画面），start 的不量
    times = sorted(p['t'] for p in placed); align = []
    for p in placed:
        al = S.get(p['sound'], {}).get('align', 'onset')
        if al == 'start':
            continue
        lo_, hi_ = (p['t'] - 0.3, p['t'] + 0.3) if al == 'peak' else (p['t'] - 0.12, p['t'] + 0.4)
        if all('end_s' in q for q in placed):     # 别的声音还在响（比如前一下手机震的尾巴）也算叠在一起，量出来的是它
            near = any(q is not p and q['start_s'] < hi_ and q['end_s'] > lo_ for q in placed)
        else:                                     # 旧的 sfx_placed.json 没有 end_s：只看起点
            near = sum(1 for t in times if abs(t - p['t']) < 0.25) > 1
        if p['role'] != 'key' and near:
            continue
        src = key if p['role'] == 'key' and key is not None else sfx
        if al == 'peak':
            w0 = max(0.0, p['t'] - 0.3); x = seg(src, w0, p['t'] + 0.3).mean(1)
        else:
            w0 = max(0.0, p['t'] - 0.12); x = seg(src, w0, p['t'] + 0.4).mean(1)
        if not len(x) or np.abs(x).max() < 1e-5:
            continue
        t_meas = w0 + (features.peak_s(x, SR) if al == 'peak' else features.onset_s(x, SR))
        align.append(dict(id=p['id'], sound=p['sound'], role=p['role'], by='最响处' if al == 'peak' else '起音',
                          want=round(p['t'], 3), heard=round(t_meas, 3), off_frames=round((t_meas - p['t']) * fps, 2)))
    # 响度：每个音效最大瞬时比人声低多少
    loud_rows = []
    for p in placed:
        mm = loud.momentary_max(seg(sfx, max(0, p['t'] - 0.05), p['t'] + 0.6))
        loud_rows.append(dict(id=p['id'], sound=p['sound'], role=p['role'], t=p['t'], under_voice_lu=round(v_ref - mm, 1)))
    loudest = sorted(loud_rows, key=lambda r: r['under_voice_lu'])[:3]
    too_loud = [r for r in loud_rows if r['role'] != 'key' and r['under_voice_lu'] < float(M['sfx_under_voice_lu']) - 4]
    return dict(count=len(placed), kinds=len({p['sound'] for p in placed}), merges=P.get('merges', []), dropped=len(P.get('dropped', [])),
                harsh=hard, worst=worst, moments=len(moments), first_min=first_min, per_min_after=per_min, align=align,
                loudest=loudest, too_loud=too_loud)


def main():
    ap = argparse.ArgumentParser(description='混音和体检')
    ap.add_argument('events'); ap.add_argument('--sound', help='声音目录（默认事件表旁边的 sound/）')
    ap.add_argument('--preview', type=float, help='另出前 N 秒的样片（第三个试听点）')
    ap.add_argument('--pin', action='store_true', help='沿用上次每段的增益（只改了某一段时，其他段钉住不动）')
    ap.add_argument('--no-fix', action='store_true', help='体检不合格的窗口只报告，不自动重压')
    a = ap.parse_args()
    t_start = time.time()
    E = EV.load(a.events); base = E['_dir']
    M = dict(section('mix')); M.update(E.get('mix', {}))
    sound = Path(a.sound or Path(base) / 'sound'); N = int(round(E['duration'] * SR))
    pin_p = sound / 'work' / '电平.json'
    pin = json.loads(pin_p.read_text(encoding='utf-8')) if a.pin and pin_p.exists() else {}
    books = {k: Book(k) for k in ('vo', 'music')}

    # 1 人声
    vo, spans, vo_log, vo_missing = build_vo(E, M, base, sound, N, books['vo'])
    smask = hop_mask(0, N, spans)
    v_ref = loud.gated_mean(vo, smask) if spans else float(M['voice_level'])
    print(f'人声 {len(vo_log)} 句，说话时 {v_ref:.1f} LUFS' + (f'；缺 {vo_missing}' if vo_missing else ''))

    # 2 配乐
    def stem(name):
        p = sound / 'work' / name
        return fit(read_audio(str(p), SR), N) if p.exists() else None
    sfx, key, amb = stem('sfx.wav'), stem('sfx_key.wav'), stem('amb.wav')
    duck_blk = duck_curve(vo, key, M, N)
    music, mus_log, mus_missing, mgain_blk = build_music(E, M, base, N, spans, v_ref, duck_blk, pin, books['music'])
    windows, fix_blk = check_windows(vo, music, spans, E, M, not a.no_fix)
    if np.any(fix_blk):
        music = (music * to_samples(10 ** (fix_blk / 20), N)[:, None]).astype(np.float32)
        windows_after, _ = check_windows(vo, music, spans, E, M, False)
        for w, w2 in zip([w for w in windows if w.get('diff') is not None], [w for w in windows_after if w.get('diff') is not None]):
            w['after'] = w2['diff']
    print(f'配乐 {len(mus_log)} 段' + (f'；缺文件 {mus_missing}' if mus_missing else ''))

    # 3 音效、环境声
    if sfx is None:
        sfx = np.zeros((N, 2), np.float32); print('提醒：没有 work/sfx.wav（先跑 sq.py place）')
    if amb is None:
        amb = np.zeros((N, 2), np.float32); amb_gain = np.zeros(len(duck_blk)); regs, gaps = [], []
        print('提醒：没有 work/amb.wav（先跑 sq.py amb）')
    else:
        amb, amb_gain, regs, gaps = build_amb(amb, music, spans, E, M, v_ref, pin)

    # 4 合在一起：整片响度、真峰值
    S = dict(vo=vo, music=music, sfx=sfx, amb=amb)
    raw = sum(S.values()); I0 = loud.integrated(raw)
    target, max_tp, maxlim = float(M['target_lufs']), float(M['max_true_peak']), float(M.get('max_limit_db', 3.0))
    g = pin.get('master_db', target - I0) if a.pin else target - I0
    ceil, peak = max_tp - 0.1, None
    for it in range(8):
        mix = raw * 10 ** (g / 20)
        lg = loud.limiter_gain(mix, ceil); lim = lg if lg is not None else np.ones(N, np.float32)
        gr = -20 * np.log10(float(lim.min()) + 1e-12)
        if gr > maxlim + 0.05:                 # 要压太多：整片不再往上推，记下是谁顶到了峰值
            if peak is None:
                i_pk = int(np.argmin(lim)); w = slice(max(0, i_pk - 1200), i_pk + 1200)
                who = max(LAYERS, key=lambda k: float(np.abs(S[k][w]).max()))   # 前后 25 毫秒里谁的峰值最高
                peak = dict(t=round(i_pk / SR, 2), layer=who, need_db=round(gr, 1))
            g -= gr - maxlim; continue
        mix = mix * lim[:, None]
        tp = 20 * np.log10(float(loud.tp_curve(mix).max()) + 1e-12)
        if tp > max_tp:
            ceil -= 0.1; continue
        I = loud.integrated(mix)
        if peak is None and not a.pin and abs(I - target) > 0.2:
            g += target - I; continue
        break
    G = (10 ** (g / 20)) * lim
    for k in LAYERS:
        S[k] = (S[k] * G[:, None]).astype(np.float32)
    mix = sum(S[k] for k in LAYERS)
    I = loud.integrated(mix); tp = 20 * np.log10(float(loud.tp_curve(mix).max()) + 1e-12)
    if peak and peak['layer'] == 'sfx' and (sound / 'sfx_placed.json').exists():
        pl = json.loads((sound / 'sfx_placed.json').read_text(encoding='utf-8')).get('placed', [])
        near = [p_ for p_ in pl if p_['start_s'] <= peak['t'] + 0.01]
        if near:
            peak['event'] = max(near, key=lambda p_: p_['start_s'])['id']; peak['sound'] = max(near, key=lambda p_: p_['start_s'])['sound']
    lim_db = 20 * np.log10(float(lim.min()) + 1e-12)
    for k in LAYERS:
        write_wav(sound / 'stems' / f'{k}.wav', S[k])
    write_wav(sound / 'mix.wav', mix)
    if a.preview:
        write_wav(sound / f'mix_前{a.preview:g}秒.wav', mix[: int(a.preview * SR)])
    print(f'整片 {I:.1f} LUFS，真峰值 {tp:.1f} dBTP（总增益 {g:+.1f} dB，限幅最多 {lim_db:.1f} dB）')

    # 5 体检
    vS, mS, sS, aS = (S[k] for k in LAYERS)
    v_after = loud.gated_mean(vS, smask) if spans else None
    m_speech = loud.gated_mean(mS, smask) if spans else float('-inf')
    diff_all = (v_after - m_speech) if spans and np.isfinite(m_speech) else None
    # 关键句：配乐在它底下照常垫着，不在它前面停（12-05 起；以前的规则是停 0.5–0.8 秒，作者听下来觉得片子断了）。
    # 看关键句前 gap 秒里配乐是不是比再往前 3 秒低了一大截：前面有、这里没了，就是「断了」。
    key_stop = []
    gap = float(M.get('key_line_music_gap_s', 0.5)); floor = (v_after or -18) - 40
    for s in spans:
        if s[2]:
            pre = rms_db(seg(mS, s[0] - gap, s[0])); before = rms_db(seg(mS, max(0.0, s[0] - gap - 3.0), s[0] - gap))
            had = bool(before > floor)
            key_stop.append(dict(id=s[3], at=round(s[0], 2), music_before_db=round(pre, 1), had_music=had,
                                 dropped=bool(had and pre < floor), stopped=bool(pre < floor)))
    tail_music = rms_db(seg(mS, E['duration'] - 3, E['duration'])) > -70
    # 手机外放
    ph_v, ph_r = phone(vS), phone(mS + sS + aS)
    phone_diff = (loud.gated_mean(ph_v, smask) - loud.gated_mean(ph_r, smask)) if spans else None
    write_wav(sound / 'work' / 'phone.wav', np.stack([ph_v + ph_r] * 2, 1))
    # 音效
    SX = check_sfx(sound, sS, key, E, M, v_after or float(M['voice_level']) + g)
    # 环境声
    seg_info = json.loads((sound / 'amb_segments.json').read_text(encoding='utf-8')) if (sound / 'amb_segments.json').exists() else {}
    graphic = [s for s in E['shots'] if s.get('space') in ('graphic', 'text')]
    # 两头各去掉 50 毫秒再量：切点上环境声有 40 毫秒的交叉，不算误放
    trim = lambda s: 0.05 if s['to'] - s['from'] > 0.3 else 0.0
    wrong_amb = [s['id'] for s in graphic if rms_db(seg(aS, s['from'] + trim(s), s['to'] - trim(s))) > -70]
    amb_vs_music = []
    for r in mus_log:
        a0, b0 = r['at']; mi = loud.integrated(seg(mS, a0, b0)); ai = loud.integrated(seg(aS, a0, b0))
        if np.isfinite(mi) and np.isfinite(ai):
            amb_vs_music.append(dict(at=[a0, b0], diff=round(mi - ai, 1)))
    all_gaps = [round(q[0] - p[1], 2) for p, q in zip(spans, spans[1:])]
    # 来源
    for k, b in books.items():
        b.save(sound)
    rows, count, credits = merge_csv(sound)
    web = [r for r in rows if r['origin'] == '网上下载']
    cc0 = sum(1 for r in web if 'cc0' in str(r.get('license', '')).lower() or 'public domain' in str(r.get('license', '')).lower())
    unknown = [r for r in rows if r['origin'] == '来源不明']
    fair = [r for r in rows if r.get('lib') == 'fairlight']
    synth = [r for r in rows if r['origin'] == '代码合成']
    if credits:
        (sound / '鸣谢.txt').write_text('\n'.join(r.get('attribution') or f"{r.get('title', Path(r['file']).name)} by {r.get('author', '?')}"
                                                 f"（{r.get('license', '')}）{r.get('url', '')}" for r in credits) + '\n', encoding='utf-8')

    # 推子：每帧的增益和响度（做调音台画面用）
    fps = E['fps']; ft = np.arange(int(E['duration'] * fps)) / fps
    bt = blk_times(len(duck_blk)); lim_f = np.interp(ft, np.arange(N) / SR, lim) if N else ft * 0
    mus_f = np.interp(ft, bt, np.nan_to_num(mgain_blk, nan=-120) + duck_blk + fix_blk)
    meters = {}
    for k in LAYERS:
        mo = loud.momentary(S[k]); meters[k] = np.round(np.interp(ft, loud.hop_times(len(mo)), mo), 1).clip(-70).tolist()
    fader = dict(fps=fps, master_db=round(g, 2), note='gain_db 是这一层在主增益以外的增益；meter 是这一层的瞬时响度（LUFS）',
                 layers=dict(vo=dict(gain_db=[0.0] * len(ft)), music=dict(gain_db=np.round(mus_f, 2).clip(-120).tolist()),
                             sfx=dict(gain_db=[0.0] * len(ft)), amb=dict(gain_db=np.round(np.interp(ft, bt, amb_gain), 2).tolist())),
                 limiter_db=np.round(20 * np.log10(np.maximum(lim_f, 1e-6)), 2).tolist(), meter=meters)
    save_json(sound / 'work' / '推子.json', fader)
    save_json(pin_p, dict(music={r['key']: r['gain_db'] for r in mus_log}, amb={r['key']: r['gain_db'] for r in regs}, master_db=round(g, 3)))

    # ---------- 写报告 ----------
    lo, hi = M['music_under_voice_range']
    R = []
    R.append(f"整片：{I:.1f} LUFS，真峰值 {tp:.1f} dBTP {mark(abs(I - target) <= 0.5 and tp <= max_tp)}"
             + (f"（限幅最多压了 {-lim_db:.1f} dB）" if lim_db < -0.05 else ''))
    if peak:
        R.append(f"　　没推到 {target:g}：再往上推，{mmss(peak['t'])} 的{CN[peak['layer']]}"
                 + (f"（{peak.get('event')}，{peak.get('sound')}）" if peak.get('event') else '')
                 + f" 峰值要压 {peak['need_db']} dB 以上（上限 {maxlim:g} dB）。要到 {target:g}：把这个声音调低几 dB，或者多一些说话 ⚠️")
    over = [v for v in vo_log if v['over_s'] > 0.05]
    R.append(f"人声：{len(vo_log)} 句，说话时 {v_after:.1f} LUFS；统一处理（低切 70 Hz、2.8 kHz +2 dB、2.5:1 轻压、峰值控制）；没有拉伸 ✅"
             if spans else '人声：这一期没有人声')
    pk_over = float(M.get('vo_peak_over_lufs', 15.0) or 0)
    pressed = [v for v in vo_log if v.get('peak_pressed_db', 0) > 0.05]
    if spans and pk_over > 0:
        top = max(pressed, key=lambda v: v['peak_pressed_db']) if pressed else None
        R.append(f"　　人声峰值：每句真峰值最多比这句的响度高 {pk_over:g} dB；"
                 + (f"{len(pressed)} 句压了爆破音，最多压 {top['peak_pressed_db']:.1f} dB"
                    f"（{top['id']}：峰值比响度高 {top['peak_over'][0]:.1f} → {top['peak_over'][1]:.1f} dB）" if top else '没有句子超出') + ' ✅')
    if over:
        R.append('　　比画面留的位置长（没拉伸，往后占）：' + '；'.join(f"{v['id']} 长 {v['over_s']:.2f} 秒" for v in over) + ' ⚠️')
    if vo_missing:
        R.append(f"　　缺配音文件：{', '.join(vo_missing)} ⚠️ → 回到第 1 步")
    if diff_all is not None:
        bad = [w for w in windows if not w['ok']]
        R.append(f"配乐 vs 人声：说话时平均低 {diff_all:.1f} LU {mark(lo <= diff_all <= hi)}（允许 {lo:g}–{hi:g}）"
                 + ''.join(f"；{mmss(w['at'][0])}–{mmss(w['at'][1])} {'只' if w['diff'] < lo else ''}低 {w['diff']} LU ⚠️ → 已{'重压' if w['fixed_db'] < 0 else '抬起'} {abs(w['fixed_db']):.1f} dB"
                           f"（之后 {w.get('after', '?')} LU）" if 'fixed_db' in w else f"；{mmss(w['at'][0])}–{mmss(w['at'][1])} 低 {w['diff']} LU ⚠️"
                           for w in bad))
    else:
        R.append('配乐 vs 人声：说话时没有配乐，或者没有人声 ℹ️')
    R.append(f"配乐：{len(mus_log)} 段；侧链最多让 {float(M['duck_db']):g} dB（起音 {M['duck_attack_ms']} ms，释放 {M['duck_release_ms']} ms），停顿时回升不超过 {float(M['duck_db']):g} dB ✅"
             + (f"；缺文件的段：{', '.join(mus_missing)} ⚠️ → 回到第 2 步" if mus_missing else ''))
    for k in key_stop:
        R.append(f"　　关键句 {k['id']}（{mmss(k['at'])}）："
                 + (f"前 {gap:g} 秒配乐断了 ⚠️：规则是关键句底下照常垫着，不在它前面停；要强调就把这段写成 explain 再让一格" if k['dropped']
                    else '底下配乐照常垫着 ✅' if k['had_music'] else '前面本来就没有配乐 ℹ️'))
    R.append(f"　　片尾最后 3 秒{'还有' if tail_music else '没有'}配乐 ℹ️（规则：最后一段撤掉）")
    hz = SX['harsh']
    R.append(f"音效：共 {SX['count']} 个（{SX['kinds']} 种），{SX['moments']} 处；开头一分钟 {SX['first_min']} 处（参考 4–8）"
             + (f"，之后每分钟 {SX['per_min_after']:.1f} 处（参考约 1）" if SX['per_min_after'] is not None else '') + ' ℹ️')
    R.append('　　最扎耳的 3 个（3 kHz 以上的响度 / 占比 / 起音）：' + '；'.join(f"{p['id']}（{p['sound']}，{mmss(p['t'])}）{p['hf_lufs']} LUFS / {p['hf3k_pct']:.0f}% / {'没有明显起音' if p['attack_ms'] >= 999 else '%.0f ms' % p['attack_ms']}"
                                                     for p in SX['worst'])
             + (f" → 超过提醒线的 {len(hz)} 个（多是 {max(set(p['sound'] for p in hz), key=[p['sound'] for p in hz].count)}）⚠️ → 回到第 3 步换录音、加低通，或者在事件表里给这种声音写 \"harsh_ok\": true"
                if hz else ' ✅'))
    R.append('　　' + ('；'.join(f"{mmss(m['at'])} {m['keep']} 和 {m['drop']} 相距 {m['gap_ms']:.0f} ms → 已合并" for m in SX['merges'][:5])
                      if SX['merges'] else '60 ms 内的两个音效：没有 ✅'))
    if SX['too_loud']:
        R.append('　　比人声低不到 6 LU 的普通音效：' + '；'.join(f"{r['id']} {mmss(r['t'])} 低 {r['under_voice_lu']} LU" for r in SX['too_loud'][:5]) + ' ⚠️')
    R.append(f"环境声：纯图表、纯文字画面里误放 {len(wrong_amb)} 处 {mark(not wrong_amb)}"
             + (f"（{', '.join(wrong_amb)}）" if wrong_amb else '')
             + (f"；真实空间却没放的镜头：{', '.join(seg_info.get('real_shots_without_amb'))} ⚠️" if seg_info.get('real_shots_without_amb') else '')
             + (f"；比配乐低 {', '.join(str(d['diff']) for d in amb_vs_music)} LU（目标 {float(M['amb_under_music_lu']):g}）" if amb_vs_music else '')
             + (f"；最长的一段空当 {max(all_gaps):.1f} 秒" if all_gaps else '')
             + (f"，{len(gaps)} 处空当已抬 {float(M['amb_gap_lift_db']):g} dB" if gaps else ''))
    ka = [x for x in SX['align'] if x['role'] == 'key']; worst_off = max((abs(x['off_frames']) for x in ka), default=0)
    late = [x for x in SX['align'] if abs(x['off_frames']) > 1.0]
    R.append(f"对齐：{len(ka)} 个关键动作，最大偏移 {worst_off:.1f} 帧 {mark(worst_off <= 1.0)}；另量了 {len(SX['align']) - len(ka)} 个单独的音效"
             + ('，偏 1 帧以上的：' + '；'.join('%s %+.1f 帧' % (x['id'], x['off_frames']) for x in late[:5]) + ' ⚠️' if late else '，都在 1 帧以内 ✅'))
    if phone_diff is not None:
        R.append(f"手机外放：模拟小喇叭，人声比其余三层高 {phone_diff:.1f} LU {mark(phone_diff >= float(M['phone_min_voice_lu']))}（至少 {float(M['phone_min_voice_lu']):g}）")
    by = len(web) - cc0
    R.append('来源：' + '，'.join(f"{k} {v} 条" for k, v in count.items())
             + (f"（网上下载里 CC0 {cc0}，CC BY {by}" + (' → 已写进 鸣谢.txt' if credits else '') + '）' if web else '')
             + (f"；来源不明 {len(unknown)} 条 ⚠️ 不能进成片" if unknown else ' ✅'))
    if synth:
        R.append('　　代码合成的声音：' + '、'.join(sorted({r.get('note') or r['file'] for r in synth})))
    if fair:
        R.append(f"　　用了 Fairlight 音效库 {len(fair)} 条 ℹ️：按它的许可，只能用在达芬奇里完成的项目，成片请在达芬奇里出（把四条分轨拖进去即可）")

    head = [f"# 体检报告：{E.get('title', Path(a.events).stem)}", '',
            f"生成于 {time.strftime('%Y-%m-%d %H:%M')}；片长 {mmss(E['duration'])}，{fps} 帧/秒；规则见技能的 reference/四层规则.md，数在 config 的 [mix]。", '',
            '```']
    body = R + ['```', '']
    detail = ['## 明细', '', '### 人声', '', '| 句 | 开始 | 有声部分 | 长度 | 画面留的 | 关键句 | 峰值比响度高（处理前 → 后） | 文字 |', '|---|---|---|---|---|---|---|---|']
    detail += [f"| {v['id']} | {mmss(v['at'])} | {mmss(v['speech'][0])}–{mmss(v['speech'][1])} | {v['dur']} 秒 | {v['slot'] if v['slot'] is not None else '—'} 秒 | {'是' if v['key'] else ''} | {v['peak_over'][0]:.1f} → {v['peak_over'][1]:.1f} dB | {v['text']} |" for v in vo_log]
    detail += ['', '### 配乐', '', '| 段 | 文件 | 从文件第几秒 | 增益 | 怎么定的 |', '|---|---|---|---|---|']
    detail += [f"| {mmss(r['at'][0])}–{mmss(r['at'][1])} | {Path(r['file']).name} | {r['tin']} | {r['gain_db']:+.1f} dB{'（沿用）' if r['pinned'] else ''} | {r['mode']} |" for r in mus_log]
    if windows:
        detail += ['', '每个窗口说话时配乐比人声低多少：', ''] + [f"- {mmss(w['at'][0])}–{mmss(w['at'][1])}：" + (w.get('note', '') if w['diff'] is None else f"{w['diff']} LU" + ('（explain 段，目标 %g）' % w['target'] if w.get('target') == float(M['music_under_voice_explain_lu']) else '')) + (f" → 改了 {w['fixed_db']:+.1f} dB，之后 {w.get('after')} LU" if 'fixed_db' in w else '') for w in windows]
    detail += ['', '### 环境声', '', '| 区间 | 种类 | 增益 | 怎么定的 |', '|---|---|---|---|']
    detail += [f"| {mmss(r['at'][0])}–{mmss(r['at'][1])} | {'说话' if r['kind'] == 'speech' else '没人说话'} | {r['gain_db']:+.1f} dB{'（沿用）' if r['pinned'] else ''} | {r['how']} |" for r in regs]
    if gaps:
        detail += [''] + [f"- 空当 {mmss(x['at'][0])}–{mmss(x['at'][1])}（{x['gap_s']} 秒）抬 {x['lift_db']:g} dB" for x in gaps]
    detail += ['', '### 音效对齐（在成片的音效分轨里量：起音的量声音真正起来的时刻，最响处对画面的量最响的那一刻）', '',
               '| 事件 | 声音 | 量法 | 要对的时刻 | 听到的 | 偏 |', '|---|---|---|---|---|---|']
    detail += [f"| {x['id']} | {x['sound']} | {x.get('by', '起音')} | {x['want']} | {x['heard']} | {(round(x['off_frames'], 1) or 0.0):+.1f} 帧 |" for x in SX['align']]
    detail += ['', '### 最响的 3 个音效（比人声低多少）', ''] + [f"- {r['id']}（{r['sound']}，{mmss(r['t'])}）：低 {r['under_voice_lu']} LU" for r in SX['loudest']]
    detail += ['', '## 接下来听什么', '',
               '- 第三个试听点（前三分钟样片）：只听节奏对不对：音效落点、配乐进出、环境声切换有没有跳。',
               '- 第四个试听点（成片）：只听有没有不舒服的地方：扎耳、忽大忽小、人声被盖住。手机外放的样子在 work/phone.wav。', '']
    (sound / '体检报告.md').write_text('\n'.join(head + body + detail), encoding='utf-8')
    save_json(sound / '体检.json', dict(lufs=round(I, 2), true_peak=round(tp, 2), master_db=round(g, 2), limiter_db=round(lim_db, 2), peak_limited=peak,
                                       voice=dict(lufs=v_after, lines=vo_log, missing=vo_missing),
                                       music=dict(sections=mus_log, diff_speech=diff_all, windows=windows, key_stop=key_stop, tail_music=tail_music),
                                       sfx={k: v for k, v in SX.items()}, amb=dict(regions=regs, gaps=gaps, wrong_in_graphic=wrong_amb, vs_music=amb_vs_music),
                                       phone_diff=phone_diff, sources=dict(count=count, cc0=cc0, credits=len(credits), unknown=len(unknown), fairlight=len(fair))))
    print('\n'.join(R))
    print(f"\n输出：{rel(sound / 'stems')}/（vo music sfx amb）、{rel(sound / 'mix.wav')}、{rel(sound / '体检报告.md')}、{rel(sound / '来源与授权.csv')}"
          f"；用了 {time.time() - t_start:.0f} 秒")


if __name__ == '__main__':
    main()
