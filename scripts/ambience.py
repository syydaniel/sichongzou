"""环境声：真实录音分层，按镜头切进切出，再按「这个镜头里听到的样子」处理（隔玻璃、距离、房间大小、左右）。

  sq.py amb 事件表.json [--out sound/] [--dry]

事件表里的 ambience（写法见 reference/事件表格式.md）：
  beds      每条底子：录音文件、从第几秒读（in）、不够长时在哪一段里循环（loop: [起, 止]，1 秒交叉）
  segments  每段对应一个或几个镜头（shots），写这段里有哪几层：哪条底子、比基准高低几 dB、做什么处理（fx）

做法：
  1. 每条底子先按片子全长连续铺好（同一条雨声在几个镜头里是接着往下走的，切镜头时不会从头再来），
     统一到 -30 LUFS，作为各层的基准。
  2. 每段按镜头的时间截一截，多截 0.5 秒给滤波和混响「热身」，做完处理再去掉。
     处理：glass 隔着玻璃（低通 + 小一点）、distance 距离（常数或 [[秒, 米]]，秒相对这段开头）、
     room 房间混响（small / bare / hall，或 [长, 宽, 高, 吸声]）、pan 左右、lowpass / highpass。
  3. 切点跟着剪辑点硬切，40 毫秒等功率交叉；第一段不淡入（fade_in 可改），最后一段 fade_out 秒（默认 1）淡出。
  4. 纯图表、纯文字的镜头（space 是 graphic / text）不放环境声：写进去会报错。
输出 <out>/work/amb.wav（相对电平，混音时再按「比配乐低 7 LU」定总量，最后的分轨由 sq.py mix 写进 stems/）、<out>/amb_segments.json、<out>/sources/amb.json。
--dry：不做任何处理（玻璃、距离、房间都关掉），对比用。"""
import argparse, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, read_audio, write_wav, save_json, probe_duration, rel, resolve  # noqa: E402
import events as EV, fx, loud  # noqa: E402
from ledger import Book  # noqa: E402

XF = 0.04      # 切点的交叉
WARM = 0.5     # 滤波、混响的热身


def render_bed(B, need_s, base):
    """把一条底子连续铺 need_s 秒：从 in 读到 loop 终点，再在 [loop 起, loop 终] 里循环（1 秒等功率交叉）。"""
    p = resolve(B['file'], base)
    dur = probe_duration(p); t_in = float(B.get('in', 0))
    lo, hi = B.get('loop', [t_in, dur])
    lo, hi = float(lo), min(float(hi), dur)
    first = read_audio(p, SR, ss=t_in, t=max(0.1, min(hi - t_in, need_s)))
    out = [first]; have = len(first) / SR
    xf = int(1.0 * SR)
    while have < need_s - 1e-6:                 # 留一点余量：浮点误差会让 have 差一点点没到 need_s
        if hi - lo < 3.0:
            raise SystemExit(f'底子 {Path(p).name} 的循环段太短（{hi - lo:.1f} 秒）')
        # 多读 0.5 秒，保证交叉以后还剩下实打实的一段；最后统一截到 need_s
        nxt = read_audio(p, SR, ss=lo, t=min(hi - lo, need_s - have + 1.5))
        prev = out[-1]
        n = min(xf, len(prev), len(nxt) - 1)    # 前一段或这一段太短时，交叉跟着缩短
        if n < 1:
            break
        w = np.sin(np.linspace(0, np.pi / 2, n))[:, None]
        prev[-n:] = prev[-n:] * w[::-1] + nxt[:n] * w
        out.append(nxt[n:]); have += (len(nxt) - n) / SR
    x = np.concatenate(out)[: int(need_s * SR)]
    if len(x) < int(need_s * SR):
        x = np.pad(x, ((0, int(need_s * SR) - len(x)), (0, 0)))
    I = loud.integrated(x)
    return x * 10 ** ((-30 - I) / 20), p, I


def main():
    ap = argparse.ArgumentParser(description='环境声')
    ap.add_argument('events'); ap.add_argument('--out'); ap.add_argument('--dry', action='store_true', help='不做处理，对比用')
    a = ap.parse_args()
    E = EV.load(a.events); base = E['_dir']; A = E.get('ambience', {})
    if not A.get('segments'):
        sys.exit('事件表里没有 ambience.segments')
    probs = [p for p in EV.check(E) if '环境声' in p]
    if probs:
        sys.exit('环境声的写法有问题：\n  ' + '\n  '.join(probs))
    out = Path(a.out or Path(base) / 'sound'); N = int(round(E['duration'] * SR))
    shots = {s['id']: s for s in E['shots']}
    need = E['duration'] + 2 * WARM + 1.0
    beds = {}
    book = Book('amb')
    for name, B in A['beds'].items():
        x, p, I = render_bed(B, need, base); beds[name] = x
        print(f'底子 {name}：{Path(p).name}（从 {B.get("in", 0)} 秒起，原响度 {I:.1f} LUFS → -30）')
        beds[name + '__path'] = p
    stem = np.zeros((N, 2)); log = []
    segs = sorted(A['segments'], key=lambda s: min(shots[i]['from'] for i in s['shots']))
    for k, sg in enumerate(segs):
        t0 = float(sg.get('from', min(shots[i]['from'] for i in sg['shots'])))
        t1 = float(sg.get('to', max(shots[i]['to'] for i in sg['shots'])))
        first, last = k == 0, k == len(segs) - 1
        pre = float(sg.get('pre', 0.0))
        a0 = t0 - (0 if first else XF / 2) - pre; a1 = min(E['duration'], t1 + (0 if last else XF / 2))
        s0 = a0 - WARM
        seg = np.zeros((int(round((a1 - s0) * SR)), 2))
        names = []
        for L in sg['layers']:
            src = beds[L['bed']]
            i0 = int(round((s0 + WARM) * SR))       # 底子从 -WARM 秒开始铺，所以片子的 s0 秒对应底子的 s0+WARM
            piece = src[i0: i0 + len(seg)]
            if len(piece) < len(seg):
                piece = np.pad(piece, ((0, len(seg) - len(piece)), (0, 0)))
            chain = {} if a.dry else dict(L.get('fx', {}))
            if a.dry:
                chain = {'pan': L['fx']['pan']} if L.get('fx', {}).get('pan') is not None else {}
            y = fx.apply_chain(piece, chain, t0=s0 - t0)[: len(seg)]
            y = y * 10 ** ((float(L.get('level_db', 0)) + float(sg.get('gain_db', 0))) / 20)
            seg += y
            names.append(f"{L.get('role', L['bed'])}")
            book.add(beds[L['bed'] + '__path'], t0, note=L.get('role', L['bed']))
        seg = seg[int(WARM * SR):]
        fin = float(sg.get('fade_in', 0.0 if first else XF + pre))
        fout = float(sg.get('fade_out', A.get('fade_out', 1.0) if last else XF))
        seg = fx.fade(seg, fin, fout)
        i = int(round(a0 * SR)); j = min(N, i + len(seg))
        stem[max(0, i):j] += seg[max(0, -i): j - i]
        log.append(dict(shots=sg['shots'], **{'from': round(t0, 3), 'to': round(t1, 3)}, gain_db=sg.get('gain_db', 0),
                        layers=[dict(bed=L['bed'], role=L.get('role', ''), level_db=L.get('level_db', 0), fx=None if a.dry else L.get('fx')) for L in sg['layers']]))
        print(f"  {t0:6.2f} → {t1:6.2f}  {'+'.join(sg['shots']):12} {'；'.join(names)}" + (f"（整段 {sg['gain_db']:+} dB）" if sg.get('gain_db') else ''))
    # 有环境声的镜头必须是真实空间
    covered = set(i for sg in segs for i in sg['shots'])
    missing = [s['id'] for s in E['shots'] if s.get('space') == 'real' and s['id'] not in covered]
    name = 'amb_dry.wav' if a.dry else 'amb.wav'
    write_wav(out / 'work' / name, stem)
    save_json(out / 'amb_segments.json', dict(segments=log, dry=a.dry, real_shots_without_amb=missing))
    if not a.dry:
        book.save(out)
    print(f'环境声 {len(segs)} 段 → {rel(out / "work" / name)}；响度 {loud.integrated(stem):.1f} LUFS（相对值，混音时再定）'
          + (f'；真实空间却没放环境声的镜头：{missing}' if missing else ''))


if __name__ == '__main__':
    main()
