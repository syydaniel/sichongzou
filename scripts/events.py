"""事件表（events.json）：第几帧发生了什么、哪些镜头是真实空间、每段的情绪。写法见 reference/事件表格式.md。

  sq.py events check  事件表.json              校验，按时间列出，提示问题
  sq.py events cuts   画面.mp4 [--thr 0.08]    检测剪辑点和闪光（闪电），打印 shots 的草稿（再由 AI 看帧补 space / mood）
  sq.py events typing 时间线.json --sound keyboard --out 键盘事件.json
                                               小卡的打字层（clip.mjs 导出的 frames.json 里的 spec）→ 每一下按键一个事件

时间：事件可以写 "frame"（加上表头的 fps、frame_start），也可以直接写 "t"（秒）。
offset_frames 让声音提前或推后几帧（呼呼声早 1 帧写 -1）。"""
import argparse, json, math, re, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json, save_json, mmss  # noqa: E402

ROLE = {'key': 2, 'normal': 1, 'bed': 0}


def load(path):
    E = load_json(path)
    E.setdefault('fps', 24); E.setdefault('frame_start', 1); E.setdefault('shots', []); E.setdefault('events', [])
    E.setdefault('sounds', {}); E.setdefault('vo', []); E.setdefault('music', {}); E.setdefault('ambience', {})
    E['_dir'] = str(Path(path).resolve().parent)
    for inc in E.get('include', []):          # 别的文件里的事件（比如由时间线生成的打字事件）接在后面
        E['events'] += load_json(Path(E['_dir']) / inc).get('events', [])
    for i, ev in enumerate(E['events']):
        ev.setdefault('id', f'e{i + 1:03d}')
        ev['t'] = event_time(E, ev)
    for v in E['vo']:                         # 台词也可以写 frame（文档里这么写过）；统一换成 from（秒）
        if 'from' not in v and 'frame' in v:
            v['from'] = event_time(E, {'frame': v['frame'], 'offset_frames': v.get('offset_frames', 0)})
    if 'duration' not in E:
        E['duration'] = max([s['to'] for s in E['shots']] + [ev['t'] + 1 for ev in E['events']] + [1.0])
    return E


def event_time(E, ev):
    if 'frame' in ev:
        t = (float(ev['frame']) - float(E['frame_start'])) / float(E['fps'])
    else:
        t = float(ev['t'])
    return round(t + float(ev.get('offset_frames', 0)) / float(E['fps']), 4)


def shot_at(E, t):
    for s in E['shots']:
        if s['from'] <= t < s['to']:
            return s
    return None


def speech_spans(E):
    return [(float(v['from']), float(v['to']), bool(v.get('key'))) for v in E.get('vo', [])]


def check(E):
    probs = []
    ids = set()
    for ev in E['events']:
        if ev['id'] in ids:
            probs.append(f'事件编号重复：{ev["id"]}')
        ids.add(ev['id'])
        if ev.get('sound') and ev['sound'] not in E['sounds']:
            probs.append(f'{ev["id"]} 用的声音「{ev["sound"]}」在 sounds 里没有')
        if not (0 <= ev['t'] <= E['duration']):
            probs.append(f'{ev["id"]} 的时间 {ev["t"]} 秒在片子外面')
    last = 0
    for s in sorted(E['shots'], key=lambda s: s['from']):
        if s['from'] > last + 1e-3:
            probs.append(f'镜头之间有空：{last} → {s["from"]}')
        if s.get('space') not in ('real', 'graphic', 'text', None):
            probs.append(f'镜头 {s.get("id")} 的 space 写成了 {s.get("space")}（只能是 real / graphic / text）')
        last = s['to']
    A = E.get('ambience', {})
    beds = A.get('beds', {})
    shots = {s.get('id'): s for s in E['shots']}
    for k, seg in enumerate(A.get('segments', [])):
        for sid in seg.get('shots', []):
            sh = shots.get(sid)
            if sh is None:
                probs.append(f'环境声第 {k + 1} 段写的镜头 {sid} 不存在')
            elif sh.get('space') in ('graphic', 'text'):
                probs.append(f'环境声第 {k + 1} 段落在纯图表镜头 {sid} 上（纯图表、纯文字的画面不放环境声）')
        for L in seg.get('layers', []):
            if L.get('bed') not in beds:
                probs.append(f'环境声第 {k + 1} 段用的底子「{L.get("bed")}」在 ambience.beds 里没有')
    return probs


def cmd_check(a):
    E = load(a.file)
    print(f'{a.file}：{E["duration"]} 秒，{E["fps"]} 帧/秒，{len(E["shots"])} 个镜头，{len(E["events"])} 个事件，{len(E["sounds"])} 种声音')
    for s in E['shots']:
        print(f"  镜头 {s.get('id', '?'):4} {s['from']:6.2f}–{s['to']:6.2f}  {s.get('space', '?'):8} {s.get('where', '')} {s.get('mood', '')}")
    for L in E.get('vo', []):
        t = float(L['from']) if 'from' in L else (float(L['frame']) - E.get('frame_start', 1)) / E['fps']
        print(f"  台词 {L.get('id', '?'):4} {t:6.2f}–{float(L.get('to', t)):6.2f}  {L.get('who', '')} 「{L.get('text', '')}」"
              + ('  关键句' if L.get('key') else ''))
    for s in E.get('music', {}).get('sections', []):
        print(f"  配乐 {s.get('name', ''):8} {float(s['from']):6.2f}–{float(s['to']):6.2f}  {s.get('mood', '')}"
              + ('（急停）' if s.get('stop') else '') + ('（解释难点）' if s.get('explain') else ''))
    for k, sg in enumerate(E.get('ambience', {}).get('segments', [])):
        span = '+'.join(sg.get('shots', [])) + (f"（{sg.get('from', '')}–{sg.get('to', '')} 秒）" if 'from' in sg or 'to' in sg else '')
        print(f"  环境声 第 {k + 1} 段 {span}：" + '；'.join(L.get('role', L.get('bed', '')) for L in sg.get('layers', [])))
    kinds = {}
    for ev in sorted(E['events'], key=lambda e: e['t']):
        kinds[ev.get('sound')] = kinds.get(ev.get('sound'), 0) + 1
    for k, n in kinds.items():
        print(f'  声音 {k}：{n} 次')
    for ev in sorted(E['events'], key=lambda e: e['t']):
        if ev.get('sound') and len([1 for e in E['events'] if e.get('sound') == ev['sound']]) > 12:
            continue
        print(f"  {mmss(ev['t']):>8} {ev['id']:6} {ev.get('sound', ''):16} {ev.get('role', 'normal'):6} {ev.get('note', '')}")
    p = check(E)
    print('问题：' + ('无' if not p else '\n  ' + '\n  '.join(p)))
    sys.exit(1 if p else 0)


def frames_gray(video, w=96, h=54):
    """把画面解成很小的灰度帧（numpy），用来比前后帧。"""
    import numpy as np
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', video, '-vf', f'scale={w}:{h},format=gray', '-f', 'rawvideo', '-'],
                         capture_output=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32) / 255
    fps_s = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', video],
                           capture_output=True, text=True).stdout.strip()
    num, den = fps_s.split('/') if '/' in fps_s else (fps_s, 1)
    return f, float(num) / float(den)


def detect_cuts(video, thr=0.08, flash_back=8):
    """相邻两帧的平均差大于 thr（也要明显大于附近的运动量）算剪辑点；
    但如果跳变之后几帧内又回到跳变之前的样子（闪电、闪光灯），算「闪光」，不算剪辑点。
    返回 (剪辑点秒数, 闪光秒数, fps, 帧数)。"""
    import numpy as np
    f, fps = frames_gray(video)
    if len(f) < 3:
        return [], [], fps, len(f)
    d = np.abs(np.diff(f, axis=0)).mean((1, 2))            # d[i]：第 i 帧到第 i+1 帧
    cuts, flashes = [], []
    for i in range(len(d)):
        loc = np.median(d[max(0, i - 6): i + 7])
        if d[i] < thr or d[i] < 3 * loc:
            continue
        t = round((i + 1) / fps, 4)
        # 闪光开始：跳变之后几帧内又回到跳变前的样子
        back = [np.abs(f[i] - f[j]).mean() for j in range(i + 2, min(len(f), i + 2 + flash_back))]
        # 闪光结束：跳变之后的样子，在跳变前几帧出现过（亮了一阵，又暗回去）
        prev = [np.abs(f[i + 1] - f[j]).mean() for j in range(max(0, i - flash_back), i)]
        if back and min(back) < 0.45 * d[i]:
            flashes.append(t)
        elif prev and min(prev) < 0.45 * d[i] and flashes and t - flashes[-1] < flash_back / fps + 0.5:
            continue
        else:
            cuts.append(t)
    # 一次闪光常常连着跳几帧：0.15 秒内的算一次
    fl = []
    for t in flashes:
        if not fl or t - fl[-1][-1] > 0.15:
            fl.append([t])
        else:
            fl[-1].append(t)
    return cuts, [g[0] for g in fl], fps, len(f)


def cmd_cuts(a):
    cuts, flashes, fps, n = detect_cuts(a.video, a.thr)
    dur = n / fps
    edges = [0.0] + cuts + [round(dur, 3)]
    shots = [dict(id=f'S{i + 1}', **{'from': edges[i], 'to': edges[i + 1]}, space='real', where='', mood='') for i in range(len(edges) - 1)]
    print(f'{n} 帧，{fps:g} 帧/秒；剪辑点 {len(cuts)} 个：{cuts}')
    print(f'闪光（亮一下又回到原样，比如闪电）{len(flashes)} 次：{flashes}')
    print(json.dumps(shots, ensure_ascii=False, indent=1))
    if a.out:
        save_json(a.out, dict(shots=shots, flashes=flashes)); print('写到', a.out)


def _hash(n):
    s = math.sin(n * 127.1 + 311.7) * 43758.5453
    return s - math.floor(s)


def kaka_taps(spec, min_env=0.35):
    """按小卡 clip.html 的打字规则算每一下按键：两只手交替（相位差半拍），每只手每秒 tapRate 下；
    手落到最低点的那一刻是按下；这一拍「停半拍」（hash < 0.18）的那一下只抬起 35%，按得轻；
    打字强度 env 在每段打字的开头 0.25 秒、结尾 0.3 秒有过渡。"""
    rate = float(spec.get('tapRate', 5.6)); ranges = spec.get('typing', []); dur = float(spec.get('dur', 0))

    def env(t):
        e = 0.0
        for a, b in ranges:
            e = max(e, min(1, max(0, (t - a) / 0.25)) * min(1, max(0, (b - t) / 0.3)))
        return e
    out = []
    for side in (0, 1):
        n = -2
        while True:
            t = (n + 1 - side * 0.5) / rate
            if t > dur:
                break
            if t >= 0:
                skip = _hash(n * 3.7 + side * 11) < 0.18
                e = env(t); v = e * (0.35 if skip else 1.0)
                if e >= min_env and v > 0.15:
                    out.append(dict(t=round(t, 4), hand='L' if side == 0 else 'R', vel=round(v, 3), soft=skip))
            n += 1
    return sorted(out, key=lambda x: x['t'])


def cmd_typing(a):
    src = load_json(a.timeline)
    spec = src.get('spec', src)
    taps = kaka_taps(spec, a.min_env)
    evs = []
    for k, tp in enumerate(taps):
        g = 20 * math.log10(max(tp['vel'], 0.05))
        evs.append(dict(id=f'{a.prefix}{k + 1:03d}', t=tp['t'], sound=a.sound, gain_db=round(g + (a.soft_db if tp['soft'] else 0), 2),
                        pan=(-a.spread if tp['hand'] == 'L' else a.spread), role='normal', note=f"打字 {tp['hand']}{' 轻' if tp['soft'] else ''}"))
    save_json(a.out, dict(events=evs))
    print(f'打字 {len(evs)} 下（{len([t for t in taps if t["soft"]])} 下轻按）→ {a.out}；时间段 {spec.get("typing")}')


def main():
    ap = argparse.ArgumentParser(description='事件表')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('check'); p.add_argument('file'); p.set_defaults(f=cmd_check)
    p = sub.add_parser('cuts'); p.add_argument('video'); p.add_argument('--thr', type=float, default=0.08); p.add_argument('--out')
    p.set_defaults(f=cmd_cuts)
    p = sub.add_parser('typing'); p.add_argument('timeline'); p.add_argument('--sound', default='keyboard'); p.add_argument('--out', required=True)
    p.add_argument('--min-env', type=float, default=0.35); p.add_argument('--prefix', default='k'); p.add_argument('--spread', type=float, default=0.12)
    p.add_argument('--soft-db', type=float, default=-4.0, help='轻按的再降几 dB'); p.set_defaults(f=cmd_typing)
    a = ap.parse_args(); a.f(a)


if __name__ == '__main__':
    main()
