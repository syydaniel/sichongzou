"""按帧摆音效：读事件表，把每个音效的开头（或峰值）对到画面那一帧，出音效分轨。

  sq.py place 事件表.json [--out sound/] [--shift kettle_click=3] [--same kind,kind]

做的事：
  1. 每种声音（事件表的 sounds）准备好几条录音：可以直接写文件和入点，可以从检索结果 json 里按名次挑，
     也可以把一条「多下」的录音（打字、脚步）自动切成一下一下的。每条按最大瞬时响度校到同一个基准
     （人声基准 - sfx_under_voice_lu + 这种声音自己的 level_db）。
  2. 事件按时间排好；60 毫秒（config 的 mix.sfx_merge_ms）以内的两个合成一个：留优先级高的
     （key > normal），能量加进去，最多加 3 dB。
  3. 同一种声音多条录音轮换（不连着用同一条），每次再加一点变调变速（vary_cents，默认 ±25 音分）和音量起伏（±1 dB）。
  4. 镜头规则：镜头的 sfx 写了 mute 就不放、写了 fx（比如隔着玻璃）就加上、写了 gain_db 就加减。
     最关键的那句话（vo 里 key 为真的句子）底下不放普通音效。
  5. 输出 <out>/work/sfx.wav（48 kHz、24 bit、和片子一样长；混音时再定总量，最后的分轨由 sq.py mix 写进 stems/）、
     <out>/work/sfx_key.wav（只有关键音效，混音时侧链用）、
     <out>/sfx_placed.json（每个事件实际摆在哪、用的哪条、变了多少）、<out>/sources/sfx.json（来源账本）。
  --shift 名字=帧数：整体挪某种声音（演示「早三帧 / 晚三帧」用）。--same：这些声音不轮换、不变调（演示「每个都一样」用）。"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, section, read_audio, write_wav, save_json, mmss, rel, resolve  # noqa: E402
import events as EV, features, fx, loud  # noqa: E402
from ledger import Book  # noqa: E402


def variants(name, S, base_dir):
    """一种声音的全部录音：[(路径, 入点, 长度, 音量修正 dB)]。"""
    out = []
    for f in S.get('files', []):
        if 'synth' in f:                       # 代码合成：只给极轻的低频垫底和提示音用，体检报告单独列出
            out.append((f"synth:{f['synth']}:{f.get('freq', 70)}", 0.0, float(f.get('len', S.get('len', 0.8))), float(f.get('gain_db', 0))))
            continue
        if 'from_search' in f:
            res = json.loads((Path(base_dir) / f['from_search']).read_text(encoding='utf-8'))['results']
            for k in f.get('pick', [1]):
                r = res[k - 1]
                t_in = float(f['in']) if 'in' in f else float(r['in'])
                out.append((r['path'], t_in, float(f.get('len', S.get('len', 1.0))), float(f.get('gain_db', 0))))
            continue
        p = resolve(f['path'], base_dir)
        if 'slice' in f:
            sl = f['slice']; a0 = float(sl.get('from', 0)); a1 = sl.get('to'); ln = float(sl.get('len', S.get('len', 0.2)))
            m = read_audio(p, SR, mono=True, ss=a0, t=(float(a1) - a0) if a1 else None)
            hits = features.hit_times(m, SR, rise_db=float(sl.get('rise_db', 12)), min_gap=float(sl.get('min_gap', 0.08)))
            hits = [h for h in hits if h + ln <= len(m) / SR]
            step = max(1, len(hits) // int(sl.get('max', 8)))
            for h in hits[::step][: int(sl.get('max', 8))]:
                out.append((p, round(a0 + max(0.0, h - 0.005), 4), ln, float(f.get('gain_db', 0))))
        else:
            out.append((p, float(f.get('in', 0)), float(f.get('len', S.get('len', 1.0))), float(f.get('gain_db', 0))))
    if not out:
        raise SystemExit(f'声音「{name}」没有可用的录音（sounds.{name}.files 是空的）')
    return out


def synth(spec, ln):
    """synth:hum:70 → 很轻的低频嗡声（基音加二倍音，30 毫秒起、慢慢衰减）。只有这类垫底可以不是录音。"""
    _, kind, f0 = spec.split(':'); f0 = float(f0); n = int(ln * SR); t = np.arange(n) / SR
    env = np.minimum(1, t / 0.03) * np.exp(-t * 3.0 / max(ln, 0.1))
    if kind == 'hum':
        x = (np.sin(2 * np.pi * f0 * t) + 0.35 * np.sin(2 * np.pi * 2 * f0 * t + 0.4) + 0.1 * np.sin(2 * np.pi * 3.01 * f0 * t)) * env
    else:
        raise SystemExit(f'不认识的合成声音：{kind}（现在只有 hum）')
    return fx.st(fx.lowpass(x, 400, 2))


def prepare(name, S, base_dir, ref_level):
    """读出每条录音，淡入淡出，算锚点（align：onset 声音起来的地方 / peak 最响处 / start 文件入点；
    持续的质感声用 start 加 fade_in），按最大瞬时响度校准。返回 [dict(a, anchor, path, in, len)]。"""
    target = ref_level + float(S.get('level_db', 0))
    M = section('mix'); peak_cap = float(M.get('voice_level', -18)) + float(S.get('peak_over_voice_db', M.get('sfx_peak_over_voice_db', 12)))
    fout = float(S.get('fade_out', 0.03))
    man = {(resolve(f['path'], base_dir), float(f.get('in', 0))): f.get('anchor') for f in S.get('files', []) if 'path' in f and 'slice' not in f}
    out = []
    for p, t_in, ln, g in variants(name, S, base_dir):
        a = synth(p, ln) if p.startswith('synth:') else read_audio(p, SR, ss=t_in, t=ln)
        if len(a) < 64:
            print(f'  提醒：{name} 的 {Path(p).name} 从 {t_in} 秒起读不出声音，跳过'); continue
        a = fx.fade(a, float(S.get('fade_in', 0.001)), min(fout, len(a) / SR * 0.4))
        m = a.mean(1); al = S.get('align', 'onset')
        anchor = 0.0 if al == 'start' else features.onset_s(m, SR) if al == 'onset' else features.peak_s(m, SR)
        mm = loud.momentary_max(a)
        a = a * 10 ** ((target + g - mm) / 20)
        lg = loud.limiter_gain(a, peak_cap, look_ms=1.0, rel_ms=40.0)   # 峰值特别尖的（开关、碰撞）压一压，免得混音时整片推不上去
        if lg is not None:
            a = a * lg[:, None]
        if man.get((p, t_in)) is not None:        # 录音条目里手写了 anchor（相对入点的秒数），以手写的为准
            anchor = float(man[(p, t_in)])
        out.append(dict(a=a, anchor=anchor, path=p, t_in=t_in, len=ln, mm=round(mm, 1)))
    return out


def audible_end(x, i0, rel_db=-40.0):
    """这一下真正听得见到哪（秒）：最后一个高于自己峰值 rel_db 的采样。体检量对齐时用它判断有没有和别的声音叠在一起。"""
    m = np.abs(x).max(1) if x.ndim > 1 else np.abs(x)
    if not len(m) or m.max() <= 0:
        return i0 / SR
    return (i0 + int(np.where(m > m.max() * 10 ** (rel_db / 20))[0][-1]) + 1) / SR


def main():
    ap = argparse.ArgumentParser(description='按帧摆音效')
    ap.add_argument('events'); ap.add_argument('--out', help='输出目录（默认：事件表旁边的 sound/）')
    ap.add_argument('--shift', action='append', default=[], help='名字=帧数：整体挪某种声音，正数推后')
    ap.add_argument('--same', default='', help='这些声音不轮换、不变调（逗号分隔）')
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    E = EV.load(a.events); base = E['_dir']
    out = Path(a.out or Path(base) / 'sound'); (out / 'work').mkdir(parents=True, exist_ok=True)
    M = section('mix')
    ref = float(M.get('voice_level', -18)) - float(M.get('sfx_under_voice_lu', 10))
    merge_s = float(M.get('sfx_merge_ms', 60)) / 1000
    N = int(round(E['duration'] * SR))
    shift = {k: float(v) for k, v in (s.split('=') for s in a.shift)}
    same = set(x for x in a.same.split(',') if x)
    rng = np.random.default_rng(a.seed)

    used_kinds = sorted({ev['sound'] for ev in E['events'] if ev.get('sound')})
    bank = {}
    for k in used_kinds:
        S = E['sounds'][k]
        if S.get('layer', 'sfx') != 'sfx':
            continue
        bank[k] = prepare(k, S, base, ref)
        print(f'声音 {k}：{len(bank[k])} 条录音，校到 {ref + float(S.get("level_db", 0)):.1f} LUFS（最大瞬时）')

    key_lines = [(s, e) for s, e, key in EV.speech_spans(E) if key]
    evs, dropped = [], []
    for ev in sorted(E['events'], key=lambda e: e['t']):
        k = ev.get('sound')
        if k not in bank:
            continue
        S = E['sounds'][k]
        t = ev['t'] + shift.get(k, 0) / E['fps']
        role = ev.get('role', S.get('role', 'normal'))
        sh = EV.shot_at(E, ev['t']) or {}
        rule = sh.get('sfx', {})
        if ev.get('mute') or k in rule.get('mute', []):
            dropped.append(dict(id=ev['id'], t=t, sound=k, why=f'镜头 {sh.get("id")} 不放 {k}')); continue
        if role != 'key' and any(s <= t <= e for s, e in key_lines):
            dropped.append(dict(id=ev['id'], t=t, sound=k, why='最关键的那句话底下不放普通音效')); continue
        evs.append(dict(ev, t=t, role=role, shot=sh.get('id'), rule=rule))

    # 60 毫秒内合并
    # 只合并「一下」的声音；持续的质感声（align 是 start，或 sounds 里写了 merge: false）不参与
    merged, merges, last_hit = [], [], None
    for ev in evs:
        S = E['sounds'][ev['sound']]
        if not S.get('merge', S.get('align', 'onset') != 'start'):
            merged.append(ev); continue
        if last_hit is not None and ev['t'] - merged[last_hit]['t'] < merge_s:
            prev = merged[last_hit]
            keep, other = (prev, ev) if EV.ROLE.get(prev['role'], 1) >= EV.ROLE.get(ev['role'], 1) else (ev, prev)
            add = 10 * math.log10(1 + 10 ** ((other.get('gain_db', 0) - keep.get('gain_db', 0)) / 10))
            keep = dict(keep, gain_db=keep.get('gain_db', 0) + min(3.0, add * 0.5))
            merges.append(dict(at=round(keep['t'], 3), keep=f"{keep['id']}({keep['sound']})", drop=f"{other['id']}({other['sound']})",
                               gap_ms=round(abs(ev['t'] - prev['t']) * 1000, 1)))
            merged[last_hit] = keep
        else:
            merged.append(ev); last_hit = len(merged) - 1

    stem = np.zeros((N, 2)); key_stem = np.zeros((N, 2))
    book = Book('sfx'); placed = []
    last = {}
    order = {k: list(rng.permutation(len(v))) for k, v in bank.items()}
    pos = {k: 0 for k in bank}
    for ev in merged:
        k = ev['sound']; S = E['sounds'][k]; vs = bank[k]
        if k in same or len(vs) == 1:
            vi = 0
        else:                                   # 轮换：按打乱的顺序走一圈，不和上一次重复
            vi = order[k][pos[k] % len(vs)]; pos[k] += 1
            if vi == last.get(k) and len(vs) > 1:
                vi = order[k][pos[k] % len(vs)]; pos[k] += 1
        last[k] = vi; v = vs[vi]
        vc = 0.0 if k in same else float(S.get('vary_cents', 25))
        cents = float(rng.uniform(-vc, vc)) if vc else 0.0
        gj = 0.0 if k in same else float(rng.uniform(-1, 1) * S.get('gain_jitter_db', 1.0))
        x = fx.vary(v['a'], cents); f_ = 2 ** (cents / 1200)
        chain = {**S.get('fx', {}), **ev['rule'].get('fx', {}), **ev.get('fx', {})}
        if ev.get('pan') is not None:
            chain['pan'] = ev['pan']
        x = fx.apply_chain(x, chain)
        if ev.get('dur'):
            x = fx.fade(x[: int(float(ev['dur']) * SR)], 0, min(0.08, float(ev['dur']) * 0.3))
        g = float(ev.get('gain_db', 0)) + float(ev['rule'].get('gain_db', 0)) + gj
        x = x * 10 ** (g / 20)
        anchor = v['anchor'] / f_
        i0 = int(round((ev['t'] - anchor) * SR)); s0 = max(0, i0); e0 = min(N, i0 + len(x))
        if e0 > s0:
            stem[s0:e0] += x[s0 - i0: e0 - i0]
            if ev['role'] == 'key':
                key_stem[s0:e0] += x[s0 - i0: e0 - i0]
        book.add(v['path'], ev['t'], note=k)
        placed.append(dict(id=ev['id'], sound=k, role=ev['role'], t=round(ev['t'], 4), frame=round(ev['t'] * E['fps'] + E['frame_start'], 2),
                           shot=ev['shot'], file=v['path'], file_in=v['t_in'], variant=int(vi), cents=round(cents, 1), gain_db=round(g, 2),
                           anchor_s=round(anchor, 4), start_s=round(i0 / SR, 4), end_s=round(audible_end(x, i0), 4), fx=chain or None,
                           attack_ms=round(features.attack_ms(x.mean(1), SR)[0], 1), hf3k_pct=round(features.hf_share(x.mean(1), SR), 2)))
    write_wav(out / 'work' / 'sfx.wav', stem)
    write_wav(out / 'work' / 'sfx_key.wav', key_stem)
    save_json(out / 'sfx_placed.json', dict(events=a.events, fps=E['fps'], frame_start=E['frame_start'], duration=E['duration'],
                                            placed=placed, merges=merges, dropped=dropped))
    book.save(out)
    pk = 20 * np.log10(np.abs(stem).max() + 1e-12)
    print(f'摆了 {len(placed)} 个音效（{len(bank)} 种），合并 {len(merges)} 处，不放 {len(dropped)} 处；分轨峰值 {pk:.1f} dBFS')
    for m in merges[:8]:
        print(f"  合并 {mmss(m['at'])}：留 {m['keep']}，并掉 {m['drop']}（相距 {m['gap_ms']} 毫秒）")
    for d in dropped[:6]:
        print(f"  不放 {mmss(d['t'])} {d['sound']}：{d['why']}")
    if len(dropped) > 6:
        print(f'  ……不放的一共 {len(dropped)} 处')
    for p in placed:
        if p['role'] == 'key':
            print(f"  关键 {p['id']:8} {p['sound']:14} 第 {p['frame']:.0f} 帧（{p['t']:.3f} 秒） ← {Path(p['file']).name[:60]} 入点 {p['file_in']:.2f}")
    print('输出：', rel(out / 'work' / 'sfx.wav'), rel(out / 'sfx_placed.json'))


if __name__ == '__main__':
    main()
