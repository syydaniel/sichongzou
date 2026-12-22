"""用文字在本机音效库里找声音：输出前 N 个候选，加一张带波形和频谱的候选图（给 AI 自己看，再挑）。

  sq.py search --zh "老式电水壶跳闸的咔哒" --en "electric kettle switch clicking off" --en "plastic toggle switch click" \
               -n 8 --kind oneshot --png 候选_水壶.png --json 候选_水壶.json --audition 候选_水壶.wav

CLAP（larger_clap_general）是用英文训练的，中文直接检索不准，所以：
  - --zh 写原来的中文描述（只用来记录和画在图上）；
  - --en 由 AI 助手先把中文翻成英文，最好写两三种说法（声源 + 动作 + 质感），每种都会和
    「This is a sound of …」的写法一起算向量再平均；
  - 文件名、文件夹名、库里自带的描述里出现检索词，再加一点分（上限 config 的 search.keyword_weight）。
  - --raw "中文" 直接拿中文去算（只为对比效果用）。

候选图每行一个候选：左边是最像的那 10 秒的波形（橙线是建议入点），右边是同一段的频谱（3 kHz 以上亮说明偏刺）。
标题里有：得分、库、文件名、长度、起音毫秒、3 kHz 以上占比。
过滤：--kind oneshot|bed|multi（一下 / 一片 / 多下）、--min-dur、--max-dur、--max-hf、--min-attack、--libs、--exclude。

一次查好几条（模型只加载一次）：
  sq.py search --batch 检索.json --outdir 候选/
  检索.json：[{"tag": "kettle", "zh": "电水壶跳闸", "en": ["…", "…"], "kind": "oneshot", "n": 8, "max_dur": 5}, …]
  每条出 候选/<tag>.png 和 候选/<tag>.json。"""
import argparse, json, re, sys, warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, section, libraries, read_audio, write_wav, to_stereo, rel, font_prop  # noqa: E402
import features  # noqa: E402
from lib_index import Clap, load_index  # noqa: E402

STOP = set('a an the of on in at to with and or for from by is are this that sound sounds noise some very slightly into onto off up down'.split())


def qtokens(texts):
    out = []
    for t in texts:
        out += [w for w in re.split(r'[^a-z0-9]+', t.lower()) if len(w) > 2 and w not in STOP]
    return sorted(set(out))


def query_vec(clap, en, raw):
    texts = []
    for p in en:
        texts += [p, f'This is a sound of {p.rstrip(".")}.']
    texts += list(raw)
    v = clap.text(texts).mean(0)
    return v / (np.linalg.norm(v) + 1e-9)


def rank(meta, emb, win, q, qt, a):
    s = emb.astype(np.float32) @ q
    best = {}
    for k in range(len(s)):
        i = int(win[k, 0])
        if i not in best or s[k] > best[i][0]:
            best[i] = (float(s[k]), float(win[k, 1]))
    W = float(section('search').get('keyword_weight', 0.06))
    libs = set(a.libs.split(',')) if a.libs else None
    excl = [w.lower() for w in (a.exclude.split(',') if a.exclude else [])]
    rows = []
    for i, (sc, t0) in best.items():
        m = meta[i]
        if libs and m['lib'] not in libs:
            continue
        if a.kind and m.get('kind') != a.kind:
            continue
        if a.min_dur and m['dur'] < a.min_dur or a.max_dur and m['dur'] > a.max_dur:
            continue
        if a.max_hf is not None and m.get('hf3k_pct', 0) > a.max_hf:
            continue
        if a.min_attack is not None and m.get('attack_ms', 0) < a.min_attack:
            continue
        hay = (m['rel'] + ' ' + m.get('desc', '')).lower()
        if any(w in hay for w in excl):
            continue
        hit = [w for w in qt if w in m.get('tokens', []) or w in hay]
        kw = W * len(hit) / max(1, len(qt))
        rows.append(dict(score=round(sc + kw, 4), clap=round(sc, 4), kw=round(kw, 4), hits=hit, idx=i, best_t=t0))
    rows.sort(key=lambda r: -r['score'])
    return rows


def lic_of(lib):
    for L in libraries():
        if L['name'] == lib:
            return L
    return {}


def detail(m, r, win_s):
    """读最像的那一段，算建议入点（这一段里第一次响到峰值 -30 dB 的地方，提前 10 毫秒）。"""
    seg = read_audio(m['path'], SR, mono=True, ss=r['best_t'], t=win_s)
    on = features.onset_s(seg, SR)
    t_in = r['best_t'] + (max(0.0, on - 0.01) if m.get('kind') != 'bed' else 0.0)
    return seg, round(t_in, 3)


def sheet(out, rows, segs, title, win_s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fp = font_prop(); kw = dict(fontproperties=fp) if fp else {}
    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(14, 1.25 * n + 0.8), gridspec_kw=dict(width_ratios=[3, 2]), squeeze=False)
    fig.patch.set_facecolor('#111418')
    for k, (r, seg) in enumerate(zip(rows, segs)):
        aw, asp = axes[k]
        for ax in (aw, asp):
            ax.set_facecolor('#181c22'); ax.tick_params(colors='#7d8590', labelsize=7)
            for s in ax.spines.values():
                s.set_color('#2a2f37')
        nb = 1600; k = max(1, len(seg) // nb); nb = len(seg) // k
        blk = seg[: nb * k].reshape(nb, k)
        tb = (np.arange(nb) * k + k / 2) / SR + r['best_t']
        aw.fill_between(tb, blk.max(1), blk.min(1), color='#FF7A3D', lw=0)          # 每格的最大、最小值：峰值不会漏掉
        aw.plot(tb, np.sqrt((blk ** 2).mean(1)), color='#ffd2b8', lw=0.6)            # 每格的有效值
        aw.axvline(r['in'], color='#4C8DFF', lw=1.2)
        aw.set_xlim(r['best_t'], r['best_t'] + max(len(seg) / SR, 0.5)); lim = np.abs(seg).max() * 1.05 + 1e-6; aw.set_ylim(-lim, lim)
        aw.set_yticks([])
        head = (f"#{k + 1}  {r['score']:.3f}  [{r['lib']}]  {r['name'][:60]}\n"
                f"{r['dur']:.1f} 秒 · 起音 {r['attack_ms']:.0f} ms · 3k+ {r['hf3k_pct']:.1f}% · {r['kind']} · 最像的一段从 {r['best_t']:.1f} 秒起")
        aw.set_title(head, loc='left', color='#e6edf3', fontsize=8, **kw)
        if len(seg) > 1024:
            with np.errstate(divide='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                asp.specgram(seg, NFFT=1024, Fs=SR, noverlap=768, cmap='magma', vmin=-130, vmax=-30)
            asp.set_yscale('symlog', linthresh=500); asp.set_ylim(50, 16000)
            asp.axhline(3000, color='#3FD18B', lw=0.6, ls='--')
        asp.set_yticks([100, 1000, 3000, 10000]); asp.set_yticklabels(['100', '1k', '3k', '10k'])
    fig.suptitle(title, color='#e6edf3', fontsize=10, x=0.01, ha='left', **kw)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (1.25 * n + 0.8)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor()); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='用文字检索本机音效库')
    ap.add_argument('--en', action='append', default=[], help='英文描述（可写多次）；中文请先翻成英文')
    ap.add_argument('--zh', default='', help='原来的中文描述（记录用）')
    ap.add_argument('--raw', action='append', default=[], help='原样拿去算向量的文字（比如直接用中文，对比用）')
    ap.add_argument('-n', type=int, default=int(section('search').get('top', 8)))
    ap.add_argument('--libs'); ap.add_argument('--kind', choices=['oneshot', 'bed', 'multi'])
    ap.add_argument('--min-dur', type=float); ap.add_argument('--max-dur', type=float)
    ap.add_argument('--max-hf', type=float, help='3 kHz 以上占比上限（%%）')
    ap.add_argument('--min-attack', type=float, help='起音下限（毫秒）')
    ap.add_argument('--exclude', help='文件名或描述里含这些词的不要（逗号分隔）')
    ap.add_argument('--png'); ap.add_argument('--json'); ap.add_argument('--audition', help='把候选各取 3 秒排成一条试听 wav')
    ap.add_argument('--batch', help='一次查好几条：json 文件，写法见上')
    ap.add_argument('--outdir', help='--batch 的输出目录')
    a = ap.parse_args()
    meta, emb, win = load_index()
    if not meta:
        sys.exit('还没有索引：先跑 sq.py index')
    if a.batch:
        clap = Clap(); qs = json.loads(Path(a.batch).read_text(encoding='utf-8')); od = Path(a.outdir or Path(a.batch).parent)
        for qd in qs:
            b = argparse.Namespace(**{**vars(ap.parse_args([])), **{k: v for k, v in qd.items() if k not in ('tag', 'en', 'raw')}})
            b.en = qd.get('en', []); b.raw = qd.get('raw', []); b.n = qd.get('n', b.n)
            b.png = str(od / f"{qd['tag']}.png"); b.json = str(od / f"{qd['tag']}.json"); b.audition = None
            run(b, clap, meta, emb, win); print()
        return
    if not a.en and not a.raw:
        sys.exit('要给 --en（英文描述）。中文描述先翻成英文，可以写两三种说法。')
    run(a, Clap(), meta, emb, win)


def run(a, clap, meta, emb, win):
    q = query_vec(clap, a.en, a.raw)
    rows = rank(meta, emb, win, q, qtokens(a.en), a)[: a.n]
    win_s = float(section('clap').get('window_s', 10))
    segs = []
    for r in rows:
        m = meta[r['idx']]
        seg, t_in = detail(m, r, win_s); segs.append(seg)
        L = lic_of(m['lib'])
        r.update(lib=m['lib'], name=m['name'], path=m['path'], rel=m['rel'], desc=m.get('desc', ''), dur=m['dur'],
                 attack_ms=m['attack_ms'], hf3k_pct=m['hf3k_pct'], kind=m['kind'], **{'in': t_in},
                 license=L.get('license', ''), license_note=L.get('license_note', ''), source_url=m.get('source_url', ''))
        del r['idx']
    q_txt = (a.zh + '  ←  ' if a.zh else '') + ' | '.join(a.en + a.raw)
    print(f'检索：{q_txt}（索引 {len(meta)} 个文件）')
    print(f'{"#":>2} {"得分":>6} {"CLAP":>6} {"库":<13} {"长":>6} {"起音":>6} {"3k+%":>6} {"类":<7} 入点   文件')
    for k, r in enumerate(rows):
        print(f"{k + 1:>2} {r['score']:6.3f} {r['clap']:6.3f} {r['lib']:<13} {r['dur']:6.1f} {r['attack_ms']:6.0f} {r['hf3k_pct']:6.1f} "
              f"{r['kind']:<7} {r['in']:6.2f}  {r['rel'][:80]}")
    if a.png:
        sheet(a.png, rows, segs, f'检索：{q_txt}', win_s); print('候选图：', rel(a.png))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(dict(zh=a.zh, en=a.en, raw=a.raw, results=rows), ensure_ascii=False, indent=1))
        print('结果：', rel(a.json))
    if a.audition:
        parts = [np.zeros((int(0.4 * SR), 2))]
        for r in rows:
            s = read_audio(r['path'], SR, ss=max(0.0, r['in'] - 0.05), t=3.0)
            s = s / (np.abs(s).max() + 1e-9) * 0.5
            f = int(0.03 * SR); s[-f:] *= np.linspace(1, 0, f)[:, None]
            parts += [to_stereo(s), np.zeros((int(0.6 * SR), 2))]
        write_wav(a.audition, np.concatenate(parts)); print('试听条：', rel(a.audition), '（按名次，每个 3 秒）')


if __name__ == '__main__':
    main()
