"""给本机音效库建索引：每个文件算 CLAP 向量（「听起来像什么」），同时量起音、3 kHz 以上占比、长度。

  sq.py index                     按 config.toml 里的 [[library]] 全部建（已建过、没改过的文件跳过）
  sq.py index --limit 30          每个库只取前 30 个文件（先拿小样测通）
  sq.py index --libs fairlight    只建某几个库（逗号分隔）
  sq.py index --if-idle           机器上有重任务（Blender、ACE-Step、配音模型）在跑就先不建，直接退出
  sq.py index --features-only     向量不动，只重算测量（改了 features.py 以后用，不用显卡）

索引存在 config 的 paths.index_dir（默认 ~/.cache/sichongzou）：
  index_meta.json   每个文件一条：库、路径、描述、长度、起音、高频占比、各窗口的起点
  index_emb.npy     每个窗口一行 512 维向量（float16，已归一化）
  index_win.npy     每个窗口属于第几个文件、从第几秒开始

长文件按 10 秒一个窗口取向量（最多 max_windows 个，均匀铺满全长），检索时取最像的那个窗口，
所以能告诉你「这条 3 分钟的雨声里，第 84 秒那段最像」。
索引只在你自己的电脑上生成，技能里不带任何音效文件和索引。"""
import argparse, json, os, re, sqlite3, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AUDIO_EXT, SR, cfg, section, libraries, index_dir, read_audio, rel, hf_cached, offline_or_download  # noqa: E402
import features  # noqa: E402

HEAVY = (r'Blender -b|blender -b|Blender --background|acestep|ACE-Step|qwen|Qwen3|mlx_audio|mlx-speech|mlx_whisper'
         r'|gen_vo|gen_voice|gen_beds|gen_music|tts\.py|minimax-music|mm_run|remotion render|x265')


def heavy_jobs():
    """机器上正在跑的重任务（后台渲染、音乐模型、配音模型）。作者开着的 Blender 界面不算。"""
    out = subprocess.run(['pgrep', '-fl', HEAVY], capture_output=True, text=True).stdout.strip().splitlines()
    me = str(os.getpid())
    return [l for l in out if not l.startswith(me + ' ') and 'pgrep' not in l and 'lib_index' not in l]


def wait_idle(what, every=10, say=60):
    """--wait：机器上有重任务就排队。每 every 秒看一次，连着两次都空着才开始；每 say 秒（或者在等的任务变了）打印一次在等谁。"""
    t0 = time.time(); waited = False; last = (None, 0.0)
    while True:
        busy = heavy_jobs()
        if not busy and waited:                # 渲染一镜接一镜时中间会空一两秒：再等一次还空着才算真空了
            time.sleep(every); busy = heavy_jobs()
        if not busy:
            if waited:
                print(f'{time.strftime("%H:%M:%S")} 重任务都跑完了（排队 {(time.time() - t0) / 60:.1f} 分钟），开始{what}', flush=True)
            return
        names = '；'.join(re.sub(r'^\d+\s+(\S*/)?', '', b)[:72] for b in busy)
        if names != last[0] or time.time() - last[1] >= say:
            print(f'{time.strftime("%H:%M:%S")} 显卡在忙：{names}\n         {what}先排队', flush=True)
            last = (names, time.time())
        waited = True; time.sleep(every)


def tokens(*texts):
    s = ' '.join(t for t in texts if t).lower()
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s)
    return sorted(set(w for w in re.split(r'[^a-z0-9]+', s) if len(w) > 1 and not w.isdigit()))


def fairlight_desc(L):
    """Fairlight 库自带的 SoundLib.db（只读打开）：文件名 → 描述、分类。"""
    p = L.get('db')
    if not p:
        return {}
    p = Path(L['path']) / p
    if not p.exists() or p.stat().st_size == 0:
        print(f'  提示：{p} 不存在或是空文件，跳过描述', file=sys.stderr)
        return {}
    out = {}
    try:
        c = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
        for fn, desc, cat in c.execute('select filename, description, category from FLAssetBaseClip'):
            out[fn] = ' '.join(x for x in (desc, cat) if x)
    except sqlite3.Error as e:
        print(f'  读不了 {p}：{e}', file=sys.stderr)
    return out


def sidecar_urls(L):
    """库旁边的来源表（tsv，某一列是下载网址）：文件名 → 原网址。网址里有 filename= 的按它配对。"""
    p = L.get('sidecar')
    if not p or not (Path(L['path']) / p).exists():
        return {}
    out = {}
    for line in (Path(L['path']) / p).read_text(errors='ignore').splitlines():
        for col in line.split('\t'):
            if col.startswith('http'):
                m = re.search(r'filename=([^&]+)', col)
                key = m.group(1) if m else col.rstrip('/').split('/')[-1].split('?')[0]
                out[key.lower()] = col
    return out


def scan(L, limit=None):
    root = Path(L['path'])
    if not root.exists():
        print(f'  库 {L["name"]} 的目录不存在：{root}', file=sys.stderr)
        return []
    files = []
    for dp, dns, fns in os.walk(root, followlinks=True):
        dns[:] = sorted(d for d in dns if not d.startswith('.'))
        for f in sorted(fns):
            if f.lower().endswith(AUDIO_EXT) and not f.startswith('._'):
                files.append(Path(dp) / f)
    return files[:limit] if limit else files


def windows(dur, win, max_win):
    if dur <= win:
        return [0.0]
    k = min(max_win, int(np.ceil(dur / win)))
    return [round(float(x), 3) for x in np.linspace(0, dur - win, k)]


class Clap:
    def __init__(self):
        c = section('clap'); name = c.get('model', 'laion/larger_clap_general')
        offline_or_download([] if hf_cached(name) else [name])
        import torch
        from transformers import ClapModel, ClapProcessor
        dev = c.get('device', 'auto')
        self.dev = ('mps' if torch.backends.mps.is_available() else 'cpu') if dev == 'auto' else dev
        self.torch = torch
        self.proc = ClapProcessor.from_pretrained(name)      # 小文件先下，权重最后下：权重在，就说明都下全了
        self.model = ClapModel.from_pretrained(name).eval().to(self.dev)

    @staticmethod
    def _vec(out):
        t = out if hasattr(out, 'shape') else out.pooler_output
        t = t / t.norm(dim=-1, keepdim=True)
        return t.detach().float().cpu().numpy()

    def audio(self, clips):
        """clips：若干段 48 kHz 单声道 float（每段 ≤10 秒，短的由处理器重复补齐）。"""
        inp = self.proc(audio=[c.astype(np.float32) for c in clips], sampling_rate=SR, return_tensors='pt')
        with self.torch.no_grad():
            return self._vec(self.model.get_audio_features(**{k: v.to(self.dev) for k, v in inp.items()}))

    def text(self, texts):
        inp = self.proc(text=list(texts), return_tensors='pt', padding=True)
        with self.torch.no_grad():
            return self._vec(self.model.get_text_features(**{k: v.to(self.dev) for k, v in inp.items()}))


def load_index(d=None):
    d = Path(d or index_dir())
    mp = d / 'index_meta.json'
    if not mp.exists():
        return [], np.zeros((0, 512), np.float16), np.zeros((0, 2), np.float32)
    meta = json.loads(mp.read_text())
    return meta, np.load(d / 'index_emb.npy'), np.load(d / 'index_win.npy')


def save_index(meta, emb, win, d=None):
    d = Path(d or index_dir())
    tmp = d / '_tmp'; tmp.mkdir(exist_ok=True)
    np.save(tmp / 'index_emb.npy', emb.astype(np.float16)); np.save(tmp / 'index_win.npy', win.astype(np.float32))
    (tmp / 'index_meta.json').write_text(json.dumps(meta, ensure_ascii=False))
    for n in ('index_emb.npy', 'index_win.npy', 'index_meta.json'):
        os.replace(tmp / n, d / n)
    tmp.rmdir()


def main():
    ap = argparse.ArgumentParser(description='给本机音效库建 CLAP 索引')
    ap.add_argument('--limit', type=int, help='每个库只取前 N 个文件（小样）')
    ap.add_argument('--libs', help='只建这些库（逗号分隔，名字见 config 的 [[library]] name）')
    ap.add_argument('--if-idle', action='store_true', help='有重任务在跑就退出')
    ap.add_argument('--rebuild', action='store_true', help='不管有没有改过，全部重算')
    ap.add_argument('--features-only', action='store_true', help='向量不动，只重算起音、高频占比、长度、类别（改了 features.py 以后用）')
    a = ap.parse_args()

    if a.features_only:
        meta, emb, win = load_index()
        t0 = time.time()
        for n, m in enumerate(meta):
            try:
                x = read_audio(m['path'], SR, mono=True, t=float(section('clap').get('max_decode_s', 1200)))
                m.update(features.measure(x, SR))
            except Exception as e:  # noqa: BLE001
                print(f'  读不了 {m["rel"]}：{e}', file=sys.stderr)
            if (n + 1) % 100 == 0:
                print(f'  {n + 1}/{len(meta)}  {time.time() - t0:.0f} 秒', flush=True)
        save_index(meta, emb, win)
        kinds = {}
        for m in meta:
            kinds[m.get('kind')] = kinds.get(m.get('kind'), 0) + 1
        print(f'重算了 {len(meta)} 个文件的测量，用时 {time.time() - t0:.0f} 秒；类别 {kinds}')
        return
    busy = heavy_jobs()
    if busy:
        print('机器上有重任务在跑：\n  ' + '\n  '.join(b[:120] for b in busy))
        if a.if_idle:
            sys.exit('先不建全库（--if-idle）。等它们跑完再来，或者先用 --limit 建小样。')
    c = section('clap'); WIN = float(c.get('window_s', 10)); MAXW = int(c.get('max_windows', 24)); BATCH = int(c.get('batch', 16))
    MAXD = float(c.get('max_decode_s', 1200))
    libs = libraries()
    if a.libs:
        want = set(a.libs.split(',')); libs = [L for L in libs if L['name'] in want]
    if not libs:
        sys.exit('配置里没有 [[library]]（或 --libs 的名字不对）')

    meta, emb, win = load_index()
    old = {m['path']: i for i, m in enumerate(meta)}
    keep_meta, keep_emb, keep_win = [], [], []
    todo = []
    t_start = time.time()
    for L in libs:
        files = scan(L, a.limit)
        desc = fairlight_desc(L); urls = sidecar_urls(L)
        print(f'库 {L["name"]}：{len(files)} 个文件（{L["path"]}）')
        for f in files:
            st = f.stat(); key = str(f)
            item = dict(lib=L['name'], path=key, rel=str(f.relative_to(L['path'])), name=f.stem, size=st.st_size,
                        mtime=int(st.st_mtime), desc=desc.get(f.name, ''))
            for k, u in urls.items():
                if f.name.lower().endswith(k):
                    item['source_url'] = u
            item['tokens'] = tokens(item['rel'], item['desc'])
            i = old.get(key)
            if i is not None and not a.rebuild and meta[i].get('size') == st.st_size and meta[i].get('mtime') == int(st.st_mtime):
                rows = np.where(win[:, 0] == i)[0]
                m = {**meta[i], **{k: item[k] for k in ('lib', 'rel', 'desc', 'tokens')}}
                if 'source_url' in item:
                    m['source_url'] = item['source_url']
                keep_meta.append(m); keep_emb.append(emb[rows]); keep_win.append(np.c_[np.full(len(rows), len(keep_meta) - 1), win[rows, 1]])
            else:
                todo.append(item)
    # 别的库（这次没点名的）原样保留
    names = {L['name'] for L in libs}
    for i, m in enumerate(meta):
        if m['lib'] not in names:
            rows = np.where(win[:, 0] == i)[0]
            keep_meta.append(m); keep_emb.append(emb[rows]); keep_win.append(np.c_[np.full(len(rows), len(keep_meta) - 1), win[rows, 1]])
    print(f'要算的：{len(todo)} 个；沿用旧索引：{len(keep_meta)} 个')
    if not todo:
        save_index(keep_meta, np.concatenate(keep_emb) if keep_emb else np.zeros((0, 512)), np.concatenate(keep_win) if keep_win else np.zeros((0, 2)))
        return
    clap = Clap(); print(f'CLAP 已加载（{clap.dev}），{time.time() - t_start:.1f} 秒')
    pend_clips, pend_rows = [], []
    new_emb, new_win = [], []

    def flush():
        if pend_clips:
            new_emb.append(clap.audio(pend_clips)); new_win.extend(pend_rows)
            pend_clips.clear(); pend_rows.clear()

    for n, item in enumerate(todo):
        try:
            m = read_audio(item['path'], SR, mono=True, t=MAXD)
        except Exception as e:  # noqa: BLE001
            print(f'  读不了 {item["rel"]}：{e}', file=sys.stderr); continue
        if len(m) < SR * 0.02:
            print(f'  太短或读不出：{item["rel"]}', file=sys.stderr); continue
        item.update(features.measure(m, SR))
        starts = windows(item['dur'], WIN, MAXW); item['win'] = starts
        idx = len(keep_meta); keep_meta.append(item)
        for s in starts:
            seg = m[int(s * SR): int((s + WIN) * SR)]
            pend_clips.append(seg); pend_rows.append((idx, s))
            if len(pend_clips) >= BATCH:
                flush()
        if (n + 1) % 25 == 0 or n + 1 == len(todo):
            el = time.time() - t_start
            print(f'  {n + 1}/{len(todo)}  {el:.0f} 秒  最近：{item["rel"][:70]}', flush=True)
    flush()
    E = np.concatenate(keep_emb + new_emb) if (keep_emb or new_emb) else np.zeros((0, 512))
    W = np.concatenate(keep_win + [np.array(new_win, np.float32).reshape(-1, 2)])
    save_index(keep_meta, E, W)
    by = {}
    for x in keep_meta:
        by[x['lib']] = by.get(x['lib'], 0) + 1
    print(f'索引写好：{len(keep_meta)} 个文件、{len(W)} 个窗口 → {rel(index_dir())}；各库 {by}；用时 {time.time() - t_start:.0f} 秒')


if __name__ == '__main__':
    main()
