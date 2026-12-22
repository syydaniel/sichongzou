"""来源与授权账本：每一个用到的声音来自哪、谁做的、什么许可、用在第几秒。

一个声音文件的来源按这个顺序找：
  1. 文件旁边的 <文件名>.source.json（下载器、本地生成的脚本写的）；
  2. 落在 config 里某个 [[library]] 的目录下 → 本机库，许可取那个库的写法；
  3. 都没有 → 「来源不明」，体检报告里单独列出来，不进成片。
每一步（摆音效、环境声、配音、配乐）把用到的写成 <sound>/sources/<层>.json，混音时合成一张 来源与授权.csv。"""
import csv, json
from pathlib import Path

from common import libraries, save_json

ORIGIN = ('本地生成', '本机库', '网上下载', '处理自', '代码合成', '来源不明')


def sidecar(path):
    return Path(str(path) + '.source.json')


def write_sidecar(path, **info):
    """给下载或生成的文件写一份来源说明。info：origin, author, url, license, license_url, credit, attribution, model, prompt …"""
    save_json(sidecar(path), info)


def source_of(path):
    if str(path).startswith('synth:'):
        return dict(origin='代码合成', license='自制', license_note='代码合成的极轻垫底或提示音（不是录音）', credit=False, model=str(path))
    p = Path(path)
    sc = sidecar(p)
    if sc.exists():
        d = json.loads(sc.read_text(encoding='utf-8'))
        d.setdefault('origin', '网上下载')
        return d
    rp = str(p.resolve())
    for L in libraries():
        root = str(Path(L['path']).resolve())
        if rp.startswith(root + '/'):
            return dict(origin='本机库', lib=L['name'], author=L.get('author', ''), url='', license=L.get('license', ''),
                        license_note=L.get('license_note', ''), credit=bool(L.get('credit', False)))
    return dict(origin='来源不明', license='', license_note='找不到来源说明：不进成片，先补来源', credit=False)


class Book:
    """一层的账本：add(文件, 用在第几秒, 备注)；同一个文件多次使用合成一行。"""

    def __init__(self, layer):
        self.layer = layer; self.rows = {}

    def add(self, path, at=None, note='', **extra):
        k = str(path)
        if k not in self.rows:
            src = dict(source_of(path))
            # 来源说明里也可能有 note（比如素材怎么处理过）、甚至 layer、file：合并成一列备注，层和文件以这里为准
            notes = [n for n in (note, src.pop('note', ''), extra.pop('note', '')) if n]
            src.pop('layer', None); src.pop('file', None); src.pop('used_at', None)
            row = {**src, **extra}
            row.update(layer=self.layer, file=k, used_at=[], note='；'.join(dict.fromkeys(str(n) for n in notes)))
            self.rows[k] = row
        if at is not None:
            self.rows[k]['used_at'].append(round(float(at), 3))
        return self.rows[k]

    def save(self, sound_dir):
        return save_json(Path(sound_dir) / 'sources' / f'{self.layer}.json', list(self.rows.values()))


COLS = ['编号', '层', '文件', '来源', '库或模型', '作者', '原网页', '许可', '许可要点', '要不要署名', '用在第几秒', '备注']
LAYER_CN = {'vo': '人声', 'music': '配乐', 'sfx': '音效', 'amb': '环境声'}


def merge_csv(sound_dir, out=None):
    """把 sources/*.json 合成 来源与授权.csv，返回 (行, 各来源计数, 要署名的)。"""
    d = Path(sound_dir) / 'sources'; rows = []
    for layer in ('vo', 'music', 'sfx', 'amb'):
        p = d / f'{layer}.json'
        if p.exists():
            rows += json.loads(p.read_text(encoding='utf-8'))
    out = Path(out or Path(sound_dir) / '来源与授权.csv')
    count, credits = {}, []
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(COLS)
        for i, r in enumerate(rows):
            ts = r.get('used_at', [])
            when = '、'.join(f'{t:.2f}' for t in ts[:12]) + (f' 等 {len(ts)} 处' if len(ts) > 12 else '')
            count[r['origin']] = count.get(r['origin'], 0) + 1
            if r.get('credit'):
                credits.append(r)
            w.writerow([f'{i + 1:03d}', LAYER_CN.get(r['layer'], r['layer']), r['file'].replace(str(Path.home()), '~'), r['origin'],
                        r.get('lib') or r.get('model') or r.get('site', ''), r.get('author', ''), r.get('url', ''), r.get('license', ''),
                        r.get('license_note', ''), '要' if r.get('credit') else '不要', when, r.get('note', '')])
    return rows, count, credits
