"""看一眼四重奏要用的东西齐不齐：配置、几个 Python 环境、模型、ffmpeg、本机音效库、索引、下载设置、现在有没有重任务在跑。

  sq.py doctor

只读不写，不联网（模型只看 Hugging Face 的本地缓存在不在）。"""
import json, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import cfg, section, expand, libraries, index_dir, has_weights, hf_cached  # noqa: E402
try:
    from lib_index import heavy_jobs  # noqa: E402
except ImportError:                    # numpy 还没装：体检照样要能跑，才能告诉你缺什么
    heavy_jobs = None

NEED = {                               # main、tts 两份和 requirements.txt 对着写；music 用 ACE-Step 自己的环境
    'main': ['numpy', 'scipy', 'soundfile', 'matplotlib', 'torch', 'transformers'],
    'tts': ['numpy', 'scipy', 'soundfile', 'mlx', 'mlx_audio', 'mlx_whisper'],
    'music': ['numpy', 'soundfile', 'scipy', 'matplotlib', 'torch'],
}
rows = []


def row(ok, what, note=''):
    rows.append(('✅' if ok is True else ('⚠️' if ok is False else 'ℹ️'), what, note))


def model_row(have, what, name):
    """模型没下不算毛病：第一次用到时会自己下。"""
    row(True if have else None, what, name + ('' if have else '（本机还没有，第一次用时自己下载）'))


def main():
    C = cfg()
    row(None, '配置文件', C['_path'])
    for k, mods in NEED.items():
        py = expand(C.get('python', {}).get(k, 'python3'))
        exe = shutil.which(py) or (py if Path(py).exists() else None)
        if not exe:
            row(False, f'Python（{k}）', f'找不到 {py}'); continue
        code = ('import importlib.util as u, sys; print("%d.%d" % sys.version_info[:2], sys.version_info >= (3, 11), '
                '",".join(m for m in sys.argv[1:] if u.find_spec(m) is None))')
        r = subprocess.run([exe, '-c', code, *mods], capture_output=True, text=True, timeout=60)
        ver, new, miss = (r.stdout.strip() + '  ').split(' ')[:3]
        how = '按 ACE-Step 自己的说明装' if k == 'music' else '照 requirements.txt 装'
        row(new == 'True' and not miss, f'Python（{k}）', py + (f'；是 {ver}，要 3.11 以上' if new == 'False' else '')
            + (f'；缺 {miss}（{how}）' if miss else '') + ('' if ver else '；跑不起来'))
    sfx = expand(C.get('python', {}).get('sfx_gen', 'mlx-speech'))
    row(bool(shutil.which(sfx) or Path(sfx).exists()), '本地生成音效的命令（sfx_gen）', sfx)
    for t in ('ffmpeg', 'ffprobe'):
        row(bool(shutil.which(t)), t, shutil.which(t) or '没装')
    # 模型
    clap = section('clap').get('model', 'laion/larger_clap_general'); model_row(hf_cached(clap), 'CLAP 检索模型', clap)
    V = section('voice')
    for k in ('model', 'design_model', 'whisper'):
        if V.get(k):
            model_row(hf_cached(V[k]), f'配音 {k}', V[k])
    ref = expand(V.get('ref_audio', ''))
    row(True if ref and Path(ref).exists() else None, '克隆用的参考音', ref or '没填（只能用 --design 给角色设计声音）')
    sfxm = section('sfx_gen').get('model', 'appautomaton/openmoss-sound-effect-mlx'); model_row(hf_cached(sfxm), '本地音效模型', sfxm)
    M = section('music'); root = Path(expand(M.get('acestep_root', '~/ACE-Step-1.5')))
    ck = root / 'checkpoints'
    if root.exists():
        for k in ('model', 'lm'):
            if M.get(k):
                model_row(has_weights(ck / M[k]), f'ACE-Step {k}', str(ck / M[k]))
    else:
        row(False, 'ACE-Step', f'{root} 不存在：先照 ACE-Step 1.5 的说明装好')
    # 本机库
    for L in libraries():
        p = Path(L['path'])
        if not p.exists():
            row(False, f"本机库 {L['name']}", f'{p} 不存在'); continue
        n = sum(1 for _ in p.rglob('*') if _.suffix.lower() in ('.wav', '.mp3', '.flac', '.aif', '.aiff', '.ogg', '.m4a'))
        note = f'{n} 个声音文件；许可：{L.get("license", "没写")}'
        if L.get('db'):
            db = p / L['db']
            note += f"；描述库 {L['db']} {'在' if db.exists() and db.stat().st_size else '是空的或不在'}"
        row(n > 0, f"本机库 {L['name']}", note)
    # 索引
    d = index_dir(); mp = d / 'index_meta.json'
    if mp.exists():
        meta = json.loads(mp.read_text(encoding='utf-8'))
        files = meta.get('files', meta) if isinstance(meta, dict) else meta
        row(True, '检索索引', f"{d}：{len(files)} 个文件，更新于 {time.strftime('%Y-%m-%d %H:%M', time.localtime(mp.stat().st_mtime))}")
    else:
        row(False, '检索索引', f'{d} 里还没有：先跑 sq.py index')
    # 下载
    D = section('download')
    row(None, '网上下载', f"许可只收 {D.get('licenses')}；维基联系方式 {'已填' if D.get('contact', '').strip() else '没填（维基共享资源用不了）'}；"
                       f"下载到 {expand(section('paths').get('downloads', ''))}")
    busy = heavy_jobs() if heavy_jobs else []
    row(None if not busy else False, '现在的重任务', ('没有' if heavy_jobs else '装好 numpy 才查得了') if not busy else '；'.join(b[:80] for b in busy))
    w = max(len(r[1]) for r in rows)
    for m, what, note in rows:
        print(f'{m} {what:<{w}}  {note}')
    bad = sum(1 for r in rows if r[0] == '⚠️')
    print(f'\n{bad} 项要看一下' if bad else '\n都齐了')


if __name__ == '__main__':
    main()
