"""本地生成音效（MOSS-SoundEffect，MLX 版，Apache-2.0）：库里找不到、又不需要特别真实的声音用它。

  sq.py sfxgen --text "电水壶跳闸，咔哒一声，水的咕嘟声慢慢停下" --sec 4 --seeds 7,8,9 --out sound/gen/kettle

- 中文描述可以直接用；写清声源、动作、质感、远近，比如「近处」「木桌上」「隔着玻璃」。
- 每个种子出一条候选：<out>/<名字>_s<种子>.wav（24 kHz 单声道，模型原样），旁边写 .source.json（本地生成、模型、许可、描述、种子），
  授权表会自动读到它。生成的声音也可以放进一个本机库目录，再跑 sq.py index，就能和录音一起检索。
- 第一次用会自己下载模型（一共约 6 GB）。很吃显卡（M3 Max 上 4 秒的声音约 4 秒；第一次加载模型要多花十几秒），跑之前先看有没有别的重任务。
- 用在不需要特别真实的地方；真实空间里的关键动作，优先用录音。"""
import argparse, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import section, cfg, expand, rel, hf_cached, offline_or_download  # noqa: E402
from ledger import write_sidecar  # noqa: E402
from lib_index import heavy_jobs  # noqa: E402


CODEC = 'appautomaton/openmoss-audio-tokenizer-mlx'      # 把模型的输出变回声音要用，mlx-speech 会和主模型一起下


def main():
    ap = argparse.ArgumentParser(description='本地生成音效（MOSS-SoundEffect）')
    ap.add_argument('--text', required=True, help='描述（中文可以）')
    ap.add_argument('--sec', type=float, default=float(section('sfx_gen').get('seconds', 4)))
    ap.add_argument('--seeds', default='7', help='逗号分隔，每个种子一条候选')
    ap.add_argument('--out', required=True, help='输出目录（最后一级也当文件名前缀）')
    ap.add_argument('--force', action='store_true', help='有别的重任务也照样跑')
    a = ap.parse_args()
    busy = heavy_jobs()
    if busy and not a.force:
        sys.exit('机器上有重任务在跑，先不生成：\n  ' + '\n  '.join(b[:120] for b in busy) + '\n（确定要跑加 --force）')
    exe = expand(cfg().get('python', {}).get('sfx_gen', 'mlx-speech'))
    model = section('sfx_gen').get('model', 'appautomaton/openmoss-sound-effect-mlx')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); stem = out.name
    missing = [m for m in (model, CODEC) if not hf_cached(m)]
    offline_or_download(missing)
    for s in [int(x) for x in a.seeds.split(',') if x]:
        dst = out / f'{stem}_s{s}.wav'; t = time.time()
        cmd = [exe, 'tts', '--model', 'moss-sound-effect', '--text', a.text, '--duration-seconds', f'{a.sec:g}', '--seed', str(s), '-o', str(dst)]
        # 要下载的那一次不收 stderr，让下载的进度条直接显示出来
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None if missing else subprocess.PIPE, text=True)
        err = r.stderr or ''; missing = []
        if r.returncode != 0 or not dst.exists():
            print(r.stdout[-800:], err[-1500:]); sys.exit(f'生成失败（种子 {s}）')
        rt = [l for l in (r.stdout + err).splitlines() if 'Runtime' in l]
        write_sidecar(dst, origin='本地生成', model=f'MOSS-SoundEffect（{model}）', author='本地生成（模型输出）', url='',
                      license='Apache-2.0（模型许可）', license_note='本机生成；模型卡没写生成音频的权利归属，按自制素材记录', credit=False,
                      prompt=a.text, seed=s, seconds=a.sec, generated=time.strftime('%Y-%m-%d %H:%M'))
        print(f'{rel(dst)}  {time.time() - t:.1f} 秒  {rt[-1].strip() if rt else ""}', flush=True)


if __name__ == '__main__':
    main()
