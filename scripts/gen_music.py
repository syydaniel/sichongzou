"""本地配乐（ACE-Step 1.5，MIT）：按段落情绪写提示词，生成，先去哨音，再做轻母带。

  sq.py music --name night --caption "Slow late-night solo piano, single notes fading in, resolving on a soft chord" \
              --dur 24 --bpm 66 --key "A minor" --seeds 4101,4102 --out sound/music [--png]
  sq.py music --events 事件表.json --out sound/music          按事件表 music.sections 每段一首（caption_en 没写就用 mood）

提示词怎么写（整理自剧组技能 juzu 的作曲经验）：
  - 描述写成一整句：中低音区、持续音的乐器（钢琴、Rhodes、大提琴、低音弦乐、圆号、暖 pad），后面自动接一句
    「beatless, slow and even, sitting under a narrator, warm close mix, mellow rounded highs, short room reverb」。
  - 「不要鼓」写进负面提示（config 的 music.negative），描述里只写 beatless：把 no drums 写进描述反而会把鼓的词带进来。
  - celesta、music box、harp、hall、airy、spacious 这类词会带出亮而散的高频和哨音，少用。
  - 一段别超过 240 秒；纯音乐 30–180 秒最好。
生成以后：
  1. despur：去掉 2.5–18 kHz 里一直不变的细线（--png 时出一张去线前后的频谱对比，片中「配乐的频谱去线」就用它）。
  2. 轻母带：30 Hz 低切、300 Hz -2 dB、2.5 kHz -3 dB（给人声让位）、8 kHz 高架 -2 dB、2:1 轻压，两遍 loudnorm 到 -20 LUFS，尾巴 3 秒淡出。
输出 <out>/<名字>_<种子>.wav（原样）、<out>/<名字>_<种子>_master.wav（去线 + 母带，混音用这个）、.source.json、参数.json。
很吃显卡：M3 Max 上 XL-SFT 50 步，30 秒的曲子约一两分钟（第一次加载模型另算）。跑之前先看有没有别的重任务。"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import section, expand, ffmpeg, rel, load_json, has_weights, offline_or_download  # noqa: E402
from ledger import write_sidecar  # noqa: E402
from lib_index import heavy_jobs  # noqa: E402

CALM = (' Beatless, slow and even in level, sitting quietly under a narrator. High-fidelity, studio-polished production:'
        ' a warm, lush, close mix with rich low-mids, mellow rounded highs and a short natural room reverb.')
LYRICS = '[Intro]\n[Instrumental]\n[soft opening]\n\n[Verse]\n[gentle theme]\n\n[Outro]\n[quiet ending]'
PRE = ('highpass=f=30,equalizer=f=300:t=q:w=1.0:g=-2,equalizer=f=2500:t=q:w=1.2:g=-3,equalizer=f=4800:t=q:w=1.0:g=-1.5,'
       'highshelf=f=8000:g=-2,lowpass=f=15000:p=1,acompressor=threshold=-22dB:ratio=2:attack=30:release=300:makeup=1')


def master(src, dst, fade=3.0):
    from common import probe_duration
    end = probe_duration(src)
    r = ffmpeg('-i', src, '-af', PRE + ',loudnorm=I=-20:TP=-2:LRA=20:print_format=json', '-f', 'null', '-')
    j = json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])
    ln = (f"loudnorm=I=-20:TP=-2:LRA=20:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}"
          f":measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    ffmpeg('-y', '-i', src, '-af', f'{PRE},{ln},afade=out:st={max(0, end - fade):.3f}:d={fade},aresample=48000', '-c:a', 'pcm_s24le', dst)


def jobs_from(a):
    if a.events:
        E = load_json(a.events); out = []
        for k, s in enumerate(E.get('music', {}).get('sections', [])):
            dur = float(s['to']) - float(s['from'])
            out.append(dict(name=s.get('name', f'm{k + 1}'), caption=s.get('caption_en') or s.get('mood', ''), dur=int(dur + 6),
                            bpm=s.get('bpm', a.bpm), key=s.get('key', a.key)))
        return out
    return [dict(name=a.name, caption=a.caption, dur=a.dur, bpm=a.bpm, key=a.key)]


def main():
    ap = argparse.ArgumentParser(description='本地配乐（ACE-Step）')
    ap.add_argument('--name', default='music'); ap.add_argument('--caption', default='')
    ap.add_argument('--events', help='按事件表的 music.sections 每段一首')
    ap.add_argument('--dur', type=int, default=30); ap.add_argument('--bpm', type=int, default=70); ap.add_argument('--key', default='C major')
    ap.add_argument('--seeds', default='4101'); ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--model'); ap.add_argument('--png', action='store_true', help='出去线前后的频谱对比图')
    ap.add_argument('--no-calm', action='store_true', help='不自动接「平缓、给旁白让路」那一句')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--wait', action='store_true', help='有重任务就排队，等它们跑完再生成')
    a = ap.parse_args()
    if a.events:
        a.events = str(Path(a.events).resolve())
    busy = heavy_jobs()
    if busy and a.wait and not a.force:
        from lib_index import wait_idle
        wait_idle('配乐'); busy = []
    if busy and not a.force:
        sys.exit('机器上有重任务在跑，先不生成：\n  ' + '\n  '.join(b[:120] for b in busy) + '\n（排队等它们跑完加 --wait；确定要现在跑加 --force）')
    M = section('music'); ROOT = expand(M.get('acestep_root', '~/ACE-Step-1.5'))
    MODEL = a.model or M.get('model', 'acestep-v15-xl-sft'); LM = M.get('lm', 'acestep-5Hz-lm-4B'); STEPS = a.steps or int(M.get('steps', 50))
    NEG = M.get('negative', 'drums, percussion, beat, vocals')
    if not Path(ROOT).is_dir():
        sys.exit(f'没找到 ACE-Step：{ROOT}。先照它的说明装好，再把位置写进 config.toml 的 [music] acestep_root')
    ck = Path(ROOT) / 'checkpoints'                     # 后四个是 ACE-Step 启动时自己要查的，缺一个它也会去下
    missing = [m for m in dict.fromkeys((MODEL, LM, 'acestep-v15-turbo', 'vae', 'Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B')) if not has_weights(ck / m)]
    if not missing:                                     # 要下载时代理得留着
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
            os.environ.pop(k, None)
    os.environ.setdefault('ACESTEP_GENERATION_TIMEOUT', '3600'); offline_or_download(missing)
    out = Path(a.out).resolve(); (out / 'raw').mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, ROOT); os.chdir(ROOT)            # ACE-Step 会在当前目录写 .cache，放到它自己的目录里
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler
    from acestep.inference import GenerationParams, GenerationConfig, generate_music
    from despur import despur
    if LM in missing:                                   # 别的它启动时自己会下，这个要另外叫它下
        from acestep.model_downloader import ensure_lm_model
        print(ensure_lm_model(LM, ck)[1], flush=True)
    t = time.time()
    dit = AceStepHandler(); print(dit.initialize_service(project_root=ROOT, config_path=MODEL, device='auto', offload_to_cpu=False))
    lm = LLMHandler(); print(lm.initialize(checkpoint_dir=os.path.join(ROOT, 'checkpoints'), lm_model_path=LM, backend='mlx',
                                           device='auto', offload_to_cpu=False, dtype=None))
    print(f'模型加载 {time.time() - t:.0f} 秒', flush=True)
    book = json.loads((out / '参数.json').read_text()) if (out / '参数.json').exists() else {}
    for J in jobs_from(a):
        cap = J['caption'] + ('' if a.no_calm else CALM)
        for seed in [int(s) for s in a.seeds.split(',') if s]:
            t0 = time.time()
            p = dict(task_type='text2music', thinking=True, caption=cap, lyrics=LYRICS, bpm=int(J['bpm']), keyscale=J['key'], timesignature='4',
                     vocal_language='unknown', duration=int(J['dur']), inference_steps=STEPS, guidance_scale=float(M.get('guidance', 5.0)), shift=3.0,
                     seed=seed, cfg_interval_start=0.2, velocity_norm_threshold=2.0, velocity_ema_factor=0.1, use_cot_caption=False,
                     lm_negative_prompt=NEG)
            r = generate_music(dit, lm, params=GenerationParams(**p),
                               config=GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format='wav32'), save_dir=str(out / 'raw'))
            tag = f"{J['name']}_{seed}"
            if not (r.success and r.audios):
                print(tag, '失败', r.status_message, flush=True); continue
            raw = out / f'{tag}.wav'; os.replace(r.audios[0]['path'], raw)
            ds = out / f'_ds_{tag}.wav'
            n, top = despur(raw, ds, str(out / f'{tag}_去线.png') if a.png else None)
            dst = out / f'{tag}_master.wav'; master(ds, dst); ds.unlink()
            write_sidecar(dst, origin='本地生成', model=f'ACE-Step 1.5（{MODEL}，{STEPS} 步）', author='本地生成（模型输出）', url='',
                          license='MIT（模型许可）', license_note='本机生成', credit=False, caption=cap, seed=seed, bpm=J['bpm'], key=J['key'],
                          spurs_removed=n)
            book[tag] = {**p, 'model': MODEL, 'lm': LM, 'seconds': round(time.time() - t0), 'spurs_removed': n, 'spurs_top': top}
            (out / '参数.json').write_text(json.dumps(book, ensure_ascii=False, indent=1))
            print(f'{tag}：{J["dur"]} 秒，用了 {time.time() - t0:.0f} 秒；去掉 {n} 条哨音（{top}）→ {rel(dst)}', flush=True)


if __name__ == '__main__':
    main()
