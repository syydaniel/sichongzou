"""本地配音（Qwen3-TTS，Apple 芯片上的 mlx 版）：同一句念几遍，Whisper 逐遍听写打分，挑最准的一遍。

  sq.py voice --lines 台词.json --out sound/vo                       克隆你自己的声音（config 的 voice.ref_audio / ref_text）
  sq.py voice --text "写完这段，就睡。" --id L1 --design "一个小机器人的声音：音色干净偏亮，语速稍慢，带一点困意" --out sound/vo
                                                                     给角色设计一个声音（VoiceDesign，不克隆任何真人）

台词文件：json 列表 [{"id": "L1", "text": "…", "design": "（可选，这句用设计的声音）"}]，或纯文本一行一句（编号自动 L1、L2…）；
也可以直接给事件表（读它的 vo）。
对口型：台词写了 mouth_frames（三维里每个字开口的帧号，配合表头 fps）或 mouth（秒，相对第一个字）时，每遍都量出每个字元音起来的时刻
（features.syllable_onsets：第一个字看元音能量，后面的字看 1–4 kHz 在字间辅音处掉下去的谷），
和开口时刻比，记下「口型差」（第二个字起每个字的起点差，台词写了 to 时再加上句尾差，取平均）；这时念满 takes 遍不提前停，
挑遍时在听写最准的那几遍里挑口型差最小的，并打印「第一个字的元音在文件第几秒」，把台词的 from 写成「第一个开口的时刻 − 这个数」就对上了。
每句最多念 takes 遍（config 的 voice.takes），听写准确率到 good_enough、句尾没被截断、念够 2 遍就停。
挑法：听写准确率最高的那几遍里（差 0.015 以内），先排除句尾被截断的（最后 20 毫秒还高于 -45 dBFS），再挑口型差最小的（有开口帧时）
或语速最接近 --rate 的。
成品不做时间拉伸（拉伸会出电音）；只在头尾各淡 4 / 30 毫秒去掉咔嗒声。
输出：<out>/<id>.wav（选中的那遍）、<out>/takes/<id>_<n>.wav（每一遍）、<out>/choice.json（每遍的听写、准确率、语速、句尾电平），
每个成品旁边写 .source.json。技能里不带任何人的声音样本：克隆用的参考音由你自己在配置里给。"""
import argparse, difflib, json, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import section, expand, save_json, rel  # noqa: E402
from features import syllable_onsets  # noqa: E402
from ledger import write_sidecar  # noqa: E402

DIG = '〇一二三四五六七八九'
CUT_DB = -45.0


def norm(s):
    s = re.sub(r'\d', lambda m: DIG[int(m.group(0))], s)
    return re.sub(r'[^\w]', '', s).lower().replace('零', '〇').replace('两', '二')


def trim(a, sr):
    idx = np.where(np.abs(a) > 0.01)[0]
    return a[max(0, idx[0] - int(0.03 * sr)): idx[-1] + int(0.25 * sr)] if len(idx) else a


def end_level(a, sr, ms=20):
    nz = np.where(np.abs(a) > 1e-4)[0]
    if not len(nz):
        return -120.0
    e = nz[-1] + 1; n = int(sr * ms / 1000)
    return round(float(20 * np.log10(np.sqrt(np.mean(a[max(0, e - n):e] ** 2)) + 1e-9)), 1)


def smooth_ends(a, sr, fin=.004, fout=.03, fcut=.09):
    a = a.copy(); nz = np.where(np.abs(a) > 1e-4)[0]
    if not len(nz):
        return a
    e = nz[-1] + 1; n = min(int((fcut if end_level(a, sr) > CUT_DB else fout) * sr), e)
    a[e - n:e] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n))).astype(a.dtype)
    m = min(int(fin * sr), len(a)); a[:m] *= np.linspace(0, 1, m).astype(a.dtype)
    return a


def pick(takes, rate=None):
    top = max(x['acc'] for x in takes)
    pool = [x for x in takes if x['acc'] >= top - 0.015]
    if all(x['end_db'] > CUT_DB for x in pool):
        pool = [x for x in takes if x['end_db'] <= CUT_DB and x['acc'] >= 0.9] or pool
    lip = lambda x: (x.get('mouth_err_ms') is None, x.get('mouth_err_ms') or 0) if 'mouth_err_ms' in x else (False, 0)
    return min(pool, key=lambda x: (x['end_db'] > CUT_DB, lip(x), abs(x['rate'] - rate) if rate else 0, -x['acc']))


def mouth_of(x, hdr):
    """三维里每个字开口的时刻（秒，相对第一个字），和这句该收住的时刻（同样相对第一个字；台词写了 to 才有）。
    台词写 mouth（秒，相对第一个字）或 mouth_frames（帧号，配合表头 fps、frame_start）。"""
    fps, f0 = float(hdr.get('fps', 24)), float(hdr.get('frame_start', 1))
    if x.get('mouth'):
        m = [float(t) for t in x['mouth']]; t_first = None
    elif x.get('mouth_frames'):
        m = [float(f) / fps for f in x['mouth_frames']]; t_first = (float(x['mouth_frames'][0]) - f0) / fps
    else:
        return None, None
    end = round(float(x['to']) - t_first, 4) if (t_first is not None and x.get('to') is not None) else None
    return [round(t - m[0], 4) for t in m], end


def lip_error(wav, sr, mouth, mouth_end=None):
    """量每个字起来的时刻和这句收住的时刻，和开口帧比：返回（各字起点、句尾、口型差毫秒）。
    口型差 = 第二个字起每个字的起点差、再加上句尾差（有 mouth_end 时），取平均；字数没量全时是 None。"""
    on, end = syllable_onsets(wav, sr, len(mouth))
    if len(on) != len(mouth) or len(mouth) < 2:
        return on, end, None
    d = [abs((t - on[0]) - m) for t, m in zip(on[1:], mouth[1:])]
    if mouth_end is not None and end is not None:
        d.append(abs((end - on[0]) - mouth_end))
    return on, end, round(1000 * float(np.mean(d)), 1)


def load_lines(a):
    if a.text:
        mouth = [float(t) for t in a.mouth.split(',')] if a.mouth else None
        return [dict(id=a.id or 'L1', text=a.text, design=a.design, mouth=mouth and [round(t - mouth[0], 4) for t in mouth], mouth_end=None)]
    p = Path(a.lines)
    if p.suffix == '.json':
        L = json.loads(p.read_text(encoding='utf-8'))
        hdr = L if isinstance(L, dict) else {}
        L = L.get('vo', L) if isinstance(L, dict) else L
        return [dict(id=x['id'], text=x['text'], design=x.get('design', a.design), **dict(zip(('mouth', 'mouth_end'), mouth_of(x, hdr))))
                for x in L]
    return [dict(id=f'L{i + 1}', text=t.strip(), design=a.design) for i, t in enumerate(p.read_text(encoding='utf-8').splitlines()) if t.strip()]


def main():
    ap = argparse.ArgumentParser(description='本地配音：多遍生成 + Whisper 挑最准的一遍')
    ap.add_argument('--lines', help='台词文件（json 或 txt）'); ap.add_argument('--text'); ap.add_argument('--id')
    ap.add_argument('--design', help='设计一个声音（VoiceDesign 的描述）；不写就克隆配置里的参考音')
    ap.add_argument('--out', required=True); ap.add_argument('--takes', type=int)
    ap.add_argument('--rate', type=float, help='目标语速（字/秒），挑遍时参考')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--wait', action='store_true', help='机器上有重任务（渲染、别的模型）在跑就排队，等它们跑完再开始')
    ap.add_argument('--rescore', action='store_true', help='不重新念：把 takes/ 里已有的几遍重新听写、打分、挑（改了挑法或开口帧以后用）')
    ap.add_argument('--mouth', help='和 --text 一起用：三维里每个字开口的时刻（秒，逗号分隔），挑口型最对得上的一遍')
    a = ap.parse_args()
    if not a.lines and not a.text:
        sys.exit('给 --lines 台词文件，或者 --text 一句')
    if a.wait and not a.rescore:
        from lib_index import wait_idle
        wait_idle('配音')
    V = section('voice'); takes_max = int(a.takes or V.get('takes', 4)); good = float(V.get('good_enough', 0.97))
    lines = load_lines(a)
    out = Path(a.out); (out / 'takes').mkdir(parents=True, exist_ok=True)
    import mlx.core as mx
    import soundfile as sf
    import mlx_whisper
    from mlx_audio.tts.utils import load_model
    wh = V.get('whisper', 'mlx-community/whisper-large-v3-turbo')
    models = {}

    def model(kind):
        if kind not in models:
            name = V.get('design_model') if kind == 'design' else V.get('model')
            t = time.time(); models[kind] = load_model(name); print(f'模型 {name} 加载 {time.time() - t:.1f} 秒', flush=True)
        return models[kind]
    ref, ref_txt = expand(V.get('ref_audio', '')), V.get('ref_text', '')
    if ref_txt and Path(expand(ref_txt)).exists():
        ref_txt = Path(expand(ref_txt)).read_text(encoding='utf-8').strip()
    cf = out / 'choice.json'
    choice = json.loads(cf.read_text(encoding='utf-8')) if cf.exists() else {}
    for L in lines:
        k, text = L['id'], L['text']
        if L.get('design'):
            m = None if a.rescore else model('design'); kw = dict(instruct=L['design'], lang_code='chinese'); who = f"VoiceDesign：{L['design']}"
        else:
            if not ref or not Path(ref).exists():
                sys.exit('没有克隆用的参考音：在 config.toml 的 [voice] 填 ref_audio（10–20 秒干净的本人录音）和 ref_text；'
                         '或者用 --design 给角色设计一个声音')
            m = None if a.rescore else model('clone'); kw = dict(ref_audio=ref, ref_text=ref_txt, lang_code='chinese'); who = '克隆配置里的参考音（本人）'
        takes = []

        def score(p, wav, sr, n, sec):
            r = mlx_whisper.transcribe(str(p), path_or_hf_repo=wh, language='zh', initial_prompt='以下是普通话的句子。')
            asr = r['text'].strip()
            acc = round(difflib.SequenceMatcher(None, norm(text), norm(asr)).ratio(), 3)
            dur = len(wav) / sr
            x = dict(take=str(p), n=n, acc=acc, asr=asr, dur=round(dur, 2), rate=round(len(norm(text)) / max(dur, 0.1), 2),
                     end_db=end_level(wav, sr), sec=sec)
            lip = ''
            if L.get('mouth'):
                on, end, err = lip_error(wav, sr, L['mouth'], L.get('mouth_end'))
                x.update(onsets=on, speech_end=end, mouth_err_ms=err, lead_s=on[0] if on else None)
                tgt = [round(t, 2) for t in L['mouth']] + ([round(L['mouth_end'], 2)] if L.get('mouth_end') is not None else [])
                got = [round(t - on[0], 2) for t in on] + ([round(end - on[0], 2)] if end is not None and L.get('mouth_end') is not None else [])
                lip = (f"  口型差 {err:.0f} 毫秒" if err is not None else f"  口型：只量到 {len(on)} 个字") + \
                      f"（字头和句尾 {' / '.join(f'{t:.2f}' for t in got)}，开口 {' / '.join(f'{t:.2f}' for t in tgt)} 秒）"
            print(f"{k} 第 {n} 遍  准确率 {acc:.2f}  {x['dur']:.2f} 秒  {x['rate']:.2f} 字/秒  句尾 {x['end_db']:.0f} dB"
                  f"{'（截断）' if x['end_db'] > CUT_DB else ''}{lip}  听写：{asr}" + (f"  [{sec} 秒]" if sec is not None else ''), flush=True)
            return x
        if a.rescore:
            old = sorted((out / 'takes').glob(f'{k}_*.wav'), key=lambda q: int(q.stem.rsplit('_', 1)[1]))
            if not old:
                sys.exit(f'{out / "takes"} 里没有 {k} 的录音，不能 --rescore')
            print(f'{k}：不重新念，把已有的 {len(old)} 遍重新打分', flush=True)
            for q in old:
                wav, sr = sf.read(q, dtype='float32')
                takes.append(score(q, wav, sr, int(q.stem.rsplit('_', 1)[1]), None))
        for n in range(0 if a.rescore else takes_max):
            done = [x for x in takes if x['acc'] >= good and x['end_db'] <= CUT_DB]
            if done and n >= 2 and not L.get('mouth'):
                break
            mx.random.seed(a.seed * 1000 + n)
            t0 = time.time()
            res = list(m.generate(text=text, **kw))
            sr = res[0].sample_rate
            wav = trim(np.concatenate([np.array(r.audio) for r in res]).astype(np.float32), sr)
            p = out / 'takes' / f'{k}_{n}.wav'; sf.write(p, wav, sr)
            takes.append(score(p, wav, sr, n, round(time.time() - t0, 1)))
        best = pick(takes, a.rate)
        wav, sr = sf.read(best['take'], dtype='float32')
        dst = out / f'{k}.wav'; sf.write(dst, smooth_ends(wav, sr), sr)
        choice[k] = dict(text=text, picked=best['n'], file=str(dst), who=who, takes=takes,
                         **({'mouth': L['mouth'], 'mouth_end': L.get('mouth_end'), 'lead_s': best.get('lead_s')} if L.get('mouth') else {}))
        write_sidecar(dst, origin='本地生成', model='Qwen3-TTS 12Hz 1.7B（mlx）', author='本地生成（' + who + '）', url='',
                      license='Apache-2.0（模型许可）', license_note='本机生成；不克隆任何他人的声音', credit=False, text=text,
                      takes=len(takes), picked=best['n'])
        print(f'{k} → 第 {best["n"]} 遍（准确率 {best["acc"]}' + (f'，口型差 {best["mouth_err_ms"]:.0f} 毫秒' if best.get('mouth_err_ms') is not None else '')
              + f'）：{rel(dst)}', flush=True)
        if L.get('mouth') and best.get('lead_s') is not None:
            print(f'{k} 第一个字在文件第 {best["lead_s"]:.3f} 秒起来：事件表里这句的 from 写成「第一个开口的时刻 − {best["lead_s"]:.3f}」', flush=True)
    save_json(cf, choice)
    print('每遍的打分在', rel(cf))


if __name__ == '__main__':
    main()
