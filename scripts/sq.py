#!/usr/bin/env python3
"""四重奏的总入口：按子命令挑对的 Python（配置里 [python] 那几项），再去跑对应的脚本。

  python3 scripts/sq.py doctor                    看配置、模型、工具齐不齐
  python3 scripts/sq.py index [--limit 30]        给本机音效库建索引
  python3 scripts/sq.py search --en "kettle switch click" --zh "电水壶跳闸的咔哒" --png 候选.png
  python3 scripts/sq.py events  …                 检查事件表、从时间线生成事件
  python3 scripts/sq.py place   …                 按帧摆音效 → work/sfx.wav
  python3 scripts/sq.py amb     …                 环境声（隔玻璃、距离、房间、跟剪辑点）→ work/amb.wav
  python3 scripts/sq.py mix     …                 四层混音 → stems/ 四条分轨、mix.wav、体检报告、来源与授权表
  python3 scripts/sq.py fetch   …                 从 Openverse、维基共享资源下载 CC0 / CC BY 的声音
  python3 scripts/sq.py voice   …                 本地配音（Qwen3-TTS，多遍 + Whisper 挑最准的）
  python3 scripts/sq.py music   …                 本地配乐（ACE-Step）+ 去哨音 + 轻母带
  python3 scripts/sq.py sfxgen  …                 本地生成音效（MOSS-SoundEffect）
  python3 scripts/sq.py despur in.wav out.wav     单独去哨音
每个子命令都能加 -h 看参数。"""
import os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import cfg, expand  # noqa: E402

CMDS = {
    'index': ('lib_index.py', 'main'), 'search': ('search.py', 'main'), 'events': ('events.py', 'main'),
    'place': ('place_sfx.py', 'main'), 'amb': ('ambience.py', 'main'), 'mix': ('mix.py', 'main'),
    'fetch': ('fetch.py', 'main'), 'voice': ('gen_voice.py', 'tts'), 'music': ('gen_music.py', 'music'),
    'sfxgen': ('gen_sfx.py', 'main'), 'despur': ('despur.py', 'main'), 'doctor': ('doctor.py', None),      # 体检用现在这个 Python 跑：配置里的还没装好时也能说清缺什么
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help') or sys.argv[1] not in CMDS:
        print(__doc__); sys.exit(0 if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help') else 2)
    script, which = CMDS[sys.argv[1]]
    py = expand(cfg().get('python', {}).get(which) or 'python3') if which else sys.executable
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    env.setdefault('SICHONGZOU_CONFIG', cfg()['_path'])
    sys.exit(subprocess.call([py, str(HERE / script), *sys.argv[2:]], env=env))


if __name__ == '__main__':
    main()
