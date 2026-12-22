# 四重奏 Sichongzou

<!-- series:head 由 syydaniel/skills 生成，请到那边改 -->
<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/syydaniel/syydaniel/main/assets/banner/sichongzou-dark.svg"><img src="https://raw.githubusercontent.com/syydaniel/syydaniel/main/assets/banner/sichongzou-light.svg" width="100%" alt="四重奏：给没有声音的画面配上四层声音"></picture>
<!-- /series:head -->

一个 Claude Code 用的 skill，给没有声音的视频配上人声、配乐、音效和环境声。

[![四重奏那期视频里的画面，下面是四条声音轨道](.github/preview.jpg)](https://www.bilibili.com/video/BV1YcCNzFEpi/)

最近老有人在评论区问视频里的声音是怎么弄的，这套就是我自己平时的配法。图里那期视频讲的也是它，快结尾有一段雨后的早晨，那段的声音就是用它配的。

AI 听不见声音，所以配乐比人声低多少、音效刺不刺耳、咔哒声和画面差几帧，这些都让脚本去量。要我自己看和听的有四回：先看稿子，再听配乐，然后是前三分钟，最后是成片。

有几件事，我也是做了好多条视频才改过来的：

- 先把人声定下来，再去想音乐。以前我总是先找一首好听的歌从头铺到尾，后来发现大家记住了那首歌，我说了什么反而没人记得。
- 人声不要拉快。以前为了对上画面会拉快一点点，单听一句没事，整条听下来有股电音味。现在宁可改画面。
- 音效差五帧以内基本听不出来，差到十帧就很别扭了。
- 环境声只给有真实空间的镜头，满屏是字的时候空着就好。雨声风声也别用代码合成，一听就假。

## 安装

目前只能在苹果芯片的 Mac 上跑。先装好 ffmpeg 和 uv（`brew install ffmpeg uv`），Mac 自带的 Python 太旧，下面会用 uv 单独装一个 3.12。

```bash
curl -fsSL https://raw.githubusercontent.com/syydaniel/skills/main/install.sh | bash -s -- sichongzou
cd ~/.claude/skills/sichongzou
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp config.example.toml config.toml
.venv/bin/python scripts/sq.py doctor
```

`config.toml` 要填几个路径，还有一段你自己的录音，用来克隆声音。`[python]` 下面的 main 和 tts，都填刚装好的 `.venv/bin/python` 的完整路径。做配乐的 ACE-Step 1.5 和生成音效的 mlx-speech 要另外装。

`doctor` 会列出还缺什么，嫌麻烦就让 Claude Code 照着单子帮你装。

都齐了以后，在 Claude Code 里把视频和稿子发过去，说「用四重奏给这段画面配声音」。

## 音效从哪来

仓库里一个音效文件都没有，要用你自己硬盘里的。先让它把你的音效库过一遍，之后描述一句想要的声音，它会挑出最像的几个：

```bash
.venv/bin/python scripts/sq.py index
.venv/bin/python scripts/sq.py search --zh "老式电水壶跳闸的咔哒" --en "electric kettle switch click" --png 候选.png
```

真正拿去找的是 `--en` 那句，`--zh` 只是留个记号。我拿五十条试过，用中文找只对了一条，换成英文能对二十条左右。平时你说中文就行，Claude 会先翻好。

硬盘里没有的，它会在本机生成一个，或者去 Openverse 和维基共享资源下载可以商用的。每个声音的作者和许可都会记到一张表里，发视频的时候照着写。

如果用到达芬奇自带的 Fairlight 音效，按它的许可，成片也得在达芬奇里出。

## 最后会拿到什么

四条分开的音轨、一版混好的声音、一份体检报告和那张来源表，都在 `sound/` 里。哪里不合格，报告上会写清楚是第几秒、哪个声音。

哪一秒放什么声音，都写在一张事件表里。想看看怎么写，可以翻 [`examples/雨夜赶稿`](examples/雨夜赶稿)，21 秒，七个镜头。里面用到的音效来自我自己的音效库，所以拿下来不能直接跑，只能照着写。

## 用到的模型

都在自己电脑上跑，第一次用到哪个就下哪个。找音效的不到 1 GB，生成音效的约 6 GB，配乐那套最大，三十多 GB。

| 干什么 | 模型 | 许可 |
| --- | --- | --- |
| 配音 | Qwen3-TTS 1.7B（MLX 版） | Apache-2.0 |
| 听写，挑念得最准的一遍 | whisper-large-v3-turbo（MLX 版） | MIT |
| 配乐 | ACE-Step 1.5 | MIT |
| 找音效 | laion/larger_clap_general | Apache-2.0 |
| 生成音效 | MOSS-SoundEffect（MLX 版） | Apache-2.0 |

<!-- series:foot 由 syydaniel/skills 生成，请到那边改 -->
讲它的视频在 B 站：[同一段画面，四层声音是怎么配的](https://www.bilibili.com/video/BV1YcCNzFEpi/)。

我做视频用的其他 skill 都放在[这里](https://github.com/syydaniel/skills)。

<sub>In English: adds voice, music, sound effects and ambience to a silent video, with every effect placed on its frame. The docs are in Chinese.</sub>
<!-- /series:foot -->

## 许可

MIT。去哨音、环境声分层和混音那几段脚本，是从我另一个 skill [剧组](https://github.com/syydaniel/juzu)里搬过来重写的。

克隆声音请只用你自己的，或者本人同意过的。
