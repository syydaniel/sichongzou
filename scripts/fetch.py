"""网上下载：只从 Openverse 和维基共享资源按需检索、下载 CC0 和 CC BY 的声音，每一条写进授权账本。

  sq.py fetch "rain on window"                       检索 Openverse，列出候选，存一份检索结果
  sq.py fetch "rain on window" --get 1,3             下载第 1、3 条（用刚才存的检索结果，不重复请求）
  sq.py fetch "thunder" --source commons             检索维基共享资源（要先在 config 的 [download] contact 填联系方式）

规矩（核对过程和出处见 reference/下载渠道核对.md）：
  - 只往下拉，不上传任何东西；User-Agent 只写程序名，不带个人信息。维基媒体要求自动程序的 User-Agent 带联系方式
    （邮箱或网址），所以碰到维基的服务器（包括 Openverse 里来源是 wikimedia_audio 的文件）时，config 里没填 contact 就不请求。
  - 许可只收 config 里 licenses 写的（默认 cc0 和 by）。BY-SA 不收：声音和画面同步算改编作品，整条视频都得按 BY-SA 发布。
    NC、ND、Sampling+ 也不收。
  - 限速：Openverse 两次请求至少隔 openverse_min_interval_s 秒（默认 2），维基至少隔 commons_min_interval_s 秒（默认 1），
    都只一个一个地请求；遇到 429 按 Retry-After 等一会儿再试一次。只取第一页，不翻页遍历，不建镜像。
  - Openverse 里来源是 freesound 的条目，给的是 128 kbps 的预览 mp3，原文件要你自己的 Freesound 账号授权。
    这类条目默认不下载（--allow-preview 才下），账本里会注明「预览」。
  - 下载的文件放进自己的目录（config 的 [paths] downloads，或 --out），不在里面运行任何东西。
  - 每个文件旁边写 <文件>.source.json：作者、原网页、许可、许可链接、要不要署名、署名句、下载日期。
    CC BY 的在混音时自动进 鸣谢.txt。用之前请回原网页再看一眼许可。
把下载目录也写成 config 里的一个 [[library]]，再跑 sq.py index，下载的声音就能和本机库一起检索。"""
import argparse, json, re, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import section, expand, save_json, rel  # noqa: E402
from ledger import write_sidecar  # noqa: E402

OV = 'https://api.openverse.org/v1/audio/'
COMMONS = 'https://commons.wikimedia.org/w/api.php'
_last = {}


def D():
    return section('download')


def ua(wiki=False):
    base = D().get('user_agent', 'sichongzou/0.1 (local sound-design script)')
    c = D().get('contact', '').strip()
    if wiki:
        if not c:
            raise SystemExit('维基媒体要求自动程序的 User-Agent 写联系方式（邮箱或网址）。在 config.toml 的 [download] contact 填好再用；'
                             '不填就只用 Openverse 里不是维基来源的条目。')
        return f'{base.rstrip()} ({c})'.replace(') (', '; ', 1) if base.rstrip().endswith(')') else f'{base} ({c})'
    return base


def wait(host):
    gap = float(D().get('commons_min_interval_s' if 'wikimedia' in host else 'openverse_min_interval_s', 2.0))
    dt = time.time() - _last.get(host, 0)
    if dt < gap:
        time.sleep(gap - dt)
    _last[host] = time.time()


def get(url, wiki=False, binary=False, max_bytes=None, retry=True):
    host = urllib.parse.urlparse(url).netloc
    wait(host)
    req = urllib.request.Request(url, headers={'User-Agent': ua(wiki), 'Accept-Encoding': 'identity',
                                               'Accept': '*/*' if binary else 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            n = int(r.headers.get('Content-Length') or 0)
            if max_bytes and n > max_bytes:
                raise SystemExit(f'文件 {n / 1e6:.1f} MB，超过上限 {max_bytes / 1e6:.0f} MB（config 的 max_file_mb）')
            data = r.read(max_bytes + 1 if max_bytes else -1)
            if max_bytes and len(data) > max_bytes:
                raise SystemExit(f'文件超过上限 {max_bytes / 1e6:.0f} MB')
            limit = {k: v for k, v in r.headers.items() if k.lower().startswith('x-ratelimit')}
            return (data if binary else json.loads(data.decode('utf-8'))), limit
    except urllib.error.HTTPError as e:
        if e.code == 429 and retry:
            s = min(120, int(e.headers.get('Retry-After') or 30)); print(f'  {host} 说请求太快了，等 {s} 秒再试一次', flush=True)
            time.sleep(s); return get(url, wiki, binary, max_bytes, retry=False)
        raise SystemExit(f'{host} 返回 {e.code}：{e.reason}')


# ---------- Openverse ----------
def ov_search(q, n, category, allowed):
    lic = ','.join(x for x in allowed if x in ('cc0', 'by', 'pdm'))
    params = dict(q=q[:200], license=lic, page_size=20)
    if category:
        params['category'] = category
    data, limit = get(OV + '?' + urllib.parse.urlencode(params))
    out = []
    for r in data.get('results', []):
        if r.get('license') not in allowed:
            continue
        src = r.get('source', '')
        out.append(dict(origin_api='Openverse', id=r['id'], title=r.get('title', ''), file_url=r.get('url', ''),
                        page=r.get('foreign_landing_url', ''), author=r.get('creator', ''), author_url=r.get('creator_url', ''),
                        license=lic_name(r.get('license'), r.get('license_version')), license_code=r.get('license'),
                        license_url=r.get('license_url', ''), credit=r.get('license') == 'by', attribution=r.get('attribution', ''),
                        source=src, provider=r.get('provider', ''), category=r.get('category', ''),
                        dur=round((r.get('duration') or 0) / 1000, 1), filetype=r.get('filetype', ''), bit_rate=r.get('bit_rate'),
                        preview=src == 'freesound', wiki=src == 'wikimedia_audio',
                        tags=[t['name'] for t in (r.get('tags') or [])][:8]))
    return out, data.get('result_count'), limit


def lic_name(code, ver):
    if code == 'cc0':
        return 'CC0 1.0'
    if code == 'pdm':
        return '公有领域标记（PDM）'
    return f'CC {str(code).upper()} {ver or ""}'.strip()


# ---------- 维基共享资源 ----------
def strip_html(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', s or '')).strip()


def commons_ok(lic, allowed):
    lic = (lic or '').lower()
    if 'sa' in lic.split('-') or 'nc' in lic or 'nd' in lic.split('-'):
        return False
    if lic == 'cc0' and 'cc0' in allowed:
        return True
    if lic.startswith('cc-by-') and 'by' in allowed:
        return True
    if lic.startswith('pd') and ('pd' in allowed or 'pdm' in allowed):
        return True
    return False


def commons_search(q, n, allowed):
    keys = 'License|LicenseShortName|LicenseUrl|AttributionRequired|Artist|Credit|UsageTerms|ObjectName'
    params = dict(action='query', format='json', generator='search', gsrsearch=f'{q} filetype:audio', gsrnamespace=6, gsrlimit=min(20, n),
                  prop='imageinfo', iiprop='url|size|mime|mediatype|extmetadata', iiextmetadatafilter=keys, maxlag=5)
    data, _ = get(COMMONS + '?' + urllib.parse.urlencode(params), wiki=True)
    out = []
    for p in sorted(data.get('query', {}).get('pages', {}).values(), key=lambda p: p.get('index', 0)):
        ii = (p.get('imageinfo') or [{}])[0]; md = {k: v.get('value') for k, v in (ii.get('extmetadata') or {}).items()}
        code = md.get('License', '')
        if not commons_ok(code, allowed):
            continue
        url = re.sub(r'\?utm_[^#]*$', '', ii.get('url', ''))
        out.append(dict(origin_api='维基共享资源', id=p.get('pageid'), title=p.get('title', ''), file_url=url, page=ii.get('descriptionurl', ''),
                        author=strip_html(md.get('Artist')), author_url='', license=md.get('LicenseShortName', code), license_code=code,
                        license_url=md.get('LicenseUrl', ''), credit=str(md.get('AttributionRequired', '')).lower() == 'true',
                        attribution=f"{strip_html(md.get('ObjectName')) or p.get('title', '')} by {strip_html(md.get('Artist'))}"
                                    f"（{md.get('LicenseShortName', code)}）{ii.get('descriptionurl', '')}",
                        source='wikimedia', provider='wikimedia', category='', dur=round(float(ii.get('duration') or 0), 1),
                        filetype=ii.get('mime', ''), bit_rate=None, preview=False, wiki=True, tags=[]))
    return out


# ---------- 下载 ----------
def safe(s):
    return re.sub(r'[^\w\-. ]+', '_', s).strip()[:80] or 'sound'


def download(c, out, allow_preview=False):
    if c['preview'] and not allow_preview:
        print(f"  跳过 {c['title']}：只有 128 kbps 预览（来源 freesound，原文件要你自己的 Freesound 账号授权）；确实要用预览加 --allow-preview")
        return None
    url = c['file_url']; ext = Path(urllib.parse.urlparse(url).path).suffix or '.' + (c.get('filetype') or 'bin').split('/')[-1]
    dst = Path(out) / ('openverse' if c['origin_api'] == 'Openverse' else 'commons') / f"{safe(c['title'])}_{str(c['id'])[:8]}{ext}"
    if dst.exists():
        print(f'  已经有了：{rel(dst)}'); return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    wiki = 'wikimedia.org' in urllib.parse.urlparse(url).netloc
    data, _ = get(url, wiki=wiki, binary=True, max_bytes=int(float(D().get('max_file_mb', 60)) * 1e6))
    dst.write_bytes(data)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=sample_rate,channels,codec_name', '-of', 'json', str(dst)],
                        capture_output=True, text=True)
    info = json.loads(pr.stdout or '{}'); st = (info.get('streams') or [{}])[0]
    write_sidecar(dst, origin='网上下载', site=c['origin_api'], source=c['source'], provider=c['provider'], title=c['title'],
                  author=c['author'], author_url=c['author_url'], url=c['page'], file_url=url, license=c['license'],
                  license_url=c['license_url'], license_note=('只是 128 kbps 预览；' if c['preview'] else '') + '用之前回原网页复核许可',
                  credit=bool(c['credit']), attribution=c['attribution'], downloaded=time.strftime('%Y-%m-%d %H:%M'),
                  bytes=len(data), duration=float((info.get('format') or {}).get('duration') or 0), sample_rate=st.get('sample_rate'),
                  codec=st.get('codec_name'))
    print(f"  下好了：{rel(dst)}（{len(data) / 1e6:.2f} MB，{st.get('codec_name')} {st.get('sample_rate')} Hz，"
          f"{float((info.get('format') or {}).get('duration') or 0):.1f} 秒）← {c['page']}")
    return dst


def main():
    ap = argparse.ArgumentParser(description='网上下载（Openverse、维基共享资源；只收 CC0 / CC BY）')
    ap.add_argument('q', help='英文检索词（两个网站都是英文标注为主）')
    ap.add_argument('--source', choices=['openverse', 'commons'], default='openverse')
    ap.add_argument('-n', type=int, default=10, help='最多列几条（每次只取第一页，最多 20）')
    ap.add_argument('--category', default='auto',
                    help='Openverse 的类别。auto（默认）：不在接口上限定（Freesound 的条目没有类别，限定了就全没了），'
                         '只在本地去掉单词发音、有声书、播客和新闻；也可以写 sound_effect、music')
    ap.add_argument('--min-dur', type=float, default=0); ap.add_argument('--max-dur', type=float, default=1e9)
    ap.add_argument('--get', help='下载第几条，逗号分隔（用上次存的检索结果）')
    ap.add_argument('--allow-preview', action='store_true', help='Freesound 来源的 128 kbps 预览也下')
    ap.add_argument('--out', help='下载目录（默认 config 的 [paths] downloads）')
    a = ap.parse_args()
    out = Path(expand(a.out or section('paths').get('downloads', '~/Music/sichongzou_downloads')))
    allowed = [x.lower() for x in D().get('licenses', ['cc0', 'by'])]
    cache = out / '_检索' / f"{a.source}_{safe(a.q)}_{a.category}.json"
    if a.get and cache.exists():
        res = json.loads(cache.read_text(encoding='utf-8'))['results']
    else:
        if a.source == 'openverse':
            res, total, limit = ov_search(a.q, a.n, None if a.category in ('auto', 'all') else a.category, allowed)
            if a.category == 'auto':
                res = [r for r in res if r['category'] not in ('pronunciation', 'audiobook', 'podcast', 'news') and not r['title'].startswith('LL-Q')]
            print(f'Openverse：「{a.q}」一共 {total} 条，这一页符合许可的 {len(res)} 条' + (f'（限速 {limit}）' if limit else ''))
        else:
            res = commons_search(a.q, a.n, allowed)
            print(f'维基共享资源：「{a.q}」符合许可的 {len(res)} 条')
        res = [r for r in res if a.min_dur <= (r['dur'] or 0) <= a.max_dur][: a.n]
        save_json(cache, dict(q=a.q, source=a.source, category=a.category, at=time.strftime('%Y-%m-%d %H:%M'), results=res))
    for i, r in enumerate(res, 1):
        flag = '预览 ' if r['preview'] else ('维基 ' if r['wiki'] else '')
        print(f"{i:2d}. {r['title'][:46]:46} {r['dur']:6.1f}s  {r['license']:12} {flag}{r['author'][:20]}  {r['page']}")
    print(f'检索结果存在 {rel(cache)}')
    if a.get:
        for k in [int(x) for x in a.get.split(',') if x.strip()]:
            if not 1 <= k <= len(res):
                print(f'  没有第 {k} 条'); continue
            c = res[k - 1]
            if c['wiki'] and not D().get('contact', '').strip():
                print(f"  跳过 {c['title']}：文件在维基媒体的服务器上，要先在 config 的 [download] contact 填联系方式"); continue
            download(c, out, a.allow_preview)


if __name__ == '__main__':
    main()
