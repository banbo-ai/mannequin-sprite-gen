"""안내 그림과 원화를 그림 AI에 보내 시트를 받는다. Codex CLI(codex exec)나 Antigravity CLI(agy)의 이미지 생성을 쓴다.

  python draw.py <작업 폴더> turn            여덟 방향 기준 그림 한 장. 가장 먼저 그린다
  python draw.py <작업 폴더> SE1 E1          남동쪽 1장, 동쪽 1장. 두 방향을 먼저 시험한다
  python draw.py <작업 폴더> all             아직 없는 장을 모두
  python draw.py <작업 폴더> SE1@a SE1@b     같은 장의 후보를 raw/cand 에 그린다
  python draw.py <작업 폴더> pick SE1@a      고른 후보를 쓴다. 쓰던 그림은 raw/old 로 옮긴다
  --agy 를 붙이면 Codex 대신 Antigravity 로 그린다. 투명 배경을 못 그리므로 초록 바탕에 그리게 한 뒤 바탕을 지운다.
  --print 를 붙이면 그림을 부르지 않고 지시문만 만든다. 다른 그림 도구에 직접 붙여 넣을 때 쓴다.

그림 서비스의 안전 필터가 막은 장은 '막힘'으로 적고 다시 부르지 않는다. 지시문에 실제 그림과 다른 말이 있으면 바로잡는다.
틀린 장은 <작업 폴더>/fixes.json 에 {"SE1": "in cell 3 the sword is missing ..."} 처럼 적고 그 장만 다시 그린다.
"""
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

import numpy as np
from scipy import ndimage as nd

from common import DIRS, PER, SHEET, alpha, load, references, sheets

HERE = os.path.dirname(os.path.abspath(__file__))
VIEW = dict(S='FRONT view, facing the viewer', SE='front three-quarter view, facing toward us and screen RIGHT', E='pure side profile facing screen RIGHT',
            NE='REAR three-quarter view, facing away and toward screen RIGHT, back of the hair, little or no face', N='straight BACK view, back of the hair only, no face',
            NW='REAR three-quarter view, facing away and toward screen LEFT, back of the hair, little or no face', W='pure side profile facing screen LEFT',
            SW='front three-quarter view, facing toward us and screen LEFT')
CLOCK = ['12', '12:30', '1', '1:30', '2', '2:30', '3', '3:30', '4', '4:30', '5', '5:30', '6', '6:30', '7', '7:30', '8', '8:30', '9', '9:30', '10', '10:30', '11', '11:30']


def clock(x, y):
    """화면에서 (오른쪽 x, 위 y)로 향하는 쪽을 시계 방향으로."""
    return CLOCK[round(math.degrees(math.atan2(x, y)) / 15) % 24]


def tipped(r, head_w):
    """몸이 뒤집힌 칸. 고개가 어디를 향하는지 적지 않으면 그림 AI가 머리를 똑바로 세운다."""
    u, n, t = r['head_up'], r['head_front'], r['torso_up']
    s = f" THE WHOLE BODY IS TUMBLING IN THE AIR in this cell, never upright. HEAD: {'UPSIDE DOWN, ' if u[1] < -0.5 else ''}"
    if abs(u[2]) > 0.85:
        s += 'the top of the hair points straight at the camera, no face.' if u[2] > 0 else 'seen from below the chin, the top of the hair points away from the camera.'
    else:
        face = ('the FACE is visible, turned over together with the head' if n[2] > 0.45 else 'only the BACK of the hair is visible, no face' if n[2] < -0.2
                else f"the face is in side profile and looks toward {clock(n[0], n[1])} o'clock")
        s += f"the top of the hair points toward {clock(u[0], u[1])} o'clock on the screen; {face}."
    if math.hypot(t[0], t[1]) > 0.35:
        s += f" TORSO: from the belt to the neck it points toward {clock(t[0], t[1])} o'clock."
    else:
        s += f" TORSO: seen almost end-on, {'shoulders' if t[2] > 0 else 'hips'} nearest to the camera."

    def place(q):
        x, y = (q[0] - r['head'][0]) / head_w, (r['head'][1] - q[1]) / head_w
        side = f"{abs(x):.1f} head-widths to the screen {'RIGHT' if x > 0 else 'LEFT'} of" if abs(x) > 0.15 else ''
        level = f"{abs(y):.1f} head-widths {'ABOVE' if y > 0 else 'BELOW'}" if abs(y) > 0.15 else ''
        return (' and '.join(v for v in (side, level) if v) or 'at') + ' the head centre'
    if 'hand' in r:
        s += f" RIGHT FIST: {place(r['hand'])}."
    return s, f" BOTH FEET IN THE AIR: RIGHT foot {place(r['soles']['R'])}; LEFT foot {place(r['soles']['L'])}. No ground contact."


def facts(r, head_w):
    """칸마다 고개, 주먹, 무기, 발을 숫자로 적는다. 적지 않으면 그림 AI가 기운 칼을 똑바로 세우거나 빈손을 그린다."""
    over = tipped(r, head_w) if r.get('tipped') else None
    look = DIRS[round(math.degrees(math.atan2(r['head_front'][2], r['head_front'][0])) / 45) % 8]
    s = over[0] if over else f' HEAD: {VIEW[look]}.'
    if r['lean'] >= 15 and not over:
        s += f" TORSO: folded {r['lean']} degrees."
    if 'hand' in r:
        x, y = r['hand']
        side = (x - r['head'][0]) / head_w
        level = min((('head', r['head'][1]), ('chin', r['chin']), ('chest', r['chest'] + 18), ('belt', r['belt']), ('knee', r['knee'])), key=lambda v: abs(v[1] - y))[0]
        if y < r['head'][1] - head_w * 0.45:
            level = 'above-the-head'
        s += '' if over else f" RIGHT FIST: at {level} height, " + (f"{abs(side):.1f} head-widths to the screen {'RIGHT' if side > 0 else 'LEFT'} of the head centre." if abs(side) > 0.15 else 'straight below the head centre.')
        dx, dy = r['tip'][0] - x, y - r['tip'][1]
        a, size = math.degrees(math.atan2(dx, dy)) % 360, math.hypot(dx, dy) / head_w
        if r['blade_seen'] < 0.12:
            s += ' WEAPON: hidden behind the body in this cell, paint NO blade.'
        else:
            up = min(a, 360 - a)
            tilt = f'{up:.0f} degrees away from straight up' if up <= 90 else f'{180 - up:.0f} degrees away from straight down'
            s += f' WEAPON: from the fist the blade points toward {CLOCK[round(a / 15) % 24]} on a clock face, {tilt}, visible length {size:.1f} head-widths.'
            if size < 1.1:
                s += f" It looks SHORT because it points {'toward' if r['blade_toward'] > 0 else 'away from'} the camera, but it MUST be painted."
            elif r['blade_seen'] < 0.6:
                s += ' Part of it is hidden behind the body.'
    if over:
        return s + over[1]
    where = []
    for n, k in (('RIGHT', 'R'), ('LEFT', 'L')):
        f = r['feet'][k]
        q = (f['at'][0] - r['head'][0]) / head_w
        side = 'straight below the head centre' if abs(q) < 0.15 else f"{abs(q):.1f} head-widths to the screen {'RIGHT' if q > 0 else 'LEFT'} of the head centre"
        where.append(f"{n} sole {'on the ground' if f['planted'] else 'IN THE AIR'}, {side}")
    gap = abs(r['feet']['R']['at'][0] - r['feet']['L']['at'][0]) / head_w
    return s + f" FEET: {'; '.join(where)}. The two soles are {'one behind the other on screen' if gap < 0.35 else f'only {gap:.1f} head-widths apart on screen'}."


def prompt(folder, name):
    ch, mo, lay, fixes = load(f'{folder}/character.json'), load(f'{folder}/motion.json'), load(f'{folder}/build/layout.json'), load(f'{folder}/fixes.json', {})
    base = name.split('@')[0]
    cand = '@' in name
    out = os.path.abspath(f"{folder}/build/raw/{'cand/' if cand else ''}{name}.png").replace('\\', '/')
    fix = f'MOST IMPORTANT, a previous attempt was wrong here: {fixes[base]}' if fixes.get(base) else ''
    text = open(f"{HERE}/../templates/{'turn' if base == 'turn' else 'sheet'}.txt", encoding='utf-8').read()
    hero = f"{folder}/{ch['picture']}"
    head = dict(head=round(ch['body']['head_h']), tall=round(100 / ch['body']['head_h'], 1), build=ch.get('build') or 'exactly the build of image 1')
    if base == 'turn':
        return text.format(out=out, design=ch['design'], style=ch['style'], fix=fix, **head), out, [hero, f'{folder}/build/guide/turn.png']
    d, p = base.rstrip('0123456789'), int(base.lstrip('NESW'))
    if p > sheets(lay['cells']):
        raise SystemExit(f"{base} 장은 없습니다. 이 동작은 {lay['cells']}칸이라 방향마다 {sheets(lay['cells'])}장입니다.")
    head_w = ch['body']['head_w'] * lay['px']
    rows = {r['cell']: r for r in lay['rows'] if r['dir'] == d}
    poses = [f"  cell {i % PER + 1}: {k['say']}." + facts(rows[i], head_w) for i, k in enumerate(mo['keys']) if i // PER == p - 1]
    poses += [f'  cell {i + 1}: leave EMPTY.' for i in range(len(poses), PER)]
    return text.format(out=out, view=VIEW[d], poses='\n'.join(poses), design=ch['design'], weapon=ch['weapon'], style=ch['style'], fix=fix, **head), out, \
        [hero, f'{folder}/build/reference/{d}.png', f"{folder}/build/guide/{'draw/' if base in ch.get('guide_head_sheet', {}) else ''}{base}.png"]


def put_away(path):
    """쓰던 그림은 지우지 않고 old 로 옮긴다."""
    if os.path.exists(path):
        old = os.path.dirname(path) + '/old'
        os.makedirs(old, exist_ok=True)
        kept = f'{old}/{os.path.basename(path)[:-4]}_{time.strftime("%m%d_%H%M%S")}.png'
        os.rename(path, kept)
        return kept


def pick(folder, name):
    raw = f'{folder}/build/raw'
    cand, use = f'{raw}/cand/{name}', f"{raw}/{name.split('@')[0]}"
    if '@' not in name or not os.path.exists(cand + '.png'):
        raise SystemExit(f'후보가 없습니다: {cand}.png')
    put_away(use + '.png')
    os.rename(cand + '.png', use + '.png')
    os.replace(cand + '.txt', use + '.txt')
    if name.startswith('turn'):
        references(folder, again=True)
    print(f'{name} -> {use}.png')


# ---------- Antigravity ----------
GREEN = (0, 255, 0)
RIM = 4                                  # 바탕의 초록이 밸 수 있는 테두리 두께(픽셀)
WIDE = (1920, 1080)                      # 이 도구는 2:1 그림을 못 만든다. 위아래에 빈 띠를 둔 16:9로 주고받는다
SWAP = [('Wide 2:1 landscape canvas at the highest available resolution, 4 equal columns x 2 rows = 8 cells',
         'Wide 16:9 landscape canvas at the highest available resolution, laid out exactly like the last reference image: 4 equal columns x 2 rows = 8 cells, with a thin empty strip above and below'),
        ('Fully transparent background.', 'The whole background is ONE flat pure green, #00FF00, with no shading, no gradient and no green light on the character.'),
        ('The background is empty alpha 0 right up to the outline.', 'The background is the same flat pure green #00FF00 right up to the outline, also between the legs and inside the arms.')]


def ungreen(im):
    """초록 바탕을 투명하게 바꾸고, 가장자리에 밴 초록을 뺀다."""
    a = np.asarray(im.convert('RGB')).astype(np.float32)
    edge = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3)])
    back = np.median(edge, 0)
    if back[1] - max(back[0], back[2]) < 90:
        return None                      # 바탕이 초록이 아니다
    much = (a[..., 1] - a[..., [0, 2]].max(-1)) / (back[1] - max(back[0], back[2]))          # 1이면 바탕, 0이면 그림
    al = 1 - np.clip((much - 0.08) / 0.80, 0, 1)
    rgb = np.where(al[..., None] > 0.02, (a - back * (1 - al[..., None])) / np.maximum(al[..., None], 0.02), 0)
    # 테두리 서너 픽셀에는 초록이 옅게 배어 있다. 가장 가까운 안쪽 색의 비율보다 초록이 많으면 그만큼 뺀다
    deep = nd.distance_transform_edt(al > 0.92)                # 팔과 몸 사이의 좁은 틈도 테두리로 본다
    y, x = nd.distance_transform_edt(deep < RIM, return_distances=False, return_indices=True)
    near = np.stack([nd.uniform_filter(np.where(deep >= RIM, rgb[..., c], 0), 3) for c in range(3)], -1)[y, x]
    ratio = near[..., 1] / np.maximum(near[..., 0] + near[..., 2], 1)
    fair = np.minimum(ratio * (rgb[..., 0] + rgb[..., 2]), rgb[..., [0, 2]].max(-1))
    low = rgb[..., [0, 2]].min(-1) * (near[..., 1] >= near[..., [0, 2]].min(-1))
    fair = np.maximum(fair, low)              # 칼처럼 얇은 곳은 곁의 장갑 색을 기준으로 삼아 보랏빛이 되기 쉽다
    rgb[..., 1] = np.where(al < 0.9, fair, np.where(deep < RIM + 1, np.minimum(rgb[..., 1], fair + 2), rgb[..., 1]))
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255), al * 255]).round().astype(np.uint8), 'RGBA')


def on_green(path, wide):
    im = Image.open(path).convert('RGBA')
    if wide:
        k = WIDE[0] / im.width
        im = im.resize((WIDE[0], round(im.height * k)), Image.LANCZOS)
    o = Image.new('RGBA', WIDE if wide else im.size, (*GREEN, 255))
    o.alpha_composite(im, (0, (o.height - im.height) // 2))
    return o.convert('RGB')


def unpack(src, out):
    """받은 16:9 그림의 바탕을 지우고 가운데 2:1만 남긴다."""
    im = Image.open(src)
    w, h = im.size
    band = round(w * SHEET[1] / SHEET[0])
    if h < band - 2:
        return False, f'그림의 가로세로 비율이 다름 {w}x{h}'
    clear = ungreen(im)
    if clear is None:
        return False, f'바탕이 초록이 아님. {src}'
    clear.crop((0, (h - band) // 2, w, (h - band) // 2 + band)).save(out)
    return True, f'{w}x{h}'


def agy(text, out, refs, name):
    """빈 작업 폴더에 참조 그림과 지시문만 넣고 부른다. 돌려주는 값: 그림을 받았는가, 도구가 남긴 말."""
    work = f"{os.path.dirname(out)}/agy/{name}_{time.strftime('%m%d_%H%M%S')}"
    os.makedirs(work)
    brief = text.split('and this brief:', 1)[1].strip()
    for a, b in SWAP:
        assert a in brief, a
        brief = brief.replace(a, b)
    pics = []
    for i, q in enumerate(refs):
        pics.append(f'{work}/image{i + 1}.png')
        on_green(q, i == len(refs) - 1).save(pics[-1])
    with open(f'{work}/brief.txt', 'w', encoding='utf-8', newline='\n') as f:
        f.write('Generate ONE image with the built-in image generation tool (Nano Banana). Call it exactly once, aspect ratio 16:9, highest resolution it offers, '
                f'and pass all {len(pics)} reference images in this order.\n' + '\n'.join(f'IMAGE {i + 1}: {q}' for i, q in enumerate(pics)) +
                '\nWait until the picture is finished. Then reply with the full path of the generated file, nothing else. Do not copy it, do not run any terminal command, never draw with code, never edit the picture.\n\n'
                f'BRIEF FOR THE IMAGE TOOL, pass it on in full and do not shorten it:\n{brief}\n')
    cmd = [shutil.which('agy') or 'agy', '-p', f'Read {work}/brief.txt and do exactly what it says.', '--mode', 'accept-edits', '--effort', 'low',
           '--disable-slash-commands', '--new-project', '--print-timeout', '540s'] + os.environ.get('AGY_ARGS', '').split()
    try:
        r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=570)
        said = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        said = '시간이 다 됨'
    with open(f'{work}/agy.log', 'w', encoding='utf-8') as f:
        f.write(said)
    got = [v for v in re.findall(r'(?:[A-Za-z]:|/)[^\n\r"\'`<>|*?()\[\]]+?\.(?:png|jpe?g|webp)', said) if os.path.exists(v) and os.path.dirname(os.path.abspath(v)) != os.path.abspath(work)]
    if not got:
        return False, said
    got = [shutil.copy(got[-1], f'{work}/result{os.path.splitext(got[-1])[1]}')]       # 도구가 준 원본. 바탕을 지우기 전 그림
    return unpack(got[0], out)


full = threading.Event()


def run(folder, name, only_text):
    if name.split('@')[0] != 'turn' and not os.path.exists(f'{folder}/build/reference/S.png'):
        if not only_text:
            return f'{name} 실패: 방향 기준 그림이 먼저 필요합니다 (draw.py <폴더> turn)'
    text, out, refs = prompt(folder, name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out[:-3] + 'txt', 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    if only_text:
        return f'{out[:-3]}txt\n    참조: ' + ', '.join(refs)
    for q in refs:                       # 없는 참조를 넘기면 그림 도구가 되묻기만 하고 끝난다
        if not os.path.exists(q):
            return f'{name} 실패: 참조 그림이 없음 {q}'
    if full.is_set():
        return f'{name} 실패: 사용 한도가 차서 부르지 않음'
    kept = put_away(out)
    t = time.time()
    if '--agy' in sys.argv:
        got, said = agy(text, out, refs, name)
        if not got:
            if kept:
                os.rename(kept, out)
            if re.search(r'\b429\b|RESOURCE_EXHAUSTED|quota', said, re.I):
                full.set()
            if re.search(r'\b503\b|UNAVAILABLE', said):
                return f'{name} 실패: 그림 서버가 붐빔(503). 잠시 뒤에 다시 부르세요'
            return f'{name} 실패: {said.strip()[-400:]}'
        if name == 'turn':
            references(folder, again=True)
        return f'{name}  {time.time() - t:.0f}초  {said}'
    cmd = [shutil.which('codex') or 'codex', 'exec', '--skip-git-repo-check', '-s', 'workspace-write', '-C', os.path.dirname(out)]
    for q in refs:
        cmd += ['-i', os.path.abspath(q)]
    try:
        r = subprocess.run(cmd + ['-'], input=text, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600)
    except subprocess.TimeoutExpired:
        r = None
    if kept and not os.path.exists(out):
        os.rename(kept, out)             # 새 그림을 못 받았으면 쓰던 그림을 되돌린다
        got = False
    else:
        got = os.path.exists(out)
    if r is None and not got:
        return f'{name} 실패: 10분이 지남'
    if not got and 'moderation_blocked' in r.stdout + r.stderr:
        return f'{name} 막힘: 그림 서비스의 안전 필터가 거절함. {out[:-3]}txt 에서 실제 그림과 다른 말이 있는지 확인'
    if not got and 'usage limit' in r.stdout + r.stderr:
        full.set()                       # 한도가 찼으면 남은 장도 부르지 않는다
        return f"{name} 실패: 그림 서비스의 사용 한도가 참. {next((v.strip() for v in (r.stdout + r.stderr).splitlines() if 'usage limit' in v), '')}"
    if not got:
        return f'{name} 실패: {(r.stdout + r.stderr)[-500:]}'
    im = Image.open(out)
    if (alpha(im) < 30).mean() < 0.4:
        return f'{name} 실패: 배경이 투명하지 않음. 다시 그리세요'
    if name == 'turn':
        references(folder, again=True)
    return f'{name}  {time.time() - t:.0f}초  {im.size[0]}x{im.size[1]}'


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a not in ('--print', '--agy')]
    if len(args) < 2:
        raise SystemExit(__doc__)
    folder, names = args[0].rstrip('/\\'), args[1:]
    if names[0] == 'pick':
        for n in names[1:]:
            pick(folder, n)
        raise SystemExit
    references(folder)
    if names == ['all']:
        n = sheets(load(f'{folder}/build/layout.json')['cells'])
        names = [f'{d}{p + 1}' for d in DIRS for p in range(n) if not os.path.exists(f'{folder}/build/raw/{d}{p + 1}.png')]
    with ThreadPoolExecutor(int(os.environ.get('JOBS', 6))) as ex:
        bad = 0
        for x in ex.map(lambda n: run(folder, n, '--print' in sys.argv), names):
            print(x, flush=True)
            bad += ' 실패:' in x or ' 막힘:' in x
    raise SystemExit(1 if bad else 0)
