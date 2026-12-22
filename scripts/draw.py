"""안내 그림과 원화를 그림 AI에 보내 시트를 받는다. Codex CLI(codex exec)의 이미지 생성을 쓴다.

  python draw.py <작업 폴더> turn            여덟 방향 기준 그림 한 장. 가장 먼저 그린다
  python draw.py <작업 폴더> SE1 E1          남동쪽 1장, 동쪽 1장. 두 방향을 먼저 시험한다
  python draw.py <작업 폴더> all             아직 없는 장을 모두
  python draw.py <작업 폴더> SE1@a SE1@b     같은 장의 후보를 raw/cand 에 그린다
  python draw.py <작업 폴더> pick SE1@a      고른 후보를 쓴다. 쓰던 그림은 raw/old 로 옮긴다
  --print 를 붙이면 그림을 부르지 않고 지시문만 만든다. 다른 그림 도구에 직접 붙여 넣을 때 쓴다.

그림 서비스의 안전 필터가 막은 장은 '막힘'으로 적고 다시 부르지 않는다. 지시문에 실제 그림과 다른 말이 있으면 바로잡는다.
틀린 장은 <작업 폴더>/fixes.json 에 {"SE1": "in cell 3 the sword is missing ..."} 처럼 적고 그 장만 다시 그린다.
"""
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from common import DIRS, PER, alpha, load, references, sheets

HERE = os.path.dirname(os.path.abspath(__file__))
VIEW = dict(S='FRONT view, facing the viewer', SE='front three-quarter view, facing toward us and screen RIGHT', E='pure side profile facing screen RIGHT',
            NE='REAR three-quarter view, facing away and toward screen RIGHT, back of the hair, little or no face', N='straight BACK view, back of the hair only, no face',
            NW='REAR three-quarter view, facing away and toward screen LEFT, back of the hair, little or no face', W='pure side profile facing screen LEFT',
            SW='front three-quarter view, facing toward us and screen LEFT')
CLOCK = ['12', '12:30', '1', '1:30', '2', '2:30', '3', '3:30', '4', '4:30', '5', '5:30', '6', '6:30', '7', '7:30', '8', '8:30', '9', '9:30', '10', '10:30', '11', '11:30']


def facts(r, head_w):
    """칸마다 고개, 주먹, 무기, 발을 숫자로 적는다. 적지 않으면 그림 AI가 기운 칼을 똑바로 세우거나 빈손을 그린다."""
    look = DIRS[round(math.degrees(math.atan2(r['head_front'][2], r['head_front'][0])) / 45) % 8]
    s = f' HEAD: {VIEW[look]}.'
    if r['lean'] >= 15:
        s += f" TORSO: folded {r['lean']} degrees."
    if 'hand' in r:
        x, y = r['hand']
        side = (x - r['head'][0]) / head_w
        level = min((('head', r['head'][1]), ('chin', r['chin']), ('chest', r['chest'] + 18), ('belt', r['belt']), ('knee', r['knee'])), key=lambda v: abs(v[1] - y))[0]
        if y < r['head'][1] - head_w * 0.45:
            level = 'above-the-head'
        s += f" RIGHT FIST: at {level} height, " + (f"{abs(side):.1f} head-widths to the screen {'RIGHT' if side > 0 else 'LEFT'} of the head centre." if abs(side) > 0.15 else 'straight below the head centre.')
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
        [hero, f'{folder}/build/reference/{d}.png', f'{folder}/build/guide/{base}.png']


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
    args = [a for a in sys.argv[1:] if a != '--print']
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
