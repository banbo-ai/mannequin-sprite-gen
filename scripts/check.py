"""만든 시트를 숫자로 검사하고, 마네킹 위에 겹친 확인 그림을 만든다.

  python check.py <작업 폴더> [SE E ...]
  python check.py <작업 폴더> --raw SE1 SE2     그 장의 지금 그림, 후보(cand), 이전 그림(old)의 머리·몸 비율을 견준다

보는 것: 머리 크기, 디딘 발의 미끄러짐, 마네킹과 겹치는 정도, 무기가 있는지와 각도.
깜박임: 이웃한 칸 사이의 머리 흔들림, 자세가 같은 두 칸의 그림 차이, 장 사이의 머리색과 옷색.
결과: build/check/<방향>.png (겹쳐 본 그림), build/check/look_<방향>_<쪽>.png (위는 그림, 아래는 마네킹), build/check/report.json, 화면에는 다시 볼 칸만 적는다.
look 그림에서 주황 테두리는 칼이 몸에 가렸거나 화면 쪽을 향해 숫자로 재지 못한 칸이다. 이 칸의 칼은 사람이 봐야 한다.
숫자는 볼 칸을 골라 줄 뿐이다. 얼굴, 손, 옷, 칼 모양은 겹쳐 본 그림과 GIF로 사람이 확인한다.
"""
import glob
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

import mannequin
import steady
from bake import all_heads, chart, goal, measure, setup, warp
from common import CELL, DIRS, PER, WORKERS, cell_box, load, references, save, view

SHAPE, HEAD, SLIP, OVERLAP, ANGLE = 0.08, 0.09, 3, 0.45, 12      # 장의 머리·몸 비율 8%, 칸의 머리 9%, 발 키의 3%, 겹침 45%, 무기 12도
PAGE, BIG = 16, 250                         # 나란히 보는 그림 한 쪽의 칸 수, 칸의 크기(픽셀)
TONE, JUMP, SAME = 14, 3, 16                # 두 장의 색 차이 14, 이웃한 칸의 머리 흔들림 키의 3%, 자세가 같은 두 칸의 그림 차이 16


def blade(al, body, P, Q):
    """주먹에서 칼끝까지의 선을 조금씩 돌려 보며, 몸 밖에서 그림이 가장 잘 이어지는 각도를 찾는다."""
    v, best = Q - P, None
    for off in sorted(range(-60, 61, 2), key=abs):
        a = math.radians(off)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        pts = [P + R @ v * t for t in np.linspace(0.2, 0.95, 32)]
        out = [(int(round(x)), int(round(y))) for x, y in pts]
        out = [(x, y) for x, y in out if 0 <= x < al.shape[1] and 0 <= y < al.shape[0] and not body[y, x]]
        if len(out) < 10:
            if off == 0:
                return None                    # 칼이 몸에 거의 가려진 칸은 윤곽으로 잴 수 없다
            continue
        s = np.mean([al[y, x] for x, y in out]) - abs(off) * 0.002
        if best is None or s > best[0] + 1e-6:
            best = (s, off)
    return best


def side_by_side(folder, d, pairs):
    """그림과 마네킹을 위아래로 놓는다. 이전 쪽이 남지 않게 먼저 치운다."""
    for f in glob.glob(f'{folder}/build/check/look_{d}_*.png'):
        os.remove(f)
    for p in range(0, len(pairs), PAGE):
        part = pairs[p:p + PAGE]
        o = Image.new('RGB', (BIG * 8, (BIG * 2 + 8) * ((len(part) + 7) // 8)), (250, 248, 243))
        t = ImageDraw.Draw(o)
        for i, (a, b, eye) in enumerate(part):
            x, y = i % 8 * BIG, i // 8 * (BIG * 2 + 8)
            o.paste(a.resize((BIG, BIG), Image.LANCZOS), (x, y))
            o.paste(b.resize((BIG, BIG), Image.LANCZOS), (x, y + BIG))
            if eye:
                t.rectangle((x + 1, y + 1, x + BIG - 2, y + BIG * 2 - 2), outline=(240, 128, 48), width=3)
            t.text((x + 8, y + 6), str(p + i + 1), fill=(60, 50, 40))
        o.save(f'{folder}/build/check/look_{d}_{p // PAGE + 1}.png')


def compare(folder, name):
    d, p = name.rstrip('0123456789'), int(name.lstrip('NESW')) - 1
    q = setup(folder, d)
    raw = f'{folder}/build/raw'
    found = [f'{raw}/{name}.png'] + sorted(glob.glob(f'{raw}/cand/{name}@*.png')) + sorted(glob.glob(f'{raw}/old/{name}_*.png'))
    rows = sorted((abs(v), v, f) for f in found if os.path.exists(f) for v in [measure(folder, d, p, q, f)[-1]])
    return [f'{name}  머리가 몸에 비해 {v * 100:+.0f}%  {os.path.relpath(f, raw)}' for _, v, f in rows]


def flicker(folder, d, put, rows, k, off, U, heads):
    """이어서 재생할 때 튀는 곳. 돌려주는 값: 다시 볼 것, 재어 본 값."""
    ch, lay, mo = load(f'{folder}/character.json'), load(f'{folder}/build/layout.json'), load(f'{folder}/motion.json')
    body, keys = {**mannequin.BODY, **ch['body']}, mannequin.read(folder)[2]
    V, J = view(d, mo.get('camera_elevation', 6)), [mannequin.solve(q, body) for q in keys]
    ims = [np.asarray(Image.open(f'{folder}/build/placed/{d}/{i:02d}.png')) for i in range(len(rows))]
    bad, seen, chest = [], [], []
    for im, r, j in zip(ims, rows, J):
        x, y = r['head'][0] * k + off[0], r['head'][1] * k + off[1]
        if r.get('tipped'):                  # 뒤집힌 머리는 기준 머리와 견줄 수 없다
            seen.append(None)
        else:
            e, lean = steady.facing(heads, r)
            f = steady.find_head(heads[e], lean, im, x, y, U)
            seen.append(np.array(f[1:3]) / U if f[0] > 0.6 and r['head_seen'] > 0.85 else None)
        m = (V @ (j['neck'] + j['hips']) / 2)[:2] * U
        cx, cy = r['origin'][0] * k + off[0] + m[0], r['origin'][1] * k + off[1] - m[1]
        p = im[int(cy - 5 * U):int(cy + 5 * U), int(cx - 5 * U):int(cx + 5 * U)]
        chest.append(p[p[..., 3] > 200][:, :3])
    jump = [None if a is None or b is None else round(float(np.hypot(*(a - b))), 1) for a, b in zip(seen, seen[1:])]
    for i, v in enumerate(jump):
        if v and v > JUMP:
            bad.append(f'{d} {i + 1}번에서 {i + 2}번 칸으로 갈 때 머리가 키의 {v}% 흔들림')
    twin = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if (j == i + 1 or (i, j) == (0, len(rows) - 1)) and steady.same_pose(J[i], J[j], 0.5, 1.0):
                a, b = (steady.flat(v) for v in (ims[i], ims[j]))
                shift = [round(float(put['pivot'][i][c] - put['pivot'][j][c])) for c in (1, 0)]
                both = (ims[i][..., 3] > 60) | (np.roll(ims[j][..., 3], shift, (0, 1)) > 60)
                v = float(np.abs(a - np.roll(b, shift, (0, 1))).mean(-1)[both].mean())
                twin.append([i + 1, j + 1, round(v, 1)])
                if v > SAME:
                    bad.append(f'{d} {i + 1}번과 {j + 1}번 칸은 자세가 같은데 그림이 다름({v:.0f})')
    tone = {}
    for name, px in (('머리', [np.array([c['tone']]) if c['tone'] else np.zeros((0, 3)) for c in put['cells']]), ('옷', chest)):
        mid = [np.median(np.concatenate(px[p:p + PER]), 0) for p in range(0, len(px), PER) if sum(map(len, px[p:p + PER]))]
        gap = max((float(np.abs(a - b).max()) for a in mid for b in mid), default=0)
        tone[name] = round(gap, 1)
        if gap > TONE:
            bad.append(f'{d} 장마다 {name} 색이 다름({gap:.0f})')
    return bad, dict(head_jump=jump, same_pose=twin, tone=tone)


def one(a):
    folder, d, heads = (*a, None)[:3]
    ch, lay = load(f'{folder}/character.json'), load(f'{folder}/build/layout.json')
    put = load(f'{folder}/build/placed/{d}.json')
    U, side = ch.get('height', 256) / 100, put['size']
    k = U / lay['px']
    off = (side / 2 - CELL / 2 * k,) * 2
    rows = [r for r in lay['rows'] if r['dir'] == d]
    bad, rep, last, tiles, pairs = [], [], {}, [], []
    for i, (r, c) in enumerate(zip(rows, put['cells'])):
        im = np.asarray(Image.open(f'{folder}/build/placed/{d}/{i:02d}.png'))
        al = im[..., 3] > 128
        G, B = goal(folder, f'{d}{i // PER + 1}', i % PER, k, (side, side), off)
        G, B = G > 0.5, nd.binary_opening(B > 0.5, iterations=2)
        e = dict(cell=i + 1, head=c['head'], overlap=round(float((al & G).sum() / (al | G).sum()), 2))
        say = lambda t: bad.append(f'{d} {i + 1}번(장 {d}{i // PER + 1}의 {i % PER + 1}번째 칸): {t}')
        clear = r['head_up'][1] > 0.93 and r['head_seen'] > 0.85          # 숙인 칸, 팔이나 칼이 머리를 가린 칸은 재지 않는다
        if clear and not put.get('one_head') and abs(c['head'] - 1) > HEAD:
            say(f"머리 크기 {c['head'] * 100 - 100:+.0f}%")
        if e['overlap'] < OVERLAP:
            say(f"마네킹과 {e['overlap'] * 100:.0f}%만 겹침, 자세 확인")
        for s, f in r['feet'].items():
            if not f['planted']:
                last.pop(s, None)
                continue
            fx, fy = f['at'][0] * k + off[0], f['at'][1] * k + off[1]
            y0, y1, x0, x1 = int(fy - 4 * U), int(fy + 4 * U), int(fx - 9 * U), int(fx + 9 * U)
            other = r['feet']['L' if s == 'R' else 'R']
            if other['planted'] and abs(other['at'][0] - f['at'][0]) * k < 11 * U:
                last.pop(s, None)                # 두 발이 겹쳐 보이면 따로 잴 수 없다
                continue
            m, g = al[y0:y1, x0:x1], G[y0:y1, x0:x1]
            if m.sum() < 20 or g.sum() < 20:
                say(f"{'오른발' if s == 'R' else '왼발'}이 디딘 자리에 없음")
                continue
            err = float(np.where(m)[1].mean() - np.where(g)[1].mean()) / U
            if s in last and abs(err - last[s]) > SLIP:
                say(f"디딘 {'오른발' if s == 'R' else '왼발'}이 키의 {abs(err - last[s]):.1f}% 미끄러짐")
            last[s] = err
            e['foot_' + s] = round(err, 1)
        if 'blade_seen' in r:
            e['blade_hidden'] = True             # 재는 데 성공했을 때만 아래에서 False 로 바꾼다. 가려진 칸, 화면 쪽을 향해 짧은 칸은 사람이 본다
        if r.get('blade_seen', 0) > 0.6:
            P, Q = (np.array(r[q]) * k + off[0] for q in ('hand', 'tip'))
            if np.hypot(*(Q - P)) > 12 * U:
                v = blade(al, nd.binary_dilation(B, iterations=round(1.5 * U)), P, Q)
                e['blade_hidden'] = v is None    # 칼이 몸 앞뒤를 지나 윤곽으로 잴 수 없는 칸. 사람이 볼 칸으로 알린다
                if v:
                    e['blade'], e['blade_angle'] = round(float(v[0]), 2), v[1]
                    if v[0] < 0.6:
                        say('무기가 안내한 자리에 보이지 않음')
                    elif abs(v[1]) > ANGLE:
                        say(f'무기 각도가 안내와 {abs(v[1])}도 다름')
        rep.append(e)
        flat = lambda v: np.array((238, 234, 226), np.float32) * (1 - v[..., 3:] / 255) + v[..., :3] * (v[..., 3:] / 255.0)
        o = flat(im.astype(np.float32))
        doll = flat(warp(np.asarray(chart(f'{folder}/build/guide/{d}{i // PER + 1}.png').crop(cell_box(i % PER))), k, off[0], off[1], (side, side)).astype(np.float32))
        m = round(side * 0.12)
        pairs.append([Image.fromarray(v.clip(0, 255).astype(np.uint8)).crop((m, m, side - m, side - m)) for v in (o, doll)] + [e.get('blade_hidden', False)])
        edge = G ^ nd.binary_erosion(G, iterations=2)
        o[edge] = (230, 40, 60)
        t = Image.fromarray(o.astype(np.uint8))
        t = t.crop((m, m, side - m, side - m))
        ImageDraw.Draw(t).text((6, 4), str(i + 1), fill=(60, 50, 40))
        tiles.append(t)
    for p in range(0, len(put['cells']), PER):
        q = put['cells'][p]['shape']
        if abs(q) > SHAPE and not put.get('one_head'):           # 머리를 한 장으로 통일했으면 크기가 이미 같다
            bad.append(f"{d}{p // PER + 1} 장: 머리가 몸에 비해 {abs(q) * 100:.0f}% {'큼' if q > 0 else '작음'}, 이 장을 다시 그리기")
    more, play = flicker(folder, d, put, rows, k, off, U, heads or all_heads(folder, ch, lay))
    bad += more
    w = tiles[0].width
    o = Image.new('RGB', (w * 8, w * ((len(tiles) + 7) // 8)), (238, 234, 226))
    for i, t in enumerate(tiles):
        o.paste(t, (i % 8 * w, i // 8 * w))
    o.save(f'{folder}/build/check/{d}.png')
    side_by_side(folder, d, pairs)
    return d, bad, rep, play


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    folder = sys.argv[1].rstrip('/\\')
    references(folder)
    if '--raw' in sys.argv:
        for name in [a for a in sys.argv[2:] if a != '--raw']:
            print('\n'.join(compare(folder, name)))
        raise SystemExit
    dirs = sys.argv[2:] or [d for d in DIRS if os.path.exists(f'{folder}/build/placed/{d}.json')]
    os.makedirs(f'{folder}/build/check', exist_ok=True)
    with ProcessPoolExecutor(min(WORKERS, max(1, len(dirs)))) as ex:
        heads = all_heads(folder, load(f'{folder}/character.json'), load(f'{folder}/build/layout.json'))
        res = list(ex.map(one, [(folder, d, heads) for d in dirs]))
    save(f'{folder}/build/check/report.json', {d: dict(look=b, cells=r, flicker=f) for d, b, r, f in res})
    n = 0
    for d, b, r, f in res:
        n += len(b)
        print(f"{d}: 머리 {min(e['head'] for e in r):.2f}~{max(e['head'] for e in r):.2f}, 겹침 {min(e['overlap'] for e in r):.2f}~{max(e['overlap'] for e in r):.2f}, 머리 흔들림 최대 {max((v for v in f['head_jump'] if v is not None), default=0)}%, 다시 볼 것 {len(b)}")
        for x in b:
            print('   ', x)
        eye = [str(i + 1) for i, e in enumerate(r) if e.get('blade_hidden')]
        if eye:
            print(f"    칼을 재지 못한 칸(몸에 가렸거나 화면 쪽을 향함): {', '.join(eye)}번. look_{d}_*.png 의 주황 칸에서 칼이 손에서 나오는지, 엉뚱한 곳에 보이지 않는지 보세요")
    print(f'다시 볼 것 {n}개. 겹쳐 본 그림과 나란히 본 그림(look_*): {folder}/build/check/')
