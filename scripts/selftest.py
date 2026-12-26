"""그림 AI 없이 설치와 맞추기 코드를 확인한다. 한도를 쓰지 않는다.

  python selftest.py [작업 폴더]

마네킹 그림을 일부러 키우거나 줄이고 칸마다 다르게 밀어 놓은 뒤, bake.py 가 원래 크기와 자리를 되찾는지 잰다.
한 칸은 칼을 지우고 한 칸은 칼을 돌려서 check.py 가 찾아내는지, 재지 못한 칸을 빠짐없이 알리는지, 장 하나만 머리를 줄인 안내 그림이 그 장의 머리만 바꾸는지도 본다. 임시 폴더에서만 돌고 작업 폴더는 읽기만 한다.
"""
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as nd

import bake
import check
import draw
import mannequin
import steady
from common import SHEET, cell_box, load, save

DIR = 'SE'
WRONG = {1: (1.07, 14, -10), 2: (0.94, -12, 9)}          # 장 번호: 크기, 가로, 세로 어긋남


def dye(im, rows, rx, ry):
    """마네킹은 온통 회색이라 머리 넓이를 잴 수 없다. 머리 위쪽에 머리카락처럼 색을 입힌다."""
    a = np.asarray(im).copy()
    y, x = np.ogrid[:a.shape[0], :a.shape[1]]
    for q in rows:
        x0, y0, _, _ = cell_box(q['cell'] % 8)
        cx, cy = q['head'][0] + x0, q['head'][1] + y0
        m = (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1) & (y < cy) & (a[..., 0] > 150) & (a[..., 2] > 150)
        a[m, :3] = (a[m, :3] * [0.85, 0.42, 0.25]).astype(np.uint8)
    return Image.fromarray(a)


def turnover():
    """몸을 통째로 돌려도 관절 사이의 거리가 그대로이고, 한 바퀴를 다 돌면 제자리인가."""
    k = dict(mannequin.idle_keys({})[0], foot_R=dict(at=[6, 14, 28]), foot_L=dict(at=[-6, 14, 28]))
    k['hips'] = dict(at=[0, 0], air=45)
    turn = lambda a: mannequin.solve({**k, 'spin': dict(angle=a, bank=10, yaw=20)}, {})
    A, B, C = turn(0), turn(200), turn(360)
    far = lambda J: np.array([np.linalg.norm(J[a] - J[b]) for a in steady.JOINTS for b in steady.JOINTS])
    return max(np.abs(far(A) - far(B)).max(), *(np.abs(A[m] - C[m]).max() for m in steady.JOINTS)) < 1e-6 and B['Rk'][2, 2] < -0.5


def one_sheet(t, lay):
    """머리를 줄인 안내 그림은 그 장을 그릴 때만 쓰이고, 달라진 곳은 머리 둘레뿐인가."""
    a, b = (np.asarray(Image.open(f'{t}/build/guide/{q}{DIR}1.png')).astype(int) for q in ('', 'draw/'))
    diff, y, x = np.abs(a - b).max(-1) > 0, *np.mgrid[:SHEET[1], :SHEET[0]]
    near, size = np.zeros_like(diff), mannequin.BODY['head_h'] * lay['px']
    for r in [r for r in lay['rows'] if r['dir'] == DIR and r['cell'] < 8]:
        x0, y0, _, _ = cell_box(r['cell'])
        near |= np.hypot(x - r['head'][0] - x0, y - r['head'][1] - y0) < size
    used = [draw.prompt(t, n)[2][-1].endswith(f) for n, f in ((f'{DIR}1', f'guide/draw/{DIR}1.png'), (f'{DIR}2', f'guide/{DIR}2.png'))]
    return diff.any() and not (diff & ~near).any() and all(used)


def main(src):
    with tempfile.TemporaryDirectory() as t:
        ch = load(f'{src}/character.json')
        ch['body']['guide_head'] = 1.0            # 마네킹을 그림 대신 쓰므로 머리 공을 원래 크기로 둔다
        ch['guide_head_sheet'] = {f'{DIR}1': 0.8}
        save(f'{t}/character.json', ch)
        shutil.copy(f'{src}/motion.json', t)
        mannequin.guide(t, [DIR])
        os.makedirs(f'{t}/build/raw')
        os.makedirs(f'{t}/build/reference')
        lay = load(f'{t}/build/layout.json')
        b = {**mannequin.BODY, **load(f'{t}/character.json')['body']}
        size = lambda px: (b['head_w'] * 0.54 * px, b['head_h'] * 0.54 * px)
        turn = dye(Image.open(f'{t}/build/guide/turn.png'), lay['turn'], *size(lay['turn_px']))
        r = next(r for r in lay['turn'] if r['dir'] == DIR)
        turn.crop(cell_box(r['cell'])).save(f'{t}/build/reference/{DIR}.png')
        alone = [g[0] for g in steady.groups([mannequin.solve(q, b) for q in mannequin.read(t)[2]]) if len(g) == 1]      # 자세가 같은 칸은 이웃 그림으로 저절로 메워지므로 뺀다
        seen = [r['cell'] for r in lay['rows'] if r['dir'] == DIR and r['cell'] in alone and r.get('blade_seen', 0) > 0.9
                and np.hypot(*(np.array(r['tip']) - r['hand'])) > 25 * lay['px'] and r['cell'] < 8]
        def measurable(i):                        # 칼이 몸 앞을 지나는 칸은 검사가 잴 수 없어 '눈으로 볼 칸'으로만 알린다
            r = next(r for r in lay['rows'] if r['dir'] == DIR and r['cell'] == i)
            c = np.asarray(Image.open(f'{t}/build/guide/{DIR}1.png').crop(cell_box(i)))
            al = c[..., 3] > 128
            red = (c[..., 0] > 90) & (c[..., 1] < 50) & (c[..., 2] < 60)
            wide = nd.binary_dilation(al & ~red, iterations=round(3 * lay['px']))
            return check.blade(al, wide, np.array(r['hand']), np.array(r['tip'])) is not None
        seen = [i for i in seen if measurable(i)]
        gone, bent = seen[0], seen[-1]
        for p, (k, dx, dy) in WRONG.items():
            here = [r for r in lay['rows'] if r['dir'] == DIR and r['cell'] // 8 == p - 1]
            im = dye(Image.open(f'{t}/build/guide/{DIR}{p}.png'), here, *size(lay['px']))
            o = Image.new('RGBA', SHEET, (0, 0, 0, 0))
            for i in range(8):
                c = np.asarray(im.crop(cell_box(i))).copy()
                red = (c[..., 0] > 90) & (c[..., 1] < 50) & (c[..., 2] < 60)
                row = next((r for r in lay['rows'] if r['dir'] == DIR and r['cell'] == (p - 1) * 8 + i), None)
                if p == 1 and i in (gone, bent):
                    knife = c.copy()
                    knife[~red, 3] = 0
                    c[red, 3] = 0
                    if i == bent:
                        turned = Image.fromarray(knife).rotate(28, Image.BICUBIC, center=tuple(row['hand']))
                        c = np.asarray(Image.alpha_composite(Image.fromarray(c), turned))
                w, h = c.shape[1], c.shape[0]
                big = Image.fromarray(c).resize((round(w * k), round(h * k)), Image.LANCZOS)
                x0, y0, _, _ = cell_box(i)
                x0, y0 = x0 + (0, 9, -7, 5, -9, 8, -4, 6)[i], y0 + (5, -8, 9, -6, 0, 8, -9, 4)[i]          # 칸마다 다르게 흔든다
                o.alpha_composite(big.crop((max(0, -(x0 + dx + (w - big.width) // 2)), max(0, -(y0 + dy + (h - big.height) // 2)), big.width, big.height)),
                                  (max(0, x0 + dx + (w - big.width) // 2), max(0, y0 + dy + (h - big.height) // 2)))
            o.save(f'{t}/build/raw/{DIR}{p}.png')
        small = one_sheet(t, lay)
        print('한 장만 머리를 줄인 안내 그림이 그 장의 머리만 바꿈', '통과' if small else '실패')
        over = turnover()
        print('몸을 거꾸로 돌려도 팔다리 길이가 그대로임', '통과' if over else '실패')
        bake.main(t, [DIR])
        put = load(f'{t}/build/placed/{DIR}.json')['cells']
        os.makedirs(f'{t}/build/check')
        _, bad, cells, play = check.one((t, DIR))
        rows = [r for r in lay['rows'] if r['dir'] == DIR]
        told = all(c['blade_hidden'] or 'blade_angle' in c for c in cells) and all(c['blade_hidden'] for c, r in zip(cells, rows) if r['blade_seen'] <= 0.6)
        told &= os.path.exists(f'{t}/build/check/look_{DIR}_1.png')
        print(f"칼을 재지 못한 칸 {sum(c['blade_hidden'] for c in cells)}개를 모두 알림", '통과' if told else '실패')
        ok = over and small and told
        for p, (k, _, _) in WRONG.items():
            back = put[(p - 1) * 8]['scale'] * k
            good = abs(back - 1) < 0.02
            ok &= good
            print(f"{p}번 장: {k * 100 - 100:+.0f}% 어긋난 그림이 {back * 100 - 100:+.1f}%까지 돌아옴", '통과' if good else '실패')
        shake = max((v for v in play['head_jump'] if v is not None), default=99)
        ok &= shake < 1.5
        print(f'칸마다 흔든 머리가 이웃한 칸 사이 키의 {shake}%까지 잡힘', '통과' if shake < 1.5 else '실패')
        for name, i, word in (('지운 칼', gone, '무기가'), ('28도 돌린 칼', bent, '무기 각도')):
            good = any(x.startswith(f'{DIR} {i + 1}번') and word in x for x in bad)
            ok &= good
            print(f'{i + 1}번 칸의 {name}을 찾음', '통과' if good else '실패')
        rest = [x for x in bad if not x.startswith((f'{DIR} {gone + 1}번', f'{DIR} {bent + 1}번'))]
        ok &= len(rest) <= 1
        print(f'멀쩡한 칸을 잘못 잡은 것 {len(rest)}개', '통과' if len(rest) <= 1 else '실패')
        for x in rest:
            print('   ', x)
        print('모두 통과' if ok else '실패한 항목이 있습니다')
        return ok


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    raise SystemExit(0 if main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', 'examples', 'step-slash')) else 1)
