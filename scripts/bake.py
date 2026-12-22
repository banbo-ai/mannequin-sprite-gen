"""그림 AI가 준 장들을 칸으로 자르고, 크기와 발 위치를 맞춰 투명 스프라이트 시트로 만든다. 그림은 새로 그리지 않는다.

  python bake.py <작업 폴더> [SE E ...]      방향을 적지 않으면 그림이 다 있는 방향을 모두 만든다

크기: 장마다 배율 하나. 머리 넓이(머리카락이나 모자의 색으로 잰다)를 같은 방향 기준 그림과, 키를 마네킹과 비교해 그 중간으로 정한다.
     두 값이 8% 넘게 다르면 머리와 몸의 비율이 틀린 그림이므로 배율로 덮지 말고 다시 그린다. check.py 가 알려 준다.
     칸마다 배율을 바꾸면 몸이 커졌다 작아졌다 하므로 칸별 보정은 하지 않는다.
위치: 마네킹 윤곽에 겹친다. 디딘 발에 가장 큰 무게를 준다.
결과: build/sheet/<방향>.png, build/sheet/sprite.json(칸 크기, 기준점, 칸별 시간), build/preview.gif
motion.json 의 travel(기본 1)을 줄이면 그림을 다시 그리지 않고 앞으로 나가는 거리만 줄어든다.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

import mannequin
import steady
from common import CELL, DIRS, PER, SHEET, WORKERS, cell_box, load, references, save, sheets

REACH = 1.2                       # 머리를 찾는 범위. 마네킹 머리 높이의 배수
MARGIN = 0.30                     # 옆 칸으로 조금 넘어간 칼끝까지 가져오려고 칸보다 넓게 자른다


# ---------- 자르기 ----------
def clean(im):
    """옅은 얼룩은 지우고 거의 불투명한 곳은 꽉 채운다."""
    im[..., 3] = np.clip((im[..., 3].astype(np.float32) - 20) / 220 * 255, 0, 255)
    return im


def cut(path, want):
    """장을 이어진 덩어리로 나눠 칸에 나눠 준다. 칸 선을 넘은 칼끝도 잘리지 않는다."""
    im = np.asarray(Image.open(path).convert('RGBA')).copy()
    im = clean(im)
    h, w = im.shape[:2]
    cw, ch = w / 4, h / 2
    lab, n = nd.label(im[..., 3] > 100)
    if not n:
        raise SystemExit(f'{path} 가 비어 있습니다')
    area = nd.sum(np.ones_like(lab), lab, range(1, n + 1))
    mid = nd.center_of_mass(np.ones_like(lab), lab, range(1, n + 1))
    home = np.array([int(y // ch) * 4 + int(x // cw) for y, x in mid])
    keep = area > h * w * 6e-6
    near = nd.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    owner = np.append(-1, np.where(keep, home, -1))[lab[near[0], near[1]]]
    mx, my = round(cw * MARGIN), round(ch * MARGIN)
    out = []
    for i in range(want):
        x0, y0, _, _ = cell_box(i, (w, h))
        big = np.zeros((round(ch) + 2 * my, round(cw) + 2 * mx, 4), np.uint8)
        sy, sx = max(0, y0 - my), max(0, x0 - mx)
        ey, ex = min(h, y0 - my + big.shape[0]), min(w, x0 - mx + big.shape[1])
        part = im[sy:ey, sx:ex].copy()
        part[owner[sy:ey, sx:ex] != i, 3] = 0
        big[sy - y0 + my:ey - y0 + my, sx - x0 + mx:ex - x0 + mx] = part
        out.append(big)
    return out, SHEET[0] / w, (mx, my)


def warp(im, k, dx, dy, size, only_alpha=False):
    """im 을 k 배 하고 (dx, dy)만큼 옮겨 size 크기의 판에 놓는다. 가장자리가 어둡지 않게 투명도를 곱해서 처리한다."""
    if only_alpha:
        m = Image.fromarray(im[..., 3]).transform(size, Image.AFFINE, (1 / k, 0, -dx / k, 0, 1 / k, -dy / k), Image.BILINEAR)
        return np.asarray(m, np.float32) / 255
    a = im[..., 3:].astype(np.float32) / 255
    pre = np.dstack([im[..., :3] * a, a * 255])
    m = (1 / k, 0, -dx / k, 0, 1 / k, -dy / k)
    red = max(1, round(1 / k))
    if red > 1:                   # 많이 줄일 때 계단이 지지 않게 먼저 살짝 흐린다
        pre = nd.uniform_filter(pre, (red, red, 0))
    out = np.dstack([np.asarray(Image.fromarray(pre[..., c]).transform(size, Image.AFFINE, m, Image.BICUBIC)) for c in range(4)])
    al = np.clip(out[..., 3:], 0, 255)
    rgb = np.where(al > 1, out[..., :3] * 255 / np.maximum(al, 1), 0)
    return np.dstack([np.clip(rgb, 0, 255), al]).round().astype(np.uint8)


# ---------- 머리 꼭대기 색 ----------
def top_colours(im, head_h):
    """기준 그림의 맨 위(머리카락이나 모자)에서 대표색을 뽑는다."""
    m = im[..., 3] > 200
    y0 = np.where(m.any(1))[0][0]
    band = m.copy()
    band[int(y0 + head_h * 0.26):] = False
    c = im[band][:, :3]
    q = Image.fromarray(c[None]).quantize(5)
    pal, cnt = np.array(q.getpalette()[:15], np.float32).reshape(-1, 3), np.bincount(np.asarray(q).ravel(), minlength=5)[:5]
    luma = pal @ [0.3, 0.59, 0.11]
    main = np.average(luma, weights=cnt)
    return pal[(cnt > 0.08 * cnt.sum()) & (luma > main * 0.55) & (luma < main * 1.2)]      # 외곽선과, 살빛과 헷갈리는 밝은 윤기는 뺀다


def hair(im, colours, cx, cy, r, again=True):
    """머리 자리에서 머리 꼭대기 색인 덩어리들. 그림의 머리는 안내보다 위에 있기도 해서, 넓게 찾아 가운데를 잡고 다시 잰다."""
    if again:
        y, x = np.where(hair(im, colours, cx, cy, r * 1.7, False))
        if len(y):
            cx, cy = x.mean(), y.mean()
    out = np.zeros(im.shape[:2], bool)
    s = np.s_[max(0, int(cy - r)):max(0, int(cy + r) + 1), max(0, int(cx - r)):max(0, int(cx + r) + 1)]
    p = im[s]
    if not p.size:
        return out
    m = (p[..., 3] > 200) & (np.min([np.abs(p[..., :3].astype(np.float32) - c).sum(-1) for c in colours], 0) < 66)
    lab, n = nd.label(nd.binary_opening(m))
    if n:
        area = nd.sum(m, lab, range(1, n + 1))
        mid = np.array(nd.center_of_mass(m, lab, range(1, n + 1)))
        near = np.hypot(*(mid - mid[np.argmax(area)]).T) < r * 0.55                   # 가르마로 갈라진 머리카락은 합치고 장갑은 뺀다
        big = m & nd.binary_dilation(np.isin(lab, 1 + np.where(near & (area > area.max() * 0.03))[0]), iterations=2)
        out[s] = nd.binary_fill_holes(nd.binary_closing(np.pad(big, 3), iterations=2))[3:-3, 3:-3] & (p[..., 3] > 200)
    return out


# ---------- 겹치기 ----------
def align(art, goal, weight, reach):
    """art 를 어디로 옮기면 goal 윤곽과 가장 잘 겹치는지 찾는다. 성긴 칸에서 촘촘한 칸으로 내려간다."""
    y, x = np.where(goal > 0.1)                     # 마네킹 둘레만 계산한다
    s = np.s_[max(0, y.min() - 48):y.max() + 48, max(0, x.min() - 48):x.max() + 48]
    art, goal, weight = art[s], goal[s], weight[s]
    best = (0, 0)
    for step, span in ((8, reach), (4, 8), (2, 4), (1, 2)):
        f = lambda m: nd.uniform_filter(m, step)[::step, ::step] if step > 1 else m
        A, G, W = f(art), f(goal), f(weight)
        lo = None
        for dy in range(best[1] - span, best[1] + span + 1, step):
            for dx in range(best[0] - span, best[0] + span + 1, step):
                e = (W * np.abs(roll(A, dy // step, dx // step) - G)).sum()
                if lo is None or e < lo[0]:
                    lo = (e, dx, dy)
        best = lo[1:]
    return best


def roll(a, dy, dx):
    """돌아 나오는 것 없이 옮긴다."""
    o = np.zeros_like(a)
    h, w = a.shape
    if abs(dy) < h and abs(dx) < w:
        o[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = a[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
    return o


@lru_cache(4)
def chart(path):
    return Image.open(path).convert('RGBA')


def goal(folder, name, i, k, size, off):
    """안내 그림의 한 칸을 출력 배율로 줄여 놓는다. 돌려주는 값: 전체 윤곽, 칼을 뺀 윤곽."""
    g = np.asarray(chart(f'{folder}/build/guide/{name}.png').crop(cell_box(i)))
    o = warp(g, k, off[0], off[1], size)
    red = (o[..., 0] > 110) & (o[..., 1] < 70) & (o[..., 2] < 80) & (o[..., 3] > 120)
    al = o[..., 3].astype(np.float32) / 255
    return al, np.where(red, 0, al)


def weights(r, k, off, size, U, head_w):
    """머리와 디딘 발을 더 중요하게 본다. 옷자락과 칼은 마네킹에 없거나 모양이 달라 덜 본다."""
    y, x = np.mgrid[:size[1], :size[0]].astype(np.float32)
    W = np.full((size[1], size[0]), 0.5, np.float32)
    at = lambda q: (q[0] * k + off[0], q[1] * k + off[1])
    hx, hy = at(r['head'])
    W += 1.2 * (np.hypot(x - hx, y - hy) < head_w * U * 0.75)
    for f in r['feet'].values():
        fx, fy = at(f['at'])
        W += (4.0 if f['planted'] else 0.8) * ((abs(x - fx) < 9 * U) & (abs(y - fy) < 8 * U))
    return W


def height(c, h, r, B, k, off, unit, m, U):
    """머리 꼭대기부터 디딘 발바닥까지의 길이를 마네킹과 비교한 배율. 두 발 가운데 더 낮은 쪽을 쓴다."""
    feet = [f['at'] for f in r['feet'].values() if f['planted']]
    if not feet or not h.any() or r['head_up'][1] < 0.93:
        return None
    x, y = max(feet, key=lambda q: q[1])
    w = 14 * U / k
    low = lambda a, cx, cy, t: np.where((a[:, max(0, int(cx - t)):int(cx + t)] > 0.5).sum(1) > 2)[0]
    p = low(c[..., 3] / 255, x / unit + m[0], y, w / unit)
    g = low(B, x * k + off[0], y, w * k)
    top = np.where(h.sum(1) > 4)[0]
    return (g[-1] - r['top'][1] * k - off[1]) / (p[-1] - top[0]) if len(p) and len(g) and len(top) and p[-1] > top[0] else None


def reference(folder, d, ch, lay):
    """방향 기준 그림 한 장. 돌려주는 값: 원래 그림, 출력 배율, 놓인 자리, 출력 크기로 줄인 그림, 좌표 배율."""
    U = ch.get('height', 256) / 100
    half = round(CELL * U / lay['px'] * 1.35) / 2
    size = (round(half * 2),) * 2
    if not os.path.exists(f'{folder}/build/reference/{d}.png'):
        raise SystemExit('방향 기준 그림이 없습니다. draw.py <작업 폴더> turn 을 먼저 하거나, 받은 그림을 build/raw/turn.png 로 저장하세요.')
    raw = clean(np.asarray(Image.open(f'{folder}/build/reference/{d}.png').convert('RGBA')).copy())
    t = next(r for r in lay['turn'] if r['dir'] == d)
    k = U / lay['turn_px']
    off = (half - CELL / 2 * k,) * 2
    G, _ = goal(folder, 'turn', t['cell'], k, size, off)
    ys, gs = np.where((raw[..., 3] > 128).sum(1) > 2)[0], np.where((G > 0.5).sum(1) > 2)[0]
    s = (gs[-1] - gs[0]) / (ys[-1] - ys[0])
    x0, y0 = half - raw.shape[1] / 2 * s, gs[0] - ys[0] * s
    im = warp(raw, s, x0, y0, size)
    near = np.s_[max(0, int(t['head'][1] * k + off[1] - 4 * U)):int(t['head'][1] * k + off[1] + 4 * U)]          # 얼굴 높이에서 그림과 마네킹의 가로 가운데를 맞춘다
    a, b = np.where(im[near][..., 3] > 128)[1], np.where(G[near] > 0.5)[1]
    if len(a) and len(b):
        x0 += (b.min() + b.max() - a.min() - a.max()) / 2
        im = warp(raw, s, x0, y0, size)
    return raw, s, (x0, y0), im, k, off, t


def all_heads(folder, ch, lay):
    """여덟 방향의 기준 머리. 고개를 돌린 칸은 그쪽을 보는 방향의 머리를 쓴다."""
    b, U, out = {**mannequin.BODY, **ch['body']}, ch.get('height', 256) / 100, {}
    for d in DIRS:
        if os.path.exists(f'{folder}/build/reference/{d}.png'):
            raw, s, (x0, y0), _, k, off, t = reference(folder, d, ch, lay)
            top = steady.cut_head(raw, t, k, off[0], s, x0, y0, b['head_h'], b['head_w'], U)
            low = raw[int((t['chin'] * k + off[1] + 3 * U - y0) / s):]
            out[d] = dict(im=top, s=s, front=t['head_front'], tilt=np.degrees(np.arctan2(t['head_up'][0], t['head_up'][1])),
                          head_px=top[top[..., 3] > 200][:, :3], body_px=low[low[..., 3] > 200][:, :3])
    return out


def setup(folder, d):
    """한 방향의 기준: 정확한 키로 맞춘 기준 그림에서 머리 꼭대기 색과 머리 넓이를 잰다."""
    ch, lay = load(f'{folder}/character.json'), load(f'{folder}/build/layout.json')
    U = ch.get('height', 256) / 100                              # 1단위(키의 1/100)의 출력 픽셀
    head_h = ch['body'].get('head_h', 20)
    side = round(CELL * U / lay['px'] * 1.35)
    size, half = (side, side), side / 2
    _, _, _, ref, k, off, t = reference(folder, d, ch, lay)
    chin = int(t['chin'] * k + off[1])
    col = top_colours(ref, head_h * U)
    seen = hair(ref, col, t['head'][0] * k + off[0], t['head'][1] * k + off[1], head_h * U * REACH)
    k = U / lay['px']
    return dict(ch=ch, lay=lay, U=U, head_h=head_h, head_w=ch['body'].get('head_w', 17), size=size, t=t, col=col, want=seen.sum() ** 0.5, ref=ref, chin=chin, elev=load(f'{folder}/motion.json').get('camera_elevation', 6),
                k=k, off=(half - CELL / 2 * k,) * 2, rows=[r for r in lay['rows'] if r['dir'] == d])


def measure(folder, d, p, q, path):
    """장 하나를 자르고, 머리로 잰 배율과 키로 잰 배율을 구한다."""
    n, k, off, U = q['lay']['cells'], q['k'], q['off'], q['U']
    cells, unit, m = cut(path, min(PER, n - p * PER))
    rows = q['rows'][p * PER:p * PER + len(cells)]
    goals = [goal(folder, f'{d}{p + 1}', i, k, q['size'], off) for i in range(len(cells))]
    # 머리 넓이는 자른 그림에서 한 번만 잰다. 크기를 바꾸고 다시 재기를 되풀이하면 오차가 불어난다
    hairs = [hair(c, q['col'], r['head'][0] / unit + m[0], r['head'][1] / unit + m[1], q['head_h'] * q['lay']['px'] / unit * REACH) for c, r in zip(cells, rows)]
    root = [h.sum() ** 0.5 for h in hairs]
    good = [v for v, r in zip(root, rows) if v and r['head_up'][1] > 0.93 and r['head_seen'] > 0.85 and sum(a * b for a, b in zip(r['head_front'], q['t']['head_front'])) > 0.93]
    tall = [v for v in (height(c, h, r, B, k, off, unit, m, U) for c, h, r, (_, B) in zip(cells, hairs, rows, goals)) if v]
    by_head = q['want'] / np.median(good) if len(good) > 1 else None             # 고개가 돌거나 숙이거나 가려진 칸은 뺐다
    by_body = float(np.median(tall)) if len(tall) > 1 else None
    both = [v for v in (by_head, by_body) if v] or [k * unit]
    s = k * unit * float(np.clip(np.prod(both) ** (1 / len(both)) / (k * unit), 0.72, 1.3))
    shape = round(float(by_body / by_head - 1), 3) if by_head and by_body else 0.0      # +면 머리가 몸에 비해 크다
    if by_body and load(f'{folder}/motion.json').get('steady', True) and load(f'{folder}/motion.json').get('one_head', True):
        s = k * unit * float(np.clip(by_body / (k * unit), 0.72, 1.3))          # 머리는 기준 그림에서 가져오므로 몸만 맞춘다
    return cells, rows, goals, hairs, root, unit, m, s, shape


def bake(a):
    folder, d, heads = (*a, None)[:3]
    mo, q = load(f'{folder}/motion.json'), setup(folder, d)
    ch, lay, U, k, off, size, want, head_w = (q[v] for v in ('ch', 'lay', 'U', 'k', 'off', 'size', 'want', 'head_w'))
    n, calm = lay['cells'], mo.get('steady', True)
    one = calm and mo.get('one_head', True)
    out, info, src, locks, scores = [], [], [], [], []
    heads = (heads or all_heads(folder, ch, lay)) if calm else None
    know = steady.learn(heads) if calm else None
    for p in range(sheets(n)):
        cells, rows, goals, hairs, root, unit, (mx, my), s, shape = measure(folder, d, p, q, f'{folder}/build/raw/{d}{p + 1}.png')
        if calm:
            cells, more = steady.recolour(cells, know, 0.4 * U / s)
            scores += more
        ws = [weights(r, k, off, size, U, head_w) for r in rows]
        place = []
        for c, r, (g, _), w in zip(cells, rows, goals, ws):
            cx, cy = r['root'][0], (r['root'][1] + r['head'][1]) / 2                 # 몸 가운데를 붙잡고 크기를 바꾼 자리에서 찾기 시작한다
            bx, by = cx * k + off[0] - (cx / unit + mx) * s, cy * k + off[1] - (cy / unit + my) * s
            dx, dy = align(warp(c, s, bx, by, size, True), g, w, 32)
            place.append((bx + dx, by + dy))
        for i, (c, r, (g, gb), (bx, by)) in enumerate(zip(cells, rows, goals, place)):
            im = warp(c, s, bx, by, size)
            # 디딘 발바닥의 높이를 마네킹 발바닥에 맞춘다
            low = []
            for f in r['feet'].values():
                if f['planted']:
                    fx, fy = f['at'][0] * k + off[0], f['at'][1] * k + off[1]
                    x0, x1 = int(fx - 6 * U), int(fx + 6 * U)
                    y0, y1 = int(fy - 8 * U), int(fy + 7 * U)
                    b = lambda m: np.where((m[y0:y1, x0:x1] > 0.5).sum(1) > 2)[0]
                    p1, p2 = b(im[..., 3] / 255), b(gb)
                    if len(p1) and len(p2):
                        low.append(p2[-1] - p1[-1])
            fix = float(np.clip(max(low, key=abs) if len(low) == 1 else (np.mean(low) if low else 0), -5 * U, 5 * U))
            if fix:
                im = warp(c, s, bx, by + fix, size)
            out.append(im)
            src.append((c, s, bx, by + fix))
            locks.append(hairs[i])
            info.append(dict(cell=p * PER + i, shape=shape, scale=round(s / (k * unit), 3), head=round(float(root[i] * s / want), 3),
                             tone=np.median(c[hairs[i]][:, :3], 0).tolist() if root[i] else None, down=round(fix, 1),
                             move=[round(bx - off[0] + mx * s, 1), round(by - off[1] + my * s + fix, 1)]))
    if calm:
        out, more = steady.run(q, d, mannequin.read(folder)[2], src, locks, scores, heads, one)
        for im, r, e, m in zip(out, q['rows'], info, more):
            h = hair(im, q['col'], r['head'][0] * k + off[0], r['head'][1] * k + off[1], q['head_h'] * U * REACH)
            e.update(m, head=round(float(h.sum() ** 0.5 / want), 3), tone=np.median(im[h][:, :3], 0).tolist() if h.any() else None)
    # 기준점: 캐릭터가 처음 서 있던 바닥. travel 을 줄이면 앞으로 나간 만큼을 되당긴다
    keep = 1 - mo.get('travel', 1.0)
    piv = []
    for i, r in enumerate(q for q in lay['rows'] if q['dir'] == d):
        ox, oy = r['origin']
        rx, ry = r['root']
        piv.append([(ox + (rx - ox) * keep) * k + off[0], (oy + (ry - oy) * keep) * k + off[1]])
    return d, out, piv, info


def main(folder, only):
    ch, mo, lay = load(f'{folder}/character.json'), load(f'{folder}/motion.json'), load(f'{folder}/build/layout.json')
    n = lay['cells']
    references(folder)
    dirs = only or [d for d in DIRS if all(os.path.exists(f'{folder}/build/raw/{d}{p + 1}.png') for p in range(sheets(n)))]
    if not dirs:
        raise SystemExit('그림이 다 모인 방향이 없습니다. draw.py 를 먼저 실행하세요.')
    with ProcessPoolExecutor(min(WORKERS, len(dirs))) as ex:
        heads = all_heads(folder, ch, lay) if mo.get('steady', True) else None
        done = list(ex.map(bake, [(folder, d, heads) for d in dirs]))
    L = R = T = B = 0
    for _, out, piv, _ in done:                      # 모든 방향, 모든 칸이 들어가는 칸 크기 하나
        for im, (px, py) in zip(out, piv):
            y, x = np.where(im[..., 3] > 8)
            L, R, T, B = max(L, px - x.min()), max(R, x.max() - px), max(T, py - y.min()), max(B, y.max() - py)
    W, H = int(np.ceil(max(L, R) + 3)) * 2, int(np.ceil(T + B + 6))
    gx, gy = W // 2, int(np.ceil(T + 3))
    cols = min(n, 4096 // W)
    os.makedirs(f'{folder}/build/sheet', exist_ok=True)
    frames = {}
    for d, out, piv, info in done:
        fr = []
        for im, (px, py) in zip(out, piv):
            o = Image.new('RGBA', (W, H), (0, 0, 0, 0))
            o.paste(Image.fromarray(im, 'RGBA'), (round(gx - px), round(gy - py)))
            fr.append(o)
        frames[d] = fr
        sh = Image.new('RGBA', (W * cols, H * ((n + cols - 1) // cols)), (0, 0, 0, 0))
        for i, f in enumerate(fr):
            sh.paste(f, (i % cols * W, i // cols * H))
        sh.save(f'{folder}/build/sheet/{d}.png')
        save(f'{folder}/build/placed/{d}.json', dict(pivot=piv, cells=info, size=out[0].shape[0], one_head=bool(mo.get('steady', True) and mo.get('one_head', True))))
        for i, im in enumerate(out):
            os.makedirs(f'{folder}/build/placed/{d}', exist_ok=True)
            Image.fromarray(im, 'RGBA').save(f'{folder}/build/placed/{d}/{i:02d}.png')
    ms = [k['ms'] for k in mo['keys']]
    save(f'{folder}/build/sheet/sprite.json', dict(name=mo.get('name', ''), directions=dirs, frames=n, columns=cols, cell=[W, H], pivot=[gx, gy], ms=ms,
                                                   hit_frames=[i for i, k in enumerate(mo['keys']) if k.get('hit')], height_px=ch.get('height', 256)))
    grid = ['NW', 'N', 'NE', 'W', None, 'E', 'SW', 'S', 'SE'] if len(dirs) > 3 else dirs
    c = 3 if len(dirs) > 3 else len(dirs)
    pics = []
    for i in range(n):
        o = Image.new('RGB', (W * c, H * ((len(grid) + c - 1) // c)), (150, 160, 148))
        for g, d in enumerate(grid):
            if d in frames:
                o.paste(frames[d][i], (g % c * W, g // c * H), frames[d][i])
                ImageDraw.Draw(o).text((g % c * W + 8, g // c * H + 6), d, fill=(60, 70, 60))
        pics.append(o)
    strip = Image.new('RGB', (pics[0].width, pics[0].height * 3))        # 팔레트를 하나로 해야 색이 칸마다 튀지 않는다
    for j, i in enumerate((0, n // 2, n - 1)):
        strip.paste(pics[i], (0, pics[0].height * j))
    pal = strip.quantize(255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in pics]
    q[0].save(f'{folder}/build/preview.gif', save_all=True, append_images=q[1:], duration=[max(20, round(m / 10) * 10) for m in ms], loop=0, disposal=1)
    for d, _, _, info in done:
        print(d, '배율', sorted({i['scale'] for i in info}), '머리', min(i['head'] for i in info), '~', max(i['head'] for i in info))
    print(f'{folder}/build/sheet/  칸 {W}x{H}, 기준점 ({gx}, {gy}), {n}칸 {sum(ms) / 1000:.2f}초')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1].rstrip('/\\'), sys.argv[2:])
