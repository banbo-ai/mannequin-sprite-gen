"""칸마다 새로 그린 그림을 이어 재생할 때의 깜박임을 줄인다. bake.py 가 스스로 부르므로 따로 실행하지 않는다.

1) 색: 장마다 다른 색을 방향 기준 그림에 맞춘다.
2) 자리: 머리와 디딘 발을 마네킹 자리에 놓는다. 그 사이의 몸은 높이에 따라 조금씩 나눠 옮긴다.
3) 재사용: 마네킹이 거의 움직이지 않는 칸은 새 그림 대신 이웃 칸의 그림을 움직여서 쓴다.
4) 머리: 방향 기준 그림의 머리 한 장을 모든 칸에 얹는다. 크기가 같고 머리카락 모양이 바뀌지 않는다.

끄려면 motion.json 맨 위에 "steady": false (전부) 또는 "one_head": false (머리만). 머리카락이 크게 날리거나 표정이 바뀌는 동작에서 끈다.
"""
import math

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator
from scipy.signal import fftconvolve

from common import view
from mannequin import BODY, draw, solve

NEAR, NEAR_TIP = 3.0, 6.0         # 몸이 키의 3%, 칼끝이 6%보다 적게 움직이면 같은 그림을 움직여 쓴다. 더 크게 잡으면 칼과 다리가 찌그러진다
JOINTS = [a + s for a in ('shoulder', 'elbow', 'hand', 'knee', 'ankle', 'ball') for s in 'RL'] + ['head', 'hips', 'neck']


# ---------- 색 ----------
def anchors(px, n):
    """대표색."""
    q = Image.fromarray(px[None].astype(np.uint8)).quantize(n, kmeans=3)
    pal = np.array(q.getpalette()[:3 * n], np.float32).reshape(-1, 3)
    return pal[np.bincount(np.asarray(q).ravel(), minlength=n)[:n] > 0.02 * len(px)]


def bins(px):
    """색을 색감 두 축과 밝기로 바꾼 칸 번호. 어두운 머리카락과 갈색 장갑도 색감으로는 갈린다."""
    top = px.max(-1) + 8.0
    f = np.stack([(px[..., 0] - px[..., 2]) / top, (px[..., 1] - px[..., 2]) / top, px @ np.float32([0.3, 0.59, 0.11]) / 255], -1)
    return np.clip(((f + [0.5, 0.5, 0]) * [28, 28, 14]).astype(int), 0, [41, 41, 13])


def teach(head, body):
    """머리 색과 몸 색을 배운다. 표의 값이 +면 머리, -면 옷이나 무기."""
    t = []
    for px in (head, body):
        h = np.zeros((42, 42, 14))
        np.add.at(h, tuple(bins(px.astype(np.float32)).T), 1)
        t.append(nd.gaussian_filter(h, (1.0, 1.0, 0.8)) / len(px))
    return np.clip(np.log((t[0] + 1e-5) / (t[1] + 3e-5)), -3, 3)


def learn(heads):
    """방향 기준 그림 여덟 장에서 머리와 몸의 색을 배운다. 방향마다 따로 배우면 장화처럼 좁은 색이 빠져 방향끼리 색이 달라진다.

    돌려주는 값: 가리는 표, 머리 대표색, 몸 대표색.
    """
    head, body = (np.concatenate([h[v] for h in heads.values()]) for v in ('head_px', 'body_px'))
    return teach(head, body), anchors(head, 8), anchors(body, 14)


def recolour(cells, know, blur):
    """장 하나의 칸들을 한꺼번에 고친다. 머리는 머리 색끼리, 몸은 몸 색끼리, 대표색마다 어긋난 만큼 옮긴다.

    돌려주는 값: 고친 칸들, 자리마다의 머리다움(+면 머리, -면 옷이나 무기).
    """
    table, *pals = know
    score = []
    for c in cells:
        on = c[..., 3] > 0
        v = np.zeros(on.shape, np.float32)
        v[on] = table[tuple(bins(c[on][:, :3].astype(np.float32)).T)]
        core = nd.binary_erosion(c[..., 3] > 200, iterations=max(1, round(2.6 * blur)))
        if core.any():                                                # 테두리의 어두운 외곽선은 색으로 못 가린다. 바로 안쪽을 따른다
            a, b = nd.distance_transform_edt(~core, return_distances=False, return_indices=True)
            v = np.where(on, v[a, b], 0)
        score.append(nd.gaussian_filter(v, blur) / np.maximum(nd.gaussian_filter(on.astype(np.float32), blur), 1e-3))
    solid = [c[..., 3] > 200 for c in cells]
    px = np.concatenate([c[m][:, :3] for c, m in zip(cells, solid)]).astype(np.float32)[::7]
    is_head = np.concatenate([v[m] for v, m in zip(score, solid)])[::7] > 0
    moves = []
    for pal, mine in zip(pals, (px[is_head], px[~is_head])):
        move = np.zeros_like(pal)
        for _ in range(3):
            if len(mine):
                near = np.argmin(((mine[:, None] - (pal - move)[None]) ** 2).sum(-1), 1)
                for j in range(len(pal)):
                    if (near == j).sum() > 60:
                        move[j] = np.clip(pal[j] - np.median(mine[near == j], 0), -28, 28)
        moves.append(move)
    out = []
    for c, sc in zip(cells, score):
        o, m = c.copy(), c[..., 3] > 0
        v = c[m][:, :3].astype(np.float32)
        t = np.clip(sc[m] + 0.5, 0, 1)[:, None]                       # 머리와 옷의 경계에서는 섞는다
        for pal, move, part in zip(pals, moves, (t, 1 - t)):
            w = np.exp(-((v[:, None] - (pal - move)[None]) ** 2).sum(-1) / (2 * 26 ** 2)) + 1e-6
            v = v + part * (w @ move) / w.sum(1, keepdims=True)
        o[m, :3] = np.clip(v, 0, 255).round()
        out.append(o)
    return out, score


# ---------- 옮기기 ----------
def sample(im, X, Y):
    """im 의 (X, Y) 자리를 읽는다. 가장자리가 어둡지 않게 투명도를 곱해서 처리한다."""
    out = np.zeros(X.shape + (4,), np.uint8)
    ys, xs = np.where(im[..., 3] > 0)
    if not len(ys):
        return out
    y0, x0 = max(0, ys.min() - 4), max(0, xs.min() - 4)               # 그림이 있는 곳만 계산한다
    im = im[y0:ys.max() + 5, x0:xs.max() + 5]
    X, Y = X - x0, Y - y0
    ok = (X > -1) & (Y > -1) & (X < im.shape[1]) & (Y < im.shape[0])
    a = im[..., 3:].astype(np.float32) / 255
    pre = np.dstack([im[..., :3] * a, a * 255])
    v = np.stack([nd.map_coordinates(pre[..., j], [Y[ok], X[ok]], order=3, mode='constant') for j in range(4)], -1)
    al = np.clip(v[:, 3:], 0, 255)
    out[ok] = np.hstack([np.clip(np.where(al > 1, v[:, :3] * 255 / np.maximum(al, 1), 0), 0, 255), al]).round().astype(np.uint8)
    return out


def flat(im):
    a = im[..., 3:].astype(np.float32) / 255
    return im[..., :3] * a + 150 * (1 - a)


def match(T, M, F):
    """T(마스크 M)를 F 위에서 옮겨 가며 닮은 정도를 잰다. 밝기 차이는 무시한다."""
    n = M.sum()
    top = lo = hi = 0
    for c in range(3):
        t = (T[..., c] - (T[..., c] * M).sum() / n) * M
        f = F[..., c]
        s1, s2 = fftconvolve(f, M[::-1, ::-1], 'valid'), fftconvolve(f * f, M[::-1, ::-1], 'valid')
        top, lo, hi = top + fftconvolve(f, t[::-1, ::-1], 'valid'), lo + (t * t).sum(), hi + np.maximum(s2 - s1 * s1 / n, 1)
    r = top / np.sqrt(lo * hi)
    y, x = np.unravel_index(np.argmax(r), r.shape)
    return float(r[y, x]), x, y


def seek(head, im, x, y, U):
    """기준 머리가 im 의 어디에 있는지 찾는다. (x, y)에서 벗어난 가로·세로와 닮은 정도를 돌려준다."""
    R, best = int(15 * U), (-1, 0, 0, 1)
    pad = np.pad(im, ((R * 2, R * 2), (R * 2, R * 2), (0, 0)))
    x0, y0 = int(round(x)) + R, int(round(y)) + R
    F = nd.uniform_filter(flat(pad[y0:y0 + 2 * R, x0:x0 + 2 * R]), (2, 2, 0))
    for s in (0.92, 1.0, 1.08, 1.16):
        t = Image.fromarray(head).resize((round(head.shape[1] * s), round(head.shape[0] * s)), Image.BILINEAR)
        t = np.asarray(t)
        if t.shape[0] >= 2 * R or t.shape[1] >= 2 * R:
            continue
        M = (t[..., 3] > 128).astype(np.float32)
        v, a, b = match(flat(t), M, F)
        if v > best[0]:
            best = (v, a + t.shape[1] / 2 - R - (x - round(x)), b + t.shape[0] / 2 - R - (y - round(y)), s)
    return best


def facing(heads, r):
    """그 칸의 고개가 어느 방향 기준 머리와 가장 가까운지, 거기서 몇 도 더 기울었는지."""
    e = max(heads, key=lambda v: float(np.dot(heads[v]['front'], r['head_front'])))
    return e, math.degrees(math.atan2(r['head_up'][0], r['head_up'][1])) - heads[e]['tilt']


def find_head(h, deg, im, x, y, U):
    """기준 머리 h 를 deg 만큼 기울여 im 에서 찾는다. 돌려주는 값: 닮은 정도, (x, y)에서 벗어난 가로와 세로, 크기."""
    w = int(h['im'].shape[0] * h['s'] / 2) * 2 + 1
    t = turned(h, deg, w, w // 2, w // 2)
    ys, xs = np.where(t[..., 3] > 60)
    a, b = min(ys.min(), w - 1 - ys.max()), min(xs.min(), w - 1 - xs.max())      # 가운데가 머리 중심으로 남게 양쪽을 똑같이 자른다
    return seek(t[a:w - a, b:w - b], im, x, y, U)


def same_pose(p, q, near=NEAR, tip=NEAR_TIP):
    """마네킹 자세가 거의 같은 두 칸인가."""
    return max(np.linalg.norm(p[m] - q[m]) for m in JOINTS) <= near and np.linalg.norm(p['tip'] - q['tip']) <= tip


# ---------- 본체 ----------
def turned(h, deg, size, cx, cy, more=1.0):
    """기준 머리 h(가운데가 머리 중심)를 기울여 (cx, cy)에 놓는다."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    w, t = (h['im'].shape[1] - 1) / 2, (h['im'].shape[0] - 1) / 2
    Y, X = np.mgrid[:size, :size].astype(np.float32)
    X, Y = X - cx, Y - cy
    z = h['s'] * more
    return sample(h['im'], (c * X + s * Y) / z + w, (-s * X + c * Y) / z + t)


def cut_head(ref, t, k, off, s, x0, y0, head_h, head_w, U):
    """방향 기준 그림에서 턱 위쪽만 잘라 낸다. ref 는 원래 해상도, s 는 출력 배율, (x0, y0)는 놓인 자리."""
    hx, hy = (t['head'][0] * k + off - x0) / s, (t['head'][1] * k + off - y0) / s
    chin = (t['chin'] * k + off - y0) / s
    r = int(head_h * U / s * 0.95)
    p = np.pad(ref, ((r, r), (r, r), (0, 0)))[int(round(hy)):int(round(hy)) + 2 * r + 1, int(round(hx)):int(round(hx)) + 2 * r + 1].copy()
    line = r + chin - hy
    y = np.arange(2 * r + 1)[:, None]
    soft = 1.2 * U / s
    p[..., 3] = p[..., 3] * np.clip((line + soft - y) / soft, 0, 1)
    lab, n = nd.label(p[..., 3] > 60)
    if n > 1:                                # 머리와 떨어진 어깨 조각은 버린다
        p[(lab != 1 + np.argmax(nd.sum(p[..., 3], lab, range(1, n + 1)))) & (lab > 0), 3] = 0
    return p


def groups(J):
    """마네킹 자세가 거의 같은 칸끼리 묶는다."""
    g = []
    for i in range(len(J)):
        for m in g:
            if all(same_pose(J[i], J[j]) for j in m):
                m.append(i)
                break
        else:
            g.append([i])
    return g


def run(q, d, keys, src, hairs, scores, heads, one_head):
    """src: 칸마다 (자른 그림, 배율, x, y). hairs: 자른 그림 안의 머리카락. scores: 자른 그림의 머리다움. heads: 방향마다 기준 머리. 돌려주는 값: 칸 그림들, 칸마다의 기록."""
    U, k, off, rows, size = q['U'], q['k'], q['off'][0], q['rows'], q['size'][0]
    body, V, n = {**BODY, **q['ch']['body']}, view(d, q['elev']), len(src)
    J = [solve(key, body) for key in keys]
    at = lambda r, p: np.array([r['origin'][0] * k + off + (V @ p)[0] * U, r['origin'][1] * k + off - (V @ p)[1] * U])
    pts = [{m: at(r, j[m]) for m in JOINTS + ['tip']} for r, j in zip(rows, J)]
    Y, X = np.mgrid[:size, :size].astype(np.float32)
    grid = lambda s, dx, dy: sample(s[0], (X - dx - s[2]) / s[1], (Y - dy - s[3]) / s[1])
    first = [grid(s, 0, 0) for s in src]
    pick, lean = zip(*[facing(heads, r) for r in rows])

    # 머리가 마네킹에서 벗어난 양. 방향마다 똑같이 벗어난 만큼은 그림의 버릇이라 두고, 칸마다 다른 만큼만 바로잡는다
    found = []
    for im, r, p, e, a in zip(first, rows, pts, pick, lean):
        if r.get('tipped'):                  # 뒤집힌 머리는 기준 머리와 모양이 달라 그려진 그대로 둔다
            found.append((0.0, 0.0, 0.0, 1.0, None))
            continue
        h = heads[e]
        f = find_head(h, a, im, *p['head'], U)
        a, b = (np.where(m) for m in (nd.map_coordinates(hairs[len(found)].astype(np.float32), [(Y - src[len(found)][3]) / src[len(found)][1], (X - src[len(found)][2]) / src[len(found)][1]], order=1) > 0.4,
                                      (turned(h, a, size, *p['head'])[..., 3] > 128) & (Y < p['head'][1] + 3 * U)))
        apex = (a[1].mean() - b[1].mean(), np.percentile(a[0], 2) - np.percentile(b[0], 2)) if len(a[0]) > 60 else None
        found.append(f + (apex,))
    like = [f[0] for f in found]              # 그려진 머리가 기준 머리와 닮은 정도
    shift = [np.subtract(f[4], f[1:3]) for f in found if f[4] and f[0] > 0.75]
    shift = np.median(shift, 0) if len(shift) > 2 else np.zeros(2)
    found = [(0.61, *(np.array(f[4]) - shift), 1.0, f[4]) if f[0] < 0.65 and f[4] else f for f in found]          # 닮은 자리를 못 찾은 칸은 머리카락의 꼭대기와 가운데로 잡는다
    # 그려진 머리를 그대로 쓸 때, 닮지도 않았고 멀리 벗어난 머리는 팔에 가려 잘못 찾은 것이다. 뒤집힌 머리처럼 옮기지 않는다
    lost = [bool(r.get('tipped')) or (not one_head and v < 0.7 and np.hypot(*f[1:3]) > 5 * U) for v, f, r in zip(like, found, rows)]
    found = [(0.0, 0.0, 0.0, 1.0, None) if q else f for q, f in zip(lost, found)]
    good = [f for f, r in zip(found, rows) if f[0] > 0.6 and r['head_seen'] > 0.8]
    usual = np.clip(np.median([f[1:3] for f in good], 0), -2.5 * U, 2.5 * U) if good else np.zeros(2)
    top = [np.clip(usual - f[1:3], (-5 * U, -9 * U), (5 * U, 9 * U)) if f[0] > 0.45 else np.zeros(2) for f in found]

    # 디딘 발. 신발은 마네킹 발과 모양이 달라 늘 조금 벗어나므로, 발마다 보통 벗어나는 만큼은 둔다
    err = {s: [None] * n for s in 'RL'}
    sil = []
    for i, (im, r, j) in enumerate(zip(first, rows, J)):
        rgb, m, T, names = draw(j, body, V, U, (size, size), (r['origin'][0] * k + off, r['origin'][1] * k + off))
        sil.append((m, T, names))
        for s, f in r['feet'].items():
            o = r['feet']['L' if s == 'R' else 'R']
            if not f['planted'] or (o['planted'] and abs(o['at'][0] - f['at'][0]) * k < 11 * U):
                continue
            fx, fy = f['at'][0] * k + off, f['at'][1] * k + off
            b = np.s_[int(fy - 5 * U):int(fy + 5 * U), int(fx - 10 * U):int(fx + 10 * U)]
            A, G = im[b][..., 3] > 128, m[b]
            if A.sum() > 30 and G.sum() > 30:
                low = lambda v: np.where(v.sum(1) > 2)[0]
                if len(low(A)) and len(low(G)):
                    err[s][i] = (np.where(A)[1].mean() - np.where(G)[1].mean(), low(A)[-1] - low(G)[-1])
    foot = []
    for i, r in enumerate(rows):
        v = {}
        for s in 'RL':
            seen = [e[0] for e in err[s] if e]
            if err[s][i]:
                v[s] = np.array([np.clip(np.clip(np.median(seen), -2 * U, 2 * U) - err[s][i][0], -7 * U, 7 * U), np.clip(-err[s][i][1], -4 * U, 4 * U)])
        foot.append(v)

    def field(i):
        """i번 칸에서 자리마다 옮길 양. 머리에서는 머리만큼, 디딘 발에서는 그 발만큼."""
        r, p = rows[i], pts[i]
        soles = [f['at'][1] * k + off for f in r['feet'].values() if f['planted']] or [f['at'][1] * k + off for f in r['feet'].values()]
        base, neck, hip = np.mean(soles), p['neck'][1], p['hips'][1]
        a = np.clip((base - Y) / max(base - neck, 1), 0, 1)
        o = [a * top[i][0], a * top[i][1]]
        b = np.clip((Y - hip) / max(base - hip, 1), 0, 1)
        fx = {s: r['feet'][s]['at'][0] * k + off for s in 'RL'}
        none = np.zeros(2)
        l, h = sorted('RL', key=lambda s: fx[s])
        w = np.clip((X - fx[l]) / max(fx[h] - fx[l], 1), 0, 1)
        for c in (0, 1):
            o[c] = o[c] + b * ((1 - w) * foot[i].get(l, none)[c] + w * foot[i].get(h, none)[c])
        return o

    out, info = [None] * n, [None] * n
    for g in groups(J):
        # 묶음에서 마네킹과 가장 잘 겹치는 그림을 쓴다
        fit = lambda i: ((first[i][..., 3] > 128) & sil[i][0]).sum() / ((first[i][..., 3] > 128) | sil[i][0]).sum()
        best = max(g, key=fit)
        for i in g:
            a = best
            dx, dy = np.zeros_like(X), np.zeros_like(Y)
            if i != a:
                A, B = (np.array([pts[c][m] for m in JOINTS + ['tip']]) for c in (a, i))
                B2, u = np.unique(B.round(1), axis=0, return_index=True)
                yy, xx = np.mgrid[0:size + 8:8, 0:size + 8:8]
                v = RBFInterpolator(B2, (B - A)[u], kernel='linear', smoothing=1.0)(np.stack([xx.ravel(), yy.ravel()], 1).astype(float)).reshape(*xx.shape, 2)
                dx, dy = (nd.map_coordinates(v[..., c], [Y / 8, X / 8], order=1).astype(np.float32) for c in (0, 1))
                if max(np.abs(np.diff(v, axis=c)).max() / 8 for c in (0, 1)) > 0.45:        # 그림이 접히거나 심하게 늘어나면 제 그림을 쓴다
                    a, dx, dy = i, np.zeros_like(X), np.zeros_like(Y)
            fa = field(a)
            sx, sy = X - dx, Y - dy
            ax, ay = (nd.map_coordinates(f, [sy, sx], order=1, mode='nearest') for f in fa)
            c, s, bx, by = src[a]
            mx, my = straight(sx - ax - X, sy - ay - Y, pts[i]['handR'], pts[i]['tip'], U)
            px, py = (X + mx - bx) / s, (Y + my - by) / s
            im = sample(c, px, py)
            score = nd.map_coordinates(scores[a], [py, px], order=1)
            old = nd.map_coordinates(hairs[a].astype(np.float32), [py, px], order=1) > 0.4
            if one_head and not lost[i]:
                m, T, names = sil[i]
                front = np.isin(T, [names.index(v) for v in ('armR', 'armL', 'handR', 'handL', 'grip', 'blade') if v in names])
                arms = near_line(X, Y, (pts[i]['elbowR'] + pts[i]['handR']) / 2, pts[i]['handR']) < 4 * U                         # 머리 뒤로 넘어가 마네킹에서 안 보이는 팔까지
                arms |= near_line(X, Y, (pts[i]['elbowL'] + pts[i]['handL']) / 2, pts[i]['handL']) < 4 * U
                spot, grew = pts[i]['head'] + usual, found[a][3] if found[a][0] > 0.45 else 1.0
                r = int((body['head_h'] * 0.95 + 14) * U)                      # 머리 둘레만 잘라서 계산한다
                x0, y0 = (int(np.clip(v - r, 0, size - 2 * r)) for v in spot)
                s, at0 = np.s_[y0:y0 + 2 * r, x0:x0 + 2 * r], spot - [x0, y0]
                put = lambda more: turned(heads[pick[i]], lean[i], 2 * r, *at0, more)
                im[s] = wear(im[s], old[s], put(1.0), put(grew), front[s], arms[s], dict(head=at0), V @ J[i]['Rk'], U, score[s], (pts[i]['head'][1] - (rows[i]['chin'] * k + off)) * -1, grew)
            out[i] = im
            info[i] = dict(drawn=a, like=round(like[a], 2), top=[round(float(v), 1) for v in top[a]], foot={s: round(float(v[0]), 1) for s, v in foot[a].items()})
    return out, info


def near_line(X, Y, a, b):
    """점마다 a 와 b 를 잇는 선까지의 거리."""
    v = b - a
    t = np.clip(((X - a[0]) * v[0] + (Y - a[1]) * v[1]) / max(float(v @ v), 1), 0, 1)
    return np.hypot(X - a[0] - t * v[0], Y - a[1] - t * v[1])


def straight(dx, dy, a, b, U):
    """칼 둘레에서는 손잡이와 칼끝의 옮긴 양을 곧게 이어 쓴다. 자리마다 다르게 옮기면 칼이 휜다."""
    size = dx.shape[0]
    Y, X = np.mgrid[:size, :size].astype(np.float32)
    v = b - a
    n = float(np.hypot(*v))
    if n < 4 * U:
        return dx, dy
    t = ((X - a[0]) * v[0] + (Y - a[1]) * v[1]) / n ** 2
    far = np.abs((X - a[0]) * v[1] - (Y - a[1]) * v[0]) / n + np.maximum(0, np.maximum(-t - 0.2, t - 1.15)) * n
    w = np.clip((12 * U - far) / (7 * U), 0, 1)
    w = w * w * (3 - 2 * w)
    out = []
    for f in (dx, dy):
        p, q = nd.map_coordinates(f, [[a[1], b[1]], [a[0], b[0]]], order=1, mode='nearest')
        out.append(f * (1 - w) + (p + (q - p) * t) * w)
    return out


def wear(im, old, new, big, front, arms, p, up, U, score, drop, more):
    """그려진 머리를 지우고 기준 머리를 얹는다. 머리 자리에 있던 옷, 팔, 칼은 머리보다 앞에 있던 것이므로 남긴다.

    big: 그려진 머리가 있던 자리(기준 머리를 그려진 크기로 놓은 것). drop: 턱선까지의 거리. more: 그려진 머리가 기준보다 몇 배 큰가.
    """
    size = im.shape[0]
    Y, X = np.mgrid[:size, :size].astype(np.float32)
    ux, uy = up[0, 2], -up[1, 2]                                    # 머리 꼭대기 쪽
    high = (X - p['head'][0]) * ux + (Y - p['head'][1]) * uy + drop       # 턱선에서 위로 얼마나 떨어졌나
    area = nd.binary_dilation((big[..., 3] > 60) | (new[..., 3] > 60), iterations=round(3 * U)) & (high > -min(1.0 + 8 * max(more - 1, 0), 2.5) * U)
    here = area & (im[..., 3] > 0)
    ahead = nd.binary_dilation(front, iterations=round(2 * U))        # 마네킹의 팔이나 칼이 머리 앞에 있는 곳은 옷 쪽으로, 나머지 머리 자리는 머리 쪽으로 기울인다
    beside = (nd.binary_dilation(front, iterations=round(3 * U)) | arms) & (big[..., 3] <= 60)       # 머리 윤곽 밖이고 팔과 손 둘레면 머리카락이 뚜렷한 곳만 지운다
    hidden = beside & arms & ~nd.binary_dilation(front, iterations=round(U))       # 팔이 머리 뒤로 가려진 길. 손이 머리카락 사이로 조금만 보여 색으로는 못 가리므로 그대로 둔다
    score = score + np.where(hidden, -4.0, np.where(beside, -2.0, np.where(ahead, -0.3, np.where(big[..., 3] > 60, 0.7, 0.4))))
    gone = here & (score > 0)
    gone |= here & old & ~ahead & ~beside & (score > -1.2)                     # 머리 뒤로 넘긴 손처럼 옷 색이 뚜렷한 곳은 남긴다
    stay = nd.binary_opening((im[..., 3] > 0) & ~gone, iterations=2)
    gone |= here & nd.binary_erosion(nd.binary_fill_holes(gone), iterations=1) & ~nd.binary_dilation(stay, iterations=2)
    if not gone.any():
        return im
    # 옷이나 팔이라고 믿을 만한 곳에 붙어 있지 않은 어두운 머리카락과 외곽선 조각도 지운다
    sure = nd.binary_opening(here & ~gone & (score < np.where(big[..., 3] > 60, -1.0, -0.4))) | ((im[..., 3] > 0) & ~area)
    gone |= here & ~nd.binary_dilation(sure, iterations=max(1, round(0.8 * U)))
    around = nd.binary_dilation(area, iterations=round(2 * U))
    lab, n = nd.label((im[..., 3] > 60) & ~gone)
    if n:
        ids = range(1, n + 1)
        rim = np.isin(ids, np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))              # 잘린 가장자리에 닿은 덩어리는 바깥으로 이어진다
        small = (nd.sum(np.ones_like(lab), lab, ids) < 12 * U * U) & ~rim
        loose = (nd.mean(area, lab, ids) > 0.5) & (nd.mean(ahead | beside, lab, ids) < 0.3) & ~rim
        gone |= np.isin(lab, np.where(small | loose)[0] + 1) & around & ~hidden
    solid = (im[..., 3] > 60) & ~gone
    solid |= (nd.binary_fill_holes(solid) | nd.binary_closing(solid, iterations=2)) & beside & ~old & (im[..., 3] > 60)        # 손목의 살빛이 머리로 잘못 읽혀 난 구멍
    gone &= ~solid
    gone |= (im[..., 3] > 0) & around & ~nd.binary_dilation(solid, iterations=2)       # 옅게 남은 테두리
    keep = im.copy()
    keep[gone, 3] = 0
    rest, cover = keep[..., 3] > 128, new[..., 3] > 128
    hole = nd.binary_closing(np.pad(rest | cover, 12), iterations=4)[12:-12, 12:-12] & gone & ~cover & (high < 6 * U) & nd.binary_dilation(rest, iterations=round(2 * U))       # 머리와 옷 사이의 틈은 가까운 옷이나 목의 색으로 메운다
    if hole.any() and rest.any():
        a, b = nd.distance_transform_edt(~rest, return_distances=False, return_indices=True)
        keep[hole] = keep[a[hole], b[hole]]
        keep[hole, 3] = 255
    over = nd.gaussian_filter((rest & area & nd.binary_opening(rest & area, iterations=1)).astype(np.float32), 0.5)
    a = new[..., 3:].astype(np.float32) / 255 * (1 - over)[..., None]
    b = keep[..., 3:].astype(np.float32) / 255
    al = a + b * (1 - a)
    rgb = (new[..., :3] * a + keep[..., :3] * b * (1 - a)) / np.maximum(al, 1e-4)
    return np.dstack([np.clip(rgb, 0, 255), al * 255]).round().astype(np.uint8)
