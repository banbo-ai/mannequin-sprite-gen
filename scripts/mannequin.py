"""3D 마네킹으로 동작을 짜고, 여덟 방향 안내 그림과 미리보기를 만든다.

  python mannequin.py preview <작업 폴더>   동작을 GIF로 본다. 사람이 보고 승인하는 단계
  python mannequin.py guide   <작업 폴더>   그림 AI에 줄 안내 그림(한 장 8칸)과 좌표를 만든다
  python mannequin.py fit     <작업 폴더>   원화 옆에 마네킹을 세워 머리·다리 비율을 비교한다

동작은 motion.json, 체형은 character.json 의 body 에서 읽는다. 길이는 모두 '키 = 100' 기준이다.
축: x = 캐릭터의 오른쪽, y = 앞, z = 위.  각도: turn 은 +가 왼쪽, lean 은 +가 앞으로 숙임, tilt 는 +가 오른쪽.
"""
import copy
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from common import CELL, DIRS, PER, SHEET, WORKERS, cell_box, load, save, sheets, view

BODY = dict(head_h=20, head_w=17, neck=3, torso=28, shoulder_w=22, hip_w=11, arm=28, hand=10, foot=11, limb=3.4,
            weapon_len=42, weapon_w=5, guide_head=1.0)
GREY, DARK, FACE = (206, 210, 218), (96, 104, 120), (48, 54, 68)
RIGHT, LEFT, RED = (240, 128, 48), (58, 130, 230), (214, 34, 46)
LIGHT = np.array([-0.35, 0.65, 0.67])
TIPPED = 0.5          # 공중에서 머리 꼭대기가 화면 위쪽과 60도 넘게 벌어지면 '뒤집힌 칸'으로 다룬다


# ---------- 뼈대 ----------
def rot(turn=0.0, lean=0.0, tilt=0.0):
    t, l, s = map(math.radians, (turn, lean, tilt))
    z = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    x = np.array([[1, 0, 0], [0, math.cos(l), math.sin(l)], [0, -math.sin(l), math.cos(l)]])
    y = np.array([[math.cos(s), 0, math.sin(s)], [0, 1, 0], [-math.sin(s), 0, math.cos(s)]])
    return z @ x @ y


def spin(g):
    """몸을 통째로 돌리는 회전. angle +는 앞으로 구름, -는 뒤로 구름. bank 는 도는 축을 옆으로 기울이고 yaw 는 축을 왼쪽으로 튼다."""
    q = rot(g.get('yaw', 0), 0, g.get('bank', 0))
    return q @ rot(0, g['angle'], 0) @ q.T


def turning(key):
    """몸이 뒤집히는 중인가. 0도와 360도는 똑바로 선 자세다."""
    return 'spin' in key and abs((key['spin']['angle'] + 180) % 360 - 180) > 0.5


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def aim(yaw, pitch):
    """yaw 0 = 앞, +90 = 왼쪽.  pitch + = 위."""
    y, p = math.radians(yaw), math.radians(pitch)
    return np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])


def two_bone(root, target, a, b, pole):
    """두 마디 관절. 닿지 않으면 닿는 데까지만 뻗고, 모자란 길이를 함께 돌려준다."""
    v = target - root
    full = np.linalg.norm(v)
    d = min(max(full, abs(a - b) + 0.5), (a + b) * 0.998)
    n = unit(v)
    p = unit(pole - n * (pole @ n))
    c = (a * a + d * d - b * b) / (2 * a * d)
    mid = root + n * a * c + p * a * math.sqrt(max(0.0, 1 - c * c))
    return mid, root + n * d, max(0.0, full - (a + b))


def solve(key, body):
    b = {**BODY, **body}
    leg = 100 - b['head_h'] - b['neck'] - b['torso']
    ankle = 4.0
    thigh, shin = (leg - ankle) * 0.51, (leg - ankle) * 0.49
    upper, fore = b['arm'] * 0.52, b['arm'] * 0.48
    J, short = {}, {}
    ball = b['foot'] * 0.62
    for s in 'RL':
        f = key['foot_' + s]
        x, y, z = f['at']
        yaw, heel = math.radians(f.get('turn', 0)), math.radians(f.get('heel', 0))
        fwd = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        toe = np.array([x, y, z], float) + fwd * ball
        J['ball' + s] = toe + np.array([0, 0, 1.6])
        J['ankle' + s] = toe - fwd * (ball * math.cos(heel) - ankle * math.sin(heel)) + np.array(
            [0, 0, ball * math.sin(heel) + ankle * math.cos(heel)])
        J['fwd' + s] = fwd
    h = key['hips']
    Rh = rot(h.get('turn', 0), h.get('lean', 0), h.get('tilt', 0))
    hx, hy = h['at']
    loose = turning(key)
    # spin 을 쓰는 동작에서는 손과 발의 높이를 뛰지 않은 몸에서 잰다. 뛴 만큼(air) 몸과 함께 올라간다.
    lift = np.array([0, 0, h.get('air', 0) if 'spin' in key else 0], float)
    # 골반 높이: 디딘 두 발이 모두 닿는 가장 높은 자리를 구한 뒤, drop 만큼만 낮춘다.
    top = leg
    for s in 'RL':
        if key['foot_' + s]['at'][2] <= 0 and not loose:
            side = Rh[:, 0] * (b['hip_w'] / 2) * (1 if s == 'R' else -1)
            q = J['ankle' + s] - np.array([hx, hy, 0]) - side
            reach = (thigh + shin) * 0.985
            top = min(top, q[2] + math.sqrt(max(4.0, reach ** 2 - q[0] ** 2 - q[1] ** 2)))
    hips = np.array([hx, hy, top - h.get('drop', 0) + h.get('air', 0)], float)
    c, hd = key['chest'], key.get('head', {})
    Rc = rot(c.get('turn', 0), c.get('lean', 0), c.get('tilt', 0))
    Rk = rot(hd.get('turn', 0), hd.get('lean', 0), hd.get('tilt', 0))
    waist = hips + Rh[:, 2] * b['torso'] * 0.32
    neck = waist + Rc[:, 2] * b['torso'] * 0.68
    J.update(hips=hips, waist=waist, neck=neck,
             head=neck + unit(Rc[:, 2] + Rk[:, 2]) * b['neck'] + Rk[:, 2] * b['head_h'] * 0.5)
    for s, k in (('R', 1), ('L', -1)):
        J['ankle' + s], J['ball' + s] = J['ankle' + s] + lift, J['ball' + s] + lift
        J['hip' + s] = hips + Rh[:, 0] * k * b['hip_w'] / 2
        e = key.get('knee_' + s)                         # 적지 않으면 무릎은 발끝 쪽으로 굽는다
        pole = np.array(e, float) if e else J['fwd' + s] + Rh[:, 0] * k * 0.25
        J['knee' + s], J['ankle' + s], short['다리' + s] = two_bone(J['hip' + s], J['ankle' + s], thigh, shin, pole)
        J['shoulder' + s] = neck + Rc[:, 0] * k * b['shoulder_w'] / 2 - Rc[:, 2] * 2.5
        t = np.array(key['hand_' + s], float) + np.array([hx, hy, 0]) + lift
        e = key.get('elbow_' + s)
        pole = np.array(e, float) if e else Rc @ np.array([0.7 * k, -0.6, -0.8])
        J['elbow' + s], J['hand' + s], short['팔' + s] = two_bone(J['shoulder' + s], t, upper, fore, pole)
    J['fistR'], J['fistL'] = key.get('fist_R', 0.3), key.get('fist_L', 0.3)
    J['blade'] = np.array(key['aim'], float) if len(key['aim']) == 3 else aim(*key['aim'])
    J['up'] = np.array([0, 0, 1.0])                      # 발등 쪽. 몸을 돌리면 발도 함께 돈다
    if loose:                                            # 웅크린 자세를 골반 둘레로 통째로 돌린다
        S = spin(key['spin'])
        for n in J:
            if n[:4] == 'fist':
                continue
            J[n] = S @ J[n] if n in ('up', 'blade', 'fwdR', 'fwdL') else hips + S @ (J[n] - hips)
        Rh, Rc, Rk = S @ Rh, S @ Rc, S @ Rk
    J['edge'] = np.array(key.get('_edge', [0, 0, 1.0]), float)
    J['tip'] = J['handR'] + J['blade'] * b['weapon_len']
    J.update(Rh=Rh, Rc=Rc, Rk=Rk, short=short, planted={s: key['foot_' + s]['at'][2] <= 0 and not loose and not lift[2] > 0 for s in 'RL'})
    return J


def edges(keys, body):
    """칼날 면은 칼끝이 움직이는 쪽을 향하게 한다. 어긋나면 옆면으로 치는 것처럼 보인다."""
    tips = [solve(k, body)['tip'] for k in keys]
    n, last = len(keys), np.array([0, 0, 1.0])
    for i, k in enumerate(keys):
        v = tips[min(i + 1, n - 1)] - tips[max(i - 1, 0)]
        d = solve(k, body)['blade']
        e = v - d * (v @ d)
        if np.linalg.norm(e) > 6:
            last = unit(e)
        e = last - d * (last @ d)
        k['_edge'] = unit(e if np.linalg.norm(e) > 0.1 else np.cross(d, [1, 0, 0])).tolist()


# ---------- 손 ----------
def palm_frame(J, s, hold):
    """손의 세 방향: 손가락이 뻗는 쪽, 손바닥이 보는 쪽, 엄지 쪽. 무기를 쥔 손은 엄지가 칼날 쪽에 온다."""
    side = 1 if s == 'R' else -1
    f = unit(J['hand' + s] - J['elbow' + s])
    inward = -side * J['Rc'][:, 0]                       # 힘을 뺀 손바닥은 몸 쪽을 본다
    if hold:
        d = J['blade']
        flat = lambda v: v - d * (v @ d)
        n = unit(flat(f) + 0.35 * np.cross(unit(flat(inward)), d) * side)      # 팔과 칼이 나란해도 손이 뒤집히지 않게
        return n, np.cross(d, n) * side, d, f
    q = unit(inward - f * (inward @ f))
    return f, q, np.cross(f, q) * side, f


def hand(J, s, b, col, hold, curl, cap, ell):
    """손목, 손바닥, 두 마디씩 굽는 네 손가락, 엄지. 손목 자리를 돌려준다."""
    n, q, t, f = palm_frame(J, s, hold)
    h, c, tag = b['hand'] / 10, J['hand' + s], 'hand' + s
    light, dark = tuple(min(255, v * 1.16) for v in col), tuple(v * 0.78 for v in col)
    if hold:                                             # 손잡이가 손바닥과 손가락 사이를 지난다
        m = unit(n * 0.7 + f * 0.3)
        wrist = c - q * 1.3 * h - m * 4.6 * h
        root = c - q * 1.5 * h + n * 1.3 * h
        curl = 1.0
    else:
        m, wrist = f, c - f * 3.6 * h
        root = wrist + f * 4.9 * h
    across = unit(t - m * (t @ m))
    R = np.stack([across, m, np.cross(across, m)], 1)
    ell(wrist + (root - wrist) * 0.55, R, (2.35 * h, 3.2 * h, 1.25 * h), col, tag)
    for i, long in enumerate((0.94, 1.06, 1.0, 0.82)):                         # 검지부터 새끼손가락
        p, a = root + across * (1.75 - 1.15 * i) * h, math.radians(8 + 48 * curl + 4 * i)
        for step, bend in ((2.3, 0), (1.9, 20 + 72 * curl), (1.4, 14 + 52 * curl)):
            a += math.radians(bend)
            e = p + (m * math.cos(a) + q * math.sin(a)) * step * long * h
            cap(p, e, 0.72 * h, 0.64 * h, light if i % 2 == 0 else col, tag)
            p = e
    p = wrist + m * 1.3 * h + across * 1.7 * h + q * 0.4 * h
    if hold:
        a, e = c + across * 2.6 * h - n * 1.4 * h + q * 0.9 * h, c + across * 2.3 * h + n * 0.7 * h + q * 2.0 * h
    else:
        a, e = p + (m * 1.7 + across * (1.5 - curl) + q * 0.7) * h, p + (m * 3.3 + across * (1.7 - 2.2 * curl) + q * (1.1 + 1.2 * curl)) * h
    ell(wrist, np.eye(3), (1.75 * h,) * 3, DARK, tag)
    cap(p, a, 0.95 * h, 0.8 * h, dark, tag)
    cap(a, e, 0.8 * h, 0.66 * h, dark, tag)
    return wrist


# ---------- 그리기 ----------
def parts(J, body):
    b = {**BODY, **body}
    r, out = b['limb'], []
    cap = lambda p, q, r0, r1, c, tag='': out.append(('cap', p, q, r0, r1, c, tag))
    ell = lambda p, R, rad, c, tag='': out.append(('ell', p, R, rad, c, tag))
    ell(J['hips'] + J['Rh'][:, 2] * 1.5, J['Rh'], (b['hip_w'] * 0.78, 5.2, 6.0), GREY)
    cap(J['hips'], J['waist'] + J['Rc'][:, 2] * 3, 5.0, 5.2, DARK)
    ell(J['waist'] + (J['neck'] - J['waist']) * 0.60, J['Rc'], (b['shoulder_w'] * 0.45, 6.2, b['torso'] * 0.38), GREY)
    cap(J['neck'] - J['Rc'][:, 2] * 3, J['head'] - J['Rk'][:, 2] * b['head_h'] * 0.3, 2.6, 2.6, DARK)
    # 그림 AI는 머리 공 바깥에 머리카락을 덧그린다. guide_head 로 공을 줄이면(턱은 그대로) 머리카락까지 원래 크기에 들어온다.
    hw, hh = b['head_w'] / 2 * b['guide_head'], b['head_h'] / 2 * b['guide_head']
    J = {**J, 'head': J['head'] - J['Rk'][:, 2] * (b['head_h'] / 2 - hh)}
    ell(J['head'], J['Rk'], (hw, hw * 1.04, hh), GREY, 'head')
    f = J['Rk']
    ell(J['head'] + f @ np.array([0, hw * 0.80, -hh * 0.10]), f, (hw * 0.62, hw * 0.30, hh * 0.13), FACE, 'head')
    ell(J['head'] + f @ np.array([0, hw * 0.88, -hh * 0.36]), f, (hw * 0.13, hw * 0.24, hh * 0.30), FACE, 'head')
    for s, col in (('R', RIGHT), ('L', LEFT)):
        hold = s == 'R' and b['weapon_len'] > 0
        end = dict(J, **{'hand' + s: hand(J, s, b, col, hold, J['fist' + s], cap, ell)})       # 팔뚝은 손목까지만
        for a, m, z, r0, r1, r2 in (('hip', 'knee', 'ankle', r * 1.35, r * 1.1, r * 0.82),
                                    ('shoulder', 'elbow', 'hand', r * 0.98, r * 0.82, r * 0.68)):
            A, M, Z = J[a + s], J[m + s], end[z + s]
            tag = 'arm' + s if a == 'shoulder' else ''
            cap(A, M, r0, r1, GREY, tag)
            cap(M, Z, r1, r2, GREY, tag)
            ell(M, np.eye(3), (r1 * 1.08,) * 3, DARK, tag)
            cap(M + (Z - M) * 0.55, M + (Z - M) * 0.78, r2 * 1.35, r2 * 1.3, col, tag)
        ell(J['shoulder' + s], np.eye(3), (r * 1.15,) * 3, DARK)
        heel = J['ankle' + s] - unit(J['ball' + s] - J['ankle' + s]) * 1.0
        low = J['up']
        cap(heel - low * 0.9, J['ball' + s] + low * 0.5, 2.9, 2.5, col, 'foot' + s)
        cap(J['ball' + s] + low * 0.5, J['ball' + s] + J['fwd' + s] * b['foot'] * 0.28 + low * 0.3, 2.5, 1.9, col, 'foot' + s)
    if b['weapon_len'] > 0:
        d, e = J['blade'], J['edge']
        R = np.stack([e, np.cross(d, e), d], 1)
        L = b['weapon_len']
        cap(J['handR'] - d * 5, J['handR'] + d * 4, 1.2, 1.2, DARK, 'grip')
        ell(J['handR'] + d * 5, R, (b['weapon_w'] * 0.8, 1.6, 1.3), DARK, 'grip')
        ell(J['handR'] + d * (5 + (L - 5) / 2), R, (b['weapon_w'] / 2, 1.0, (L - 5) / 2), RED, 'blade')
    return out


def draw(J, body, V, px, size, origin):
    """깊이 버퍼로 그린다. 돌려주는 값: RGB, 불투명도, 부위 번호표, 부위 이름."""
    w, h = size
    Z = np.full((h, w), -1e9, np.float32)
    C = np.zeros((h, w, 3), np.float32)
    T = np.zeros((h, w), np.uint8)
    names = ['', '']
    light = unit(LIGHT)

    def put(cx, cy, cz, M, ext, col, tag):
        x0, x1 = max(0, int(cx - ext[0]) - 1), min(w, int(cx + ext[0]) + 2)
        y0, y1 = max(0, int(cy - ext[1]) - 1), min(h, int(cy + ext[1]) + 2)
        if x0 >= x1 or y0 >= y1:
            return
        u = np.arange(x0, x1, dtype=np.float32)[None] - cx
        v = cy - np.arange(y0, y1, dtype=np.float32)[:, None]
        B = M[0, 2] * u + M[1, 2] * v
        D = B * B - M[2, 2] * (M[0, 0] * u * u + 2 * M[0, 1] * u * v + M[1, 1] * v * v - 1)
        ok = D > 0
        z = (-B + np.sqrt(np.where(ok, D, 0))) / M[2, 2]
        s = np.s_[y0:y1, x0:x1]
        ok &= z + cz > Z[s]
        if not ok.any():
            return
        n = np.stack([M[0, 0] * u + M[0, 1] * v + M[0, 2] * z, M[0, 1] * u + M[1, 1] * v + M[1, 2] * z, B + M[2, 2] * z], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        shade = 0.50 + 0.50 * np.clip(n @ light, 0, 1) + 0.06 * n[..., 2]
        Z[s][ok] = (z + cz)[ok]
        C[s][ok] = (np.array(col, np.float32) * shade[..., None])[ok]
        T[s][ok] = tag

    for p in parts(J, body):
        tag = p[-1]
        if tag and tag not in names:
            names.append(tag)
        k = names.index(tag) if tag else 1
        if p[0] == 'ell':
            c, R, rad = V @ p[1] * px, V @ p[2], np.array(p[3]) * px
            S = R @ np.diag(rad ** 2) @ R.T
            put(origin[0] + c[0], origin[1] - c[1], c[2], np.linalg.inv(S), np.sqrt(np.diag(S)), p[4], k)
        else:
            a, q = V @ p[1] * px, V @ p[2] * px
            n = max(2, int(np.hypot(*(q - a)[:2]) / max(2.5, 0.3 * min(p[3], p[4]) * px)) + 2)
            for t in np.linspace(0, 1, n):
                c, r = a + (q - a) * t, (p[3] + (p[4] - p[3]) * t) * px
                put(origin[0] + c[0], origin[1] - c[1], c[2], np.eye(3) / r ** 2, (r, r), p[5], k)
    # 겹친 팔다리가 구분되도록 깊이가 크게 바뀌는 곳에 어두운 선을 넣는다.
    ys, xs = np.where((Z > -1e8).any(1))[0], np.where((Z > -1e8).any(0))[0]
    s = np.s_[max(0, ys[0] - 1):ys[-1] + 2, max(0, xs[0] - 1):xs[-1] + 2] if len(ys) else np.s_[:0, :0]
    z = np.pad(Z[s], 1, constant_values=-1e9)
    near = np.maximum(np.maximum(z[:-2, 1:-1], z[2:, 1:-1]), np.maximum(z[1:-1, :-2], z[1:-1, 2:]))
    C[s][(Z[s] > -1e8) & (near - Z[s] > 1.6 * px)] *= 0.45
    return np.clip(C, 0, 255).astype(np.uint8), (Z > -1e8), T, names


def picture(J, body, V, px, size, origin):
    """두 배 크기로 그린 뒤 줄여 가장자리를 부드럽게 한다."""
    rgb, a, T, names = draw(J, body, V, px * 2, (size[0] * 2, size[1] * 2), (origin[0] * 2, origin[1] * 2))
    pre = np.dstack([rgb * a[..., None], a * 255]).astype(np.uint8)
    im = np.asarray(Image.fromarray(pre, 'RGBA').resize(size, Image.BOX)).astype(np.float32)
    im[..., :3] = np.where(im[..., 3:] > 0, im[..., :3] * 255 / np.maximum(im[..., 3:], 1), 0)
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8), 'RGBA'), T[::2, ::2], names


# ---------- 동작 ----------
def read(folder):
    ch, mo = load(f'{folder}/character.json'), load(f'{folder}/motion.json')
    keys = mo['keys']
    for i, k in enumerate(keys):          # 적지 않은 값은 앞 칸의 값을 이어받는다
        if i:
            for n, v in keys[i - 1].items():
                if n not in k and n not in ('name', 'say', 'ms', 'hit'):
                    k[n] = copy.deepcopy(v)
    first = next((i for i, k in enumerate(keys) if 'spin' in k), 0)
    for k in keys[:first]:                # 처음 도는 칸 앞은 0도로 채워 부드럽게 이어지게 한다
        k['spin'] = {**keys[first]['spin'], 'angle': 0}
    edges(keys, ch['body'])
    return ch, mo, keys


def blend(a, b, t):
    if isinstance(a, dict):
        return {k: blend(a.get(k, 0), b.get(k, 0), t) for k in set(a) | set(b)}
    if isinstance(a, (list, tuple)):
        return [blend(x, y, t) for x, y in zip(a, b)]
    return a + (b - a) * t if isinstance(a, (int, float)) and isinstance(b, (int, float)) else a


def between(a, b, t):
    k = {n: blend(a[n], b.get(n, a[n]), t) for n in a if n not in ('name', 'say', 'ms', 'hit', 'aim')}
    u, v = aim(*a['aim']), aim(*b['aim'])
    w = math.acos(max(-1, min(1, float(u @ v))))
    k['aim'] = (u if w < 1e-4 else (math.sin((1 - t) * w) * u + math.sin(t * w) * v) / math.sin(w)).tolist()
    if '_edge' in a and '_edge' in b:     # 칼날 면은 앞뒤가 같다. 두 칸이 서로 반대로 적혀 있으면 한쪽을 뒤집어야 중간에서 칼이 실처럼 가늘어지지 않는다
        d = (spin(k['spin']) if turning(k) else np.eye(3)) @ np.array(k['aim'])
        e, f = np.array(a['_edge'], float), np.array(b['_edge'], float)
        e = e + ((f if e @ f >= 0 else -f) - e) * t
        e = e - d * (e @ d)
        k['_edge'] = unit(e if np.linalg.norm(e) > 0.1 else np.cross(d, [1, 0, 0])).tolist()
    return k


def report(keys, body):
    """그림을 그리기 전에 뼈대에서 먼저 잡아야 할 문제를 적는다."""
    bad = []
    deg = lambda a, m, b: 180 - math.degrees(math.acos(max(-1, min(1, float(unit(a - m) @ unit(b - m))))))
    for i, k in enumerate(keys):
        J = solve(k, body)
        if abs(k['hips'].get('lean', 0)) > 75 and not J['planted']['R'] and not J['planted']['L']:
            bad.append(f"{i + 1}번 골반을 {k['hips']['lean']:.0f}도 숙임. 몸을 통째로 돌리려면 hips 의 lean 대신 spin 을 쓴다(무릎이 반대로 꺾인다)")
        under = min(float(J[m][2]) for m in ('head', 'neck', 'hips', 'handR', 'handL', 'kneeR', 'kneeL', 'ankleR', 'ankleL'))
        if under < 0:
            bad.append(f'{i + 1}번 몸이 바닥 아래로 {-under:.0f}만큼 내려감. air 를 올린다')
        for n, v in J['short'].items():
            if v > 1.0:
                bad.append(f'{i + 1}번 {n[:-1]}({n[-1]})가 {v:.0f}만큼 닿지 않음')
        for s in 'RL':
            bend = deg(J['hip' + s], J['knee' + s], J['ankle' + s])
            if J['planted'][s] and bend > 100:
                bad.append(f'{i + 1}번 디딘 무릎({s})이 {bend:.0f}도 굽음')
            if i and J['planted'][s] and solve(keys[i - 1], body)['planted'][s]:
                a, b = np.array(keys[i - 1]['foot_' + s]['at'][:2]), np.array(k['foot_' + s]['at'][:2])
                if np.hypot(*(b - a)) > 1:
                    bad.append(f'{i + 1}번 디딘 발({s})이 {np.hypot(*(b - a)):.0f}만큼 미끄러짐')
    if any(turning(k) for k in keys):
        J = [solve(k, body) for k in keys]
        for p in range(sheets(len(keys))):    # 크기는 똑바로 서서 발을 디딘 칸으로 맞춘다
            if sum(j['Rk'][2, 2] > 0.93 and any(j['planted'].values()) for j in J[p * PER:p * PER + PER]) < 2:
                bad.append(f'{p + 1}번째 장에 똑바로 서서 발을 디딘 칸이 둘보다 적음. 그림의 크기를 맞추기 어렵다')
    return bad


def _one(a):
    J, body, d, elev, px, size, origin = a
    return picture(J, body, view(d, elev), px, size, origin)


def preview(folder):
    ch, mo, keys = read(folder)
    body, elev, fps = ch['body'], mo.get('camera_elevation', 6), 30
    for x in report(keys, body) or ['뼈대 검사: 문제 없음']:
        print(' ', x)
    seq = []                              # 칸마다 다음 자세로 옮겨 가는 중간 자세를 넣어 부드럽게 보여 준다
    for i, k in enumerate(keys):
        nxt, n = keys[(i + 1) % len(keys)] if i + 1 < len(keys) else k, max(1, round(k['ms'] * fps / 1000))
        move = min(n, 2)                  # 앞에서는 멈춰 있고 끝에서 움직인다: 강약이 보인다
        for j in range(n):
            t = max(0, j - (n - move)) / move
            seq.append(between(k, nxt, t))
    order = ['NW', 'N', 'NE', 'W', None, 'E', 'SW', 'S', 'SE']
    W, H, px, gy = 400, 330, 2.0, 272
    J, find, use = [], {}, []             # 멈춰 있는 동안의 같은 자세는 한 번만 그린다
    for k in seq:
        q = json.dumps(k, sort_keys=True, default=float)
        if q not in find:
            find[q] = len(J)
            J.append(solve(k, body))
        use.append(find[q])
    pts = np.array([[view(d, elev) @ j[m] for m in ('head', 'tip', 'handL', 'ankleR', 'ankleL')] for j in J for d in order if d]).reshape(-1, 3)
    wide, top = np.abs(pts[:, 0]).max() + 12, pts[:, 1].max() + 14
    if any(k['hips'].get('air', 0) > 0 for k in keys) and (wide * px > W / 2 or top * px > gy):          # 높이 뛰는 동작은 칼끝까지 보이게 줄인다
        px = min(W / 2 / wide, (H - 30) / (top + 14))
        gy = round(H - 16 - 14 * px)
    jobs = [(j, body, d, elev, px, (W, H), (W // 2, gy)) for j in J for d in order if d]
    with ProcessPoolExecutor(WORKERS) as ex:
        pics = list(ex.map(_one, jobs, chunksize=8))
    frames = []
    for n in use:
        at = n * len(DIRS)
        o = Image.new('RGB', (W * 3, H * 3), (238, 234, 226))
        t = ImageDraw.Draw(o)
        for g, d in enumerate(order):
            if d:
                o.paste(pics[at][0], (g % 3 * W, g // 3 * H), pics[at][0])
                t.text((g % 3 * W + 8, g // 3 * H + 6), d, fill=(120, 110, 96))
                at += 1
        frames.append(o)
    os.makedirs(f'{folder}/build', exist_ok=True)
    pal = [f.quantize(96, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(f'{folder}/build/mannequin.gif', save_all=True, append_images=pal[1:], duration=[30] * (len(pal) - 1) + [500], loop=0, disposal=1)
    print(f'{folder}/build/mannequin.gif  {len(frames)}장 {len(frames) / fps:.2f}초')


TURN = ['S', 'SE', 'E', 'NE', 'N', 'NW', 'W', 'SW']          # 방향 기준 그림 한 장에 놓는 순서


def _size(a):
    """배율을 정하려고 작게 그려 윤곽의 왼쪽, 위, 오른쪽, 아래를 잰다. 단위는 키 = 100."""
    J, body, d, elev = a
    _, m, _, _ = draw(J, body, view(d, elev), 1.5, (450, 390), (225, 255))
    x, y = np.where(m.any(0))[0], np.where(m.any(1))[0]
    return (x[0] - 225) / 1.5, (255 - y[0]) / 1.5, (x[-1] - 225) / 1.5, (255 - y[-1]) / 1.5


def record(J, body, d, elev, px, origin, T, names, cell):
    """그리기 지시문, 맞추기, 검사가 함께 쓰는 칸별 좌표."""
    V = view(d, elev)
    at = lambda q: [round(float(origin[0] + (V @ q)[0] * px), 1), round(float(origin[1] - (V @ q)[1] * px), 1)]
    floor = np.array([1, 1, 0])
    r = dict(dir=d, cell=cell, head=at(J['head']), top=at(J['head'] + J['Rk'][:, 2] * body.get('head_h', 20) / 2), root=at(J['hips'] * floor), origin=[round(float(v), 1) for v in origin],
             head_up=[round(float(v), 3) for v in V @ J['Rk'][:, 2]], head_front=[round(float(v), 3) for v in V @ J['Rk'][:, 1]],
             chin=at(J['head'] - J['Rk'][:, 2] * body.get('head_h', 20) / 2)[1], chest=at(J['neck'])[1], belt=at(J['hips'])[1],
             knee=at((J['kneeR'] + J['kneeL']) / 2)[1], lean=round(math.degrees(math.acos(max(-1, min(1, J['Rc'][2, 2]))))),
             feet={s: dict(at=at(J['ball' + s] * floor), planted=J['planted'][s]) for s in 'RL'})
    if V[1] @ J['Rk'][:, 2] < TIPPED and not any(J['planted'].values()):                    # 공중에서 뒤집힌 칸은 몸통이 향하는 쪽과 두 발의 실제 자리도 적는다
        u = V @ unit(J['neck'] - J['hips'])
        r.update(tipped=True, torso_up=[round(float(v), 3) for v in u], soles={s: at(J['ball' + s]) for s in 'RL'})
    b = {**BODY, **body}
    ball = math.pi * b['head_w'] * b['head_h'] / 4 * (b['guide_head'] * px) ** 2
    r['head_seen'] = round(min(1.0, float((T == names.index('head')).sum()) / ball), 2)          # 팔이나 칼에 가려지지 않은 비율
    if 'blade' in names:
        P, Q, k = np.array(at(J['handR'])), np.array(at(J['tip'])), names.index('blade')
        near = lambda x, y: (T[max(0, int(y) - 2):int(y) + 3, max(0, int(x) - 2):int(x) + 3] == k).any()
        r.update(hand=P.tolist(), tip=Q.tolist(), blade_toward=round(float((V @ J['blade'])[2]), 2),
                 blade_seen=round(float(np.mean([near(*(P + (Q - P) * t)) for t in np.linspace(0.25, 0.95, 40)])), 2))
    return r


def guide(folder, dirs=DIRS):
    ch, mo, keys = read(folder)
    body, elev = {**BODY, **ch['body']}, mo.get('camera_elevation', 6)
    bare = {**body, 'weapon_len': 0, 'guide_head': 1.0}
    jobs = [(solve(k, body), body, d, elev) for d in dirs for k in keys]
    turn = [(solve(idle_keys(bare)[0], bare), bare, d, elev) for d in TURN]
    side = int(CELL)
    with ProcessPoolExecutor(WORKERS) as ex:
        def layout(js):
            box = list(ex.map(_size, js, chunksize=6))
            wide, up, down = max(b[2] - b[0] for b in box), max(b[1] for b in box), max(-b[3] for b in box)
            px = round(min((CELL - 40) / wide, (CELL - 40) / (up + down)), 4)          # 모든 방향, 모든 칸에서 배율은 하나
            gy = round((CELL - (up + down) * px) / 2 + up * px)
            org = [(CELL / 2 - (b[0] + b[2]) / 2 * px, gy) for b in box]
            pics = list(ex.map(_one, [(*j, px, (side, side), o) for j, o in zip(js, org)], chunksize=4))
            return px, [(pic, record(j[0], j[1], j[2], elev, px, o, T, names, 0)) for (pic, T, names), j, o in zip(pics, js, org)], org
        px, main, spot = layout(jobs)
        tpx, tmain, _ = layout(turn)
    os.makedirs(f'{folder}/build/guide', exist_ok=True)
    n, rows = len(keys), []
    for a, d in enumerate(dirs):
        for p in range(sheets(n)):
            o = Image.new('RGBA', SHEET, (0, 0, 0, 0))
            for i in range(p * PER, min(n, p * PER + PER)):
                pic, r = main[a * n + i]
                r['cell'] = i
                rows.append(r)
                o.alpha_composite(pic, cell_box(i % PER)[:2])
            o.save(f'{folder}/build/guide/{d}{p + 1}.png')
    for name, small in ch.get('guide_head_sheet', {}).items():          # 머리가 크게 그려지는 장은 머리 공만 더 줄인 안내 그림을 따로 둔다. 그릴 때만 쓰고, 맞추기와 검사는 원래 안내 그림으로 한다
        d, p = name.rstrip('0123456789'), int(name.lstrip('NESW') or 0) - 1
        if d not in DIRS or not 0 <= p < sheets(n):
            raise SystemExit(f'guide_head_sheet 의 {name} 장은 없습니다')
        if d not in dirs:
            continue
        o = Image.new('RGBA', SHEET, (0, 0, 0, 0))
        for i in range(p * PER, min(n, p * PER + PER)):
            pic, _, _ = picture(solve(keys[i], body), {**body, 'guide_head': small}, view(d, elev), px, (side, side), spot[dirs.index(d) * n + i])
            o.alpha_composite(pic, cell_box(i % PER)[:2])
        os.makedirs(f'{folder}/build/guide/draw', exist_ok=True)
        o.save(f'{folder}/build/guide/draw/{name}.png')
    o = Image.new('RGBA', SHEET, (0, 0, 0, 0))
    for i, (pic, r) in enumerate(tmain):
        r['cell'] = i
        o.alpha_composite(pic, cell_box(i)[:2])
    o.save(f'{folder}/build/guide/turn.png')
    save(f'{folder}/build/layout.json', dict(px=px, turn_px=tpx, cells=n, rows=rows, turn=[r for _, r in tmain]))
    print(f'{folder}/build/guide/  방향 {len(dirs)} x {sheets(n)}장 + 방향 기준 1장, 1단위 = {px}px')


def idle_keys(body):
    """8방향 기준 그림용. 무기 없이 곧게 선 자세."""
    b = {**BODY, **body}
    leg = 100 - b['head_h'] - b['neck'] - b['torso']
    x = b['shoulder_w'] / 2 + 2.5
    return [dict(ms=100, hips=dict(at=[0, 0], drop=0.5), chest=dict(turn=0), head={}, hand_R=[x, 2, leg], hand_L=[-x, 2, leg],
                 foot_R=dict(at=[6, -3, 0], turn=-12), foot_L=dict(at=[-6, -3, 0], turn=12), aim=[0, 0])]


def fit(folder):
    ch, mo, _ = read(folder)
    body = {**ch['body'], 'weapon_len': 0, 'guide_head': 1.0}
    hero = Image.open(f"{folder}/{ch['picture']}").convert('RGBA')
    a = np.asarray(hero)[..., 3]
    if (a < 20).mean() < 0.05:
        raise SystemExit('원화의 배경이 투명해야 키를 잴 수 있습니다.')
    x0, y0, x1, y1 = hero.getchannel('A').point(lambda v: 255 * (v > 60)).getbbox()
    H = 800
    k = H / (y1 - y0)
    im = hero.crop((x0, y0, x1, y1)).resize((round((x1 - x0) * k), H), Image.LANCZOS)
    J = solve(idle_keys(body)[0], body)
    d = ch.get('picture_view', 'S')
    m, _, _ = picture(J, body, view(d, mo.get('camera_elevation', 6)), H / 100, (700, H + 60), (350, H + 10))
    m = m.crop((0, m.getbbox()[1], 700, m.getbbox()[3])).resize((700, H))
    o = Image.new('RGB', (im.width + 1500, H + 60), (238, 234, 226))
    o.paste(im, (20, 30), im)
    o.paste(m, (im.width + 40, 30), m)
    g = m.copy()
    g.putalpha(g.getchannel('A').point(lambda v: v * 0.55))
    bx = im.width + 760
    o.paste(im, (bx, 30), im)
    o.paste(g, (bx + im.width // 2 - 350, 30), g)
    t = ImageDraw.Draw(o)
    for q in range(0, 11):
        t.line((0, 30 + H * q / 10, o.width, 30 + H * q / 10), fill=(196, 186, 170))
        t.text((2, 30 + H * q / 10 - 12), str(100 - q * 10), fill=(120, 90, 60))
    os.makedirs(f'{folder}/build', exist_ok=True)
    o.save(f'{folder}/build/fit.png')
    print(f'{folder}/build/fit.png  턱·어깨·허리·무릎 높이를 보고 character.json 의 body 를 고친다')


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in ('preview', 'guide', 'fit'):
        raise SystemExit(__doc__)
    folder = sys.argv[2].rstrip('/\\')
    if sys.argv[1] == 'preview':
        preview(folder)
    elif sys.argv[1] == 'fit':
        fit(folder)
    else:
        guide(folder)
