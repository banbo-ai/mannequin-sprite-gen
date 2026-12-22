"""여러 스크립트가 함께 쓰는 값과 함수."""
import json
import math
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')      # 프로세스를 여러 개 띄울 때 메모리를 아낀다
import numpy as np
from PIL import Image

DIRS = ['E', 'SE', 'S', 'SW', 'W', 'NW', 'N', 'NE']      # 화면에서 캐릭터가 바라보는 쪽
SHEET = (1774, 887)                                      # 한 장 = 4칸 x 2줄
COLS, ROWS, PER = 4, 2, 8
CELL = SHEET[0] / COLS
WORKERS = int(os.environ.get('WORKERS', max(1, min(4, (os.cpu_count() or 2) // 2))))     # 메모리가 모자라면 WORKERS=2


def load(path, default=None):
    if not os.path.exists(path):
        if default is not None:
            return default
        raise SystemExit(f'파일이 없습니다: {path}')
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save(path, data):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def view(d, elev):
    """행: 화면 오른쪽, 화면 위, 카메라 쪽. 열: 캐릭터의 오른쪽(x), 앞(y), 위(z)."""
    a, p = math.radians(DIRS.index(d) * 45), math.radians(elev)
    right = np.array([-math.sin(a), math.cos(a), 0.0])
    cam = np.array([math.cos(a), math.sin(a), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return np.array([right, up * math.cos(p) - cam * math.sin(p), up * math.sin(p) + cam * math.cos(p)])


def cell_box(i, size=SHEET):
    """장 안에서 i번째 칸(0부터)의 왼쪽, 위, 오른쪽, 아래."""
    w, h = size[0] / COLS, size[1] / ROWS
    c, r = i % COLS, i // COLS
    return round(w * c), round(h * r), round(w * (c + 1)), round(h * (r + 1))


def sheets(n):
    return (n + PER - 1) // PER


def references(folder, again=False):
    """방향 기준 그림(raw/turn.png)을 방향마다 한 장으로 나눈다. 기준 그림이 새로 생겼을 때만 한다."""
    src, last = f'{folder}/build/raw/turn.png', f'{folder}/build/reference/S.png'
    if not os.path.exists(src):
        return
    if not again and os.path.exists(last) and os.path.getmtime(last) >= os.path.getmtime(src):
        return
    im = Image.open(src).convert('RGBA')
    os.makedirs(f'{folder}/build/reference', exist_ok=True)
    for r in load(f'{folder}/build/layout.json')['turn']:
        im.crop(cell_box(r['cell'], im.size)).save(f"{folder}/build/reference/{r['dir']}.png")


def alpha(im):
    return np.asarray(im.convert('RGBA'))[..., 3]
