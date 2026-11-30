"""共通：フォント・保存先と、企画81の共通の場（架空の事務所の床と、床を掃く機械の動き方）"""
from pathlib import Path
from collections import deque
import logging, warnings, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
try:
    from numba import njit
except ImportError:          # 無くても動く（遅くなる）
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 企画81の共通の場 ----------------
W, H = 200, 100                 # 床 20m×10m を10cm のマスに（x=0〜199, y=0〜99）
FIELD_SEED = 1761               # 共通の場の種（企画の最初の記事番号）
DOCK = (5, 5)                   # 充電台の中心のマス
STEPS_PER_MIN = 180             # 1刻み＝3分の1秒
ISLANDS_A = [(40, 20), (90, 20), (140, 20), (40, 60), (90, 60), (140, 60)]
SHELF_W, SHELF_H = 20, 5
ISLAND = 16


def shelf_xs(seed=FIELD_SEED):
    """棚の左端の x（3つまとめて引き、すき間1m以上になるまで引き直す）"""
    rng = np.random.default_rng(seed)
    while True:
        xs = np.sort(rng.integers(0, 181, 3))
        if xs[1] >= xs[0] + 30 and xs[2] >= xs[1] + 30:
            return [int(v) for v in xs]


def build_floor(shelves=True, desks=True, islands=None, shelf_y0=95, seed=FIELD_SEED):
    """入れないマス（棚・脚）の表 blocked[x, y] と、種類の表 kind（0 床・1 棚・2 脚）"""
    kind = np.zeros((W, H), np.int8)
    xs = shelf_xs(seed)
    if shelves:
        for x0 in xs:
            kind[x0:x0 + SHELF_W, shelf_y0:shelf_y0 + SHELF_H] = 1
    if desks:
        for lx, ly in (islands if islands is not None else ISLANDS_A):
            for dx in (0, 15):
                for dy in (0, 7, 8, 15):
                    kind[lx + dx, ly + dy] = 2
    return kind != 0, kind, xs


def placeable_map(blocked):
    """中心を置けるマス：まわり3×3が床の中で、入れないマスを含まない"""
    ok = np.zeros((W, H), bool)
    b = blocked
    for x in range(1, W - 1):
        for y in range(1, H - 1):
            if not b[x - 1:x + 2, y - 1:y + 2].any():
                ok[x, y] = True
    return ok


NB8 = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]   # 右・右上・上・左上・左・左下・下・右下


def reach_steps(place, start=DOCK):
    """充電台から中心を置けるマスを8方向にたどった最短の手数（届かないマスは −1）"""
    d = -np.ones((W, H), np.int32)
    d[start] = 0
    q = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in NB8:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and place[nx, ny] and d[nx, ny] < 0:
                d[nx, ny] = d[x, y] + 1
                q.append((nx, ny))
    return d


def cross_of(centers_mask):
    """中心のマスの十字（上下左右と中心）に入るマス"""
    m = centers_mask.copy()
    m[1:, :] |= centers_mask[:-1, :]
    m[:-1, :] |= centers_mask[1:, :]
    m[:, 1:] |= centers_mask[:, :-1]
    m[:, :-1] |= centers_mask[:, 1:]
    return m


class Field:
    """床1つ分：置けるマス・掃けるマス・充電台からの手数"""
    def __init__(self, shelves=True, desks=True, islands=None, shelf_y0=95, dock=DOCK):
        self.blocked, self.kind, self.shelf_x = build_floor(shelves, desks, islands, shelf_y0)
        self.place = placeable_map(self.blocked)
        self.dock = dock
        self.steps = reach_steps(self.place, dock)
        self.reach = self.steps >= 0
        self.sweep = cross_of(self.reach) & ~self.blocked
        self.n_sweep = int(self.sweep.sum())
        self.n_floor = int((~self.blocked).sum())
        self.n_unreach = self.n_floor - self.n_sweep


@njit(cache=False)
def _run(place, sweep, swept, px, py, theta, nsteps, buf, idx, rec_every, draw_theta, spread, cnt0):
    """でたらめに跳ね返る動き方を nsteps 刻み動かす。
    swept（int8 の表）に掃いたマスを足し、rec_every 刻みごとの「掃いた掃けるマス」の数を返す。
    乱数は buf（numpy の生成器の random() の列）を idx から順に使う（uniform(a,b)＝a＋(b−a)×random() と同じ値）"""
    two_pi = 2.0 * math.pi
    if draw_theta:
        theta = 0.0 + two_pi * buf[idx]
        idx += 1
    nrec = nsteps // rec_every + 1
    rec = np.zeros(nrec, np.int64)
    cnt = cnt0
    stuck = 0
    cx = int(math.floor(px + 0.5)); cy = int(math.floor(py + 0.5))
    # 時刻0の十字
    for k in range(5):
        x = cx + (0, 1, -1, 0, 0)[k]; y = cy + (0, 0, 0, 1, -1)[k]
        if swept[x, y] == 0:
            swept[x, y] = 1
            if sweep[x, y]:
                cnt += 1
    rec[0] = cnt
    low = -spread
    rng_w = spread - low
    for t in range(1, nsteps + 1):
        nx = px + math.cos(theta); ny = py + math.sin(theta)
        ccx = int(math.floor(nx + 0.5)); ccy = int(math.floor(ny + 0.5))
        moved = False
        if 0 <= ccx < 200 and 0 <= ccy < 100 and place[ccx, ccy]:
            moved = True
        else:
            for r in range(20):
                theta = theta + (math.pi + (low + rng_w * buf[idx]))
                idx += 1
                nx = px + math.cos(theta); ny = py + math.sin(theta)
                ccx = int(math.floor(nx + 0.5)); ccy = int(math.floor(ny + 0.5))
                if 0 <= ccx < 200 and 0 <= ccy < 100 and place[ccx, ccy]:
                    moved = True
                    break
        if moved:
            px = nx; py = ny; cx = ccx; cy = ccy
        else:
            stuck += 1
        for k in range(5):
            x = cx + (0, 1, -1, 0, 0)[k]; y = cy + (0, 0, 0, 1, -1)[k]
            if swept[x, y] == 0:
                swept[x, y] = 1
                if sweep[x, y]:
                    cnt += 1
        if t % rec_every == 0:
            rec[t // rec_every] = cnt
    return px, py, theta, idx, rec, stuck


class Stream:
    """numpy の生成器 default_rng(seed) の random() の列を、引いた順のまま少しずつ渡す"""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.buf = np.zeros(0)
        self.idx = 0

    def ensure(self, n):
        if len(self.buf) - self.idx < n:
            self.buf = np.concatenate([self.buf[self.idx:], self.rng.random(max(n, 1_000_000))])
            self.idx = 0


class Bot:
    """でたらめに跳ね返る機械1台。初めの向きは最初に動かすときに引く。続けて動かすと、位置・向き・数が引き継がれる"""
    def __init__(self, field, stream, start=None, spread=math.pi / 2, swept=None):
        self.f, self.s, self.spread = field, stream, spread
        sx, sy = start if start is not None else field.dock
        self.px, self.py, self.theta = float(sx), float(sy), 0.0
        self.swept = swept if swept is not None else np.zeros((W, H), np.int8)
        self.cnt, self.started, self.stuck = 0, False, 0

    def move(self, nsteps, rec_every=STEPS_PER_MIN):
        """nsteps 刻み動かし、rec_every 刻みごと（始めを含む）の「掃いた掃けるマス」の数を返す"""
        self.s.ensure(21 * nsteps + 2)
        px, py, th, idx, rec, stuck = _run(self.f.place, self.f.sweep, self.swept, self.px, self.py, self.theta,
                                           nsteps, self.s.buf, self.s.idx, rec_every, not self.started,
                                           self.spread, self.cnt)
        self.px, self.py, self.theta, self.s.idx = px, py, th, idx
        self.cnt, self.started, self.stuck = self.count(), True, self.stuck + stuck
        return rec

    def count(self):
        return int(((self.swept > 0) & self.f.sweep).sum())


def run_random(field, stream, nsteps, rec_every=STEPS_PER_MIN, start=None, spread=math.pi / 2):
    """充電台（または start）から、初めの向きを引いて nsteps 刻み回す。掃いた表・記録・動けなかった刻みを返す"""
    b = Bot(field, stream, start, spread)
    rec = b.move(nsteps, rec_every)
    return b.swept, rec, b.stuck


def q_inv(x, q):
    """分位点（補間しない。累積の割合が初めて q 以上になる値）"""
    return float(np.quantile(np.asarray(x), q, method="inverted_cdf"))


def r2(v):
    """四捨五入（ちょうど半分は上へ）。小数第2位"""
    return math.floor(v * 100 + 0.5 + 1e-9) / 100


def r1(v):
    return math.floor(v * 10 + 0.5 + 1e-9) / 10


def r3(v):
    return math.floor(v * 1000 + 0.5 + 1e-9) / 1000


def field_check(field):
    """共通の場の確かめの値（棚の x、入れないマス、掃けるマスなど）"""
    return {"shelf_left_x": field.shelf_x,
            "blocked_cells": int(field.blocked.sum()),
            "shelf_cells": int((field.kind == 1).sum()), "leg_cells": int((field.kind == 2).sum()),
            "floor_cells": field.n_floor, "reachable_centers": int(field.reach.sum()),
            "sweepable_cells": field.n_sweep, "unreachable_cells": field.n_unreach,
            "max_steps_from_dock": int(field.steps.max())}
