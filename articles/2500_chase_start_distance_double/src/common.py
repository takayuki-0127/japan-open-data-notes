"""共通：フォント・保存先・企画142の共通の場（場の種2493）"""
from pathlib import Path
import logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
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

# ---------------- 企画142 共通の場（場の種2493） ----------------
# 架空の平らな面（長さの単位は「1」、時間は秒）。逃げる側＝遊ぶ人の印（速さ1、決まった逃げ道を進み、敵を見て向きを変えない）。
# 追う側＝敵（速さ v、曲がれる速さ turn 度/秒、向きの決め方 rule）。敵は原点から、始めは印の方を向いて出る。
FIELD_SEED = 2493
N_PATHS = 1000                 # 逃げ道 1,000通り
DT = 0.01                      # 刻み0.01秒（向きを直す・位置を進める・追いついたかを見る）
T_MAX = 200.0                  # これまでに追いつかなければ「追いつかない」（nan）
PREY_SPEED = 1.0               # 逃げる側の速さ
V_CHASER = 1.5                 # 追う側の速さ（速さの比）
CATCH_R = 1.0                  # 追いついたとする距離（刻みの終わりで距離 ≤ 1）
LEAD_SEC = 1.0                 # 「相手の少し先」＝今の向きと速さのまま1秒進んだ位置
D_RANGE = (5.0, 50.0)          # 始めの距離（一様）
R_RANGE = (3.0, 20.0)          # 円を描く逃げ道の半径（一様）
LEG_RANGE = (1.0, 4.0)         # ジグザグの1本の長さ（秒、一様）
ZIG_DEG = (20.0, 60.0)         # ジグザグの振れの角度（度、一様。もとの向きから左右に）
KINDS = ("まっすぐ", "円", "ジグザグ")

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_142.md の「共通の場の確かめの値」）
    "D_first3": [45.752, 11.877, 9.087], "kind_first10": [1, 2, 1, 1, 2, 0, 2, 1, 1, 0],
    "kind_counts": [327, 339, 334], "D_mean": 27.117, "T_first5": [56.76, 6.8, 14.52, 15.21, 56.38],
    "not_caught": 0, "T_mean": 25.97, "T_mean_by_kind": [30.216, 23.151, 24.674], "T_median": 21.6,
    "T_max": 96.74, "basic_T": 10.01,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, n=N_PATHS):
    """逃げ道 n 通りを作る。乱数を引く順番（各 n 個ずつ、この順）：
    ① 始めの距離 D：一様 5〜50
    ② 敵から見た印の方角 th：一様 0〜2π（印の始めの位置＝(D cos th, D sin th)、敵は原点）
    ③ 印の始めの向き psi：一様 0〜2π
    ④ 逃げ道の形 kind：整数 0〜2（0 まっすぐ・1 円・2 ジグザグ、等しい割合）
    ⑤ 円の半径 R：一様 3〜20
    ⑥ 円の回る向き：整数 0〜1（0 なら左回り＋1、1 なら右回り−1）
    ⑦ ジグザグの1本の長さ L：一様 1〜4秒
    ⑧ ジグザグの振れの角度 a：一様 20〜60度
    形に関係なく全部の道で ①〜⑧ を引く（使わない値も引く）。返り値 dict（a はラジアン）"""
    rng = np.random.default_rng(seed)
    D = rng.uniform(*D_RANGE, n)
    th = rng.uniform(0, 2 * np.pi, n)
    psi = rng.uniform(0, 2 * np.pi, n)
    kind = rng.integers(0, 3, n)
    R = rng.uniform(*R_RANGE, n)
    sgn = np.where(rng.integers(0, 2, n) == 0, 1.0, -1.0)
    L = rng.uniform(*LEG_RANGE, n)
    a = np.deg2rad(rng.uniform(*ZIG_DEG, n))
    return dict(x0=D * np.cos(th), y0=D * np.sin(th), psi=psi, kind=kind, R=R, sgn=sgn, L=L, a=a, D=D)


def one_path(D=10.0, kind=0, psi=np.pi / 2, R=10.0, sgn=1.0, L=2.0, a_deg=45.0, bearing=0.0):
    """1本の逃げ道を作る（既定：敵は原点、印は横に D 離れた (D,0) から +y の向きへまっすぐ＝基本の置き方）"""
    x0, y0 = D * np.cos(bearing), D * np.sin(bearing)
    f = lambda v: np.atleast_1d(np.asarray(v, dtype=float))
    return dict(x0=f(x0), y0=f(y0), psi=f(psi), kind=np.atleast_1d(np.asarray(kind, dtype=int)),
                R=f(R), sgn=f(sgn), L=f(L), a=f(np.deg2rad(a_deg)), D=f(D))


def subset(P, mask):
    """逃げ道の一部を取り出す"""
    return {k: v[mask] for k, v in P.items()}


def prey(P, t):
    """時刻 t（スカラー）の印の位置 (x, y) と速さの向き (vx, vy)。式どおりに出す（刻みの積み上げの誤差なし）
    まっすぐ：p0 + t(cos psi, sin psi)
    円：始めの位置で向き psi に接する半径 R の円を、速さ1で回る（左回り sgn=+1）
    ジグザグ：もとの向き psi から +a、−a、+a… と L 秒ごとに向きを変える（最初は +a）"""
    x0, y0, psi, kind = P["x0"], P["y0"], P["psi"], P["kind"]
    s = np.broadcast_to(np.asarray(P.get("s", PREY_SPEED), dtype=float), x0.shape)   # 印の速さ（既定1。場面の確かめ用）
    # まっすぐ
    x = x0 + s * t * np.cos(psi); y = y0 + s * t * np.sin(psi)
    vx = s * np.cos(psi); vy = s * np.sin(psi)
    # 円
    c = kind == 1
    if c.any():
        R, g, sc = P["R"][c], P["sgn"][c], s[c]
        cx = x0[c] - g * R * np.sin(psi[c]); cy = y0[c] + g * R * np.cos(psi[c])
        h = psi[c] + g * sc * t / R
        x[c] = cx + g * R * np.sin(h); y[c] = cy - g * R * np.cos(h)
        vx[c] = sc * np.cos(h); vy[c] = sc * np.sin(h)
    # ジグザグ
    z = kind == 2
    if z.any():
        L, a, p, sz = P["L"][z], P["a"][z], psi[z], s[z]
        k = np.floor(t / L); r = t - k * L
        pairs = np.floor(k / 2); odd = (k % 2) == 1
        hp, hm = p + a, p - a
        bx = pairs * 2 * L * sz * np.cos(a) * np.cos(p) + np.where(odd, L * sz * np.cos(hp), 0.0)
        by = pairs * 2 * L * sz * np.cos(a) * np.sin(p) + np.where(odd, L * sz * np.sin(hp), 0.0)
        hn = np.where(odd, hm, hp)
        x[z] = x0[z] + bx + r * sz * np.cos(hn); y[z] = y0[z] + by + r * sz * np.sin(hn)
        vx[z] = sz * np.cos(hn); vy[z] = sz * np.sin(hn)
    return x, y, vx, vy


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def chase(P, v=V_CHASER, turn=None, rule="pure", lead=LEAD_SEC, update=None, catch_r=CATCH_R,
          dt=DT, t_max=T_MAX, starts=None):
    """敵が印を追う。1刻み（dt 秒）ごとに次の順で進める：
      ① 向きを直す時刻なら、狙う点への向きを「目当ての向き」にする（update=None なら毎刻み、
         update=0.5 なら 0.5秒ごと＝round(0.5/dt) 刻みごと。t=0 は必ず直す）
         rule="pure"：印の今の位置／"lead"：印の今の位置＋今の速さの向き×lead 秒／
         "intercept"：印が今の向きのまままっすぐ進むとして、敵がまっすぐ向かえば出会う点（出会えなければ今の位置）
      ② 敵の向きを目当ての向きへ回す（turn=None なら一度に回す。turn 度/秒なら1刻みに turn×dt 度まで）
      ③ 敵が今の向きに v×dt 進む。印は時刻 t+dt の位置へ（prey() の式どおり）
      ④ どれかの敵と印の距離 ≤ catch_r なら、時刻 t+dt に追いついた
    敵の始めの向きは、始めの位置から印の始めの位置の方。starts：敵の始めの位置の並び [(x, y), …]
    （x, y はスカラーか道ごとの配列。既定は原点の1体）。
    返り値 dict：T（追いついた時刻。t_max までに追いつかなければ nan）、who（追いついた敵の番号、なしは −1）、
    dist_end（終わったときの距離）、turn_max（1刻みで回した向きの最大を度/秒にした値。t=0 の刻みは除く。
    敵が2体以上なら、どれかの敵の値の最大）"""
    n = len(P["x0"])
    if starts is None:
        starts = [(0.0, 0.0)]
    m = len(starts)
    cx = np.array([np.broadcast_to(np.asarray(s[0], float), (n,)) for s in starts])   # (m, n)
    cy = np.array([np.broadcast_to(np.asarray(s[1], float), (n,)) for s in starts])
    hd = np.arctan2(P["y0"][None, :] - cy, P["x0"][None, :] - cx)
    want = hd.copy()
    every = 1 if update is None else max(1, int(round(update / dt)))
    max_turn = None if turn is None else np.deg2rad(turn) * dt
    T = np.full(n, np.nan); who = np.full(n, -1); dist_end = np.full(n, np.nan)
    turn_max = np.zeros(n); turn_now = np.zeros(n)
    alive = np.arange(n)
    steps = int(round(t_max / dt))
    Pa = P
    for i in range(steps):
        t = i * dt
        px, py, pvx, pvy = prey(Pa, t)
        if i % every == 0:
            if rule == "pure":
                ax, ay = px, py
            elif rule == "lead":
                ax, ay = px + pvx * lead, py + pvy * lead
            elif rule == "intercept":
                rx, ry = px[None] - cx, py[None] - cy
                A = v * v - (pvx * pvx + pvy * pvy)[None]
                B = -2 * (rx * pvx[None] + ry * pvy[None])
                C = -(rx * rx + ry * ry)
                disc = B * B - 4 * A * C
                tau = np.where(disc >= 0, (-B + np.sqrt(np.maximum(disc, 0))) / (2 * A), 0.0)
                tau = np.where(tau > 0, tau, 0.0)
                ax, ay = px[None] + pvx[None] * tau, py[None] + pvy[None] * tau
            else:
                raise ValueError(rule)
            want = np.arctan2(ay - cy, ax - cx)
        dlt = _wrap(want - hd)
        if max_turn is not None:
            dlt = np.clip(dlt, -max_turn, max_turn)
        hd = hd + dlt
        if i > 0:
            turn_now = np.maximum(turn_now, np.abs(dlt).max(axis=0))
        cx = cx + v * dt * np.cos(hd); cy = cy + v * dt * np.sin(hd)
        nx, ny, _, _ = prey(Pa, t + dt)
        dd = np.hypot(nx[None] - cx, ny[None] - cy)        # (m, k)
        got = (dd <= catch_r).any(axis=0)
        if got.any():
            g = np.nonzero(got)[0]
            T[alive[g]] = (i + 1) * dt
            turn_max[alive[g]] = np.rad2deg(turn_now[g]) / dt
            who[alive[g]] = np.argmin(dd[:, g], axis=0)
            dist_end[alive[g]] = dd[:, g].min(axis=0)
            keep = ~got
            alive = alive[keep]
            if alive.size == 0:
                break
            Pa = subset(Pa, keep); cx, cy, hd = cx[:, keep], cy[:, keep], hd[:, keep]
            turn_now = turn_now[keep]
            want = want[:, keep] if np.ndim(want) == 2 else want
    if alive.size:
        px, py, _, _ = prey(Pa, steps * dt)
        dist_end[alive] = np.hypot(px[None] - cx, py[None] - cy).min(axis=0)
        turn_max[alive] = np.rad2deg(turn_now) / dt
    return dict(T=T, who=who, dist_end=dist_end, turn_max=turn_max)


# ---- 式（点で追いつくとき＝追いついたとする距離0。基本の置き方：横に D、印はまっすぐ横切る） ----
def t_pure_cross(D, n):
    """いつも相手の方を向いて追う（曲がり放題）：D·n/(n²−1)"""
    return D * n / (n * n - 1)


def t_intercept_cross(D, n):
    """先回りして出会う点へまっすぐ：D/√(n²−1)"""
    return D / np.sqrt(n * n - 1)


def t_tail(D, n, r=0.0):
    """まっすぐ逃げる相手を真後ろから追う：(D−r)/(n−1)"""
    return (D - r) / (n - 1)


def field_check(field=None):
    """共通の場の確かめの値（既定：速さ1.5・曲がり放題・相手の方を向く・毎刻み・距離1で追いつく）"""
    P = make_field() if field is None else field
    r = chase(P)
    T = r["T"]
    b = chase(one_path())["T"][0]
    got = {
        "D_first3": [round_half_up(v, 3) for v in P["D"][:3]],
        "kind_first10": [int(k) for k in P["kind"][:10]],
        "kind_counts": [int((P["kind"] == k).sum()) for k in range(3)],
        "D_mean": round_half_up(P["D"].mean(), 3),
        "T_first5": [round_half_up(v, 2) for v in T[:5]],
        "not_caught": int(np.isnan(T).sum()),
        "T_mean": round_half_up(np.nanmean(T), 3),
        "T_mean_by_kind": [round_half_up(np.nanmean(T[P["kind"] == k]), 3) for k in range(3)],
        "T_median": round_half_up(q_inv(T, 0.5), 2),
        "T_max": round_half_up(np.nanmax(T), 2),
        "basic_T": round_half_up(b, 2),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
