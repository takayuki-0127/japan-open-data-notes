"""共通：フォント・保存先・傘の取り違えの共通の場（場の種3621）"""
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
PURPLE, BROWN = "#7b5ea7", "#8a5a3b"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3621） ----------------
# 60人が札のない傘立てに1本ずつ傘を入れ、でたらめな順に帰る。見た目は10種類。
# 自分の傘があっても、同じ見た目の傘がほかに残っていれば5%で違う傘を取る。
# 自分の傘がもうない人は、同じ見た目の傘からでたらめに1本取る。
FIELD_SEED = 3621
RUNS = 20_000                  # くり返し（1回＝1つの集まり）
PEOPLE = 60                    # 人数＝傘の本数（人 i の傘は i 番）
KINDS = 10                     # 見た目の種類（1本ごとにでたらめ。どれも同じ割合）
SLIP = 0.05                    # 自分の傘があるときの取り違えの割合

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_kind_1_to_10": [6, 3, 0, 0, 8, 8, 3, 4, 5, 4],
    "run1_order_1_to_10": [6, 19, 55, 31, 11, 50, 10, 8, 2, 44],
    "run1_slip_1_to_3": [0.4743, 0.0914, 0.9076],
    "run1_pick_1_to_3": [0.3602, 0.5985, 0.7978],
    "wrong_people_runs_1_to_10": [0, 5, 4, 6, 12, 0, 4, 3, 10, 2],
    "wrong_total": 117052,
    "wrong_pct": 9.7543,
    "wrong_people_mean": 5.8526,
    "no_wrong_runs_pct": 7.635,
    "first10_pct": 5.4655,
    "last10_pct": 16.411,
    "own_gone_pct": 5.7141,
    "tell_wrong_pct": 4.1808,
    "tell_none_pct": 3.9157,
    "ring3_people_pct": 52.7509,
    "expected_pct": 9.6959,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def band(v):
    """1回の集まりを1つの単位にした平均と、散らばりの幅（平均±1.96×標準誤差）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """合計どうしの比 Σa÷Σb と幅（1回の集まりを単位にした近い式）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 場を作る ----
def draws(seed=FIELD_SEED, people=PEOPLE, runs=RUNS):
    """場の乱数。look：見た目を決める0〜1の値、order：帰る順（t 番目に帰る人の番号）、
    slip：取り違えるかを決める値（人ごと）、pick：どの傘を取るかを決める値（人ごと）"""
    r = lambda k: np.random.default_rng([seed, k]).random((runs, people))
    return {"look": r(0), "order": np.argsort(r(1), 1, kind="stable"), "slip": r(2), "pick": r(3)}


def kinds_even(d, kinds=KINDS):
    """見た目の番号：どの種類も同じ割合"""
    return np.minimum((d["look"] * kinds).astype(np.int64), kinds - 1)


def go_home(d, group, slip=SLIP, tell=False, seek=None, stays=None, borrows=None, per_similar=None, nearest=False):
    """帰る順に1人ずつ傘を取り、人ごとに取った傘の番号（取らなければ -1）を返す。
    group：傘の「見分けのつかない仲間」の番号。同じ番号の傘どうしだけを取り違える
    slip：自分の傘があるときの取り違えの割合（1つの値か、人ごとの表）
    tell：自分の傘がないとき、似た傘を取らずに受付へ言うか（1つの値か、人ごとの表）
    seek：探しに行く仲間の番号（人ごと。決めなければ自分の傘のある所）。そこに似た傘がなければ自分の傘に戻る
    stays：傘を置いて帰る人、borrows：傘を持たずに来た人（"none"）と、そのうち残りの傘から1本持って帰る人（"takes"）。人ごとの真偽の表2つ
    per_similar：取り違えの割合を「この値×残っている似た傘の本数」にする
    nearest：でたらめでなく、自分の傘の場所にいちばん近い似た傘を取る（傘は番号順に1列）"""
    runs, n = group.shape; row = np.arange(runs); full = lambda v: np.broadcast_to(np.asarray(v), (runs, n))
    slip, tell = full(slip), full(tell); seek = group if seek is None else seek
    here = np.ones((runs, n), bool) if borrows is None else ~borrows["none"].copy()
    taken = np.full((runs, n), -1, np.int64); places = np.arange(n)
    for t in range(n):
        i = d["order"][:, t]; own = here[row, i]; j = np.where(own, i, -1)
        # 自分の傘をそのまま取る回が多いので、ほかの傘を見る回だけを計算する
        look = ~own | (seek[row, i] != group[row, i]) | (d["slip"][row, i] < slip[row, i]) | (per_similar is not None)
        if stays is not None:
            look &= ~stays[row, i]; j[stays[row, i]] = -1
        if borrows is not None:
            look &= ~(borrows["none"][row, i] & ~borrows["takes"][row, i])
        s = np.flatnonzero(look); me = i[s]; g = seek[s, me]
        others = here[s] & (group[s] == g[:, None])
        if borrows is not None:                                   # 貸し傘と思う人は、残りの傘のどれからでも取る
            b = np.flatnonzero(borrows["takes"][s, me]); others[b] = here[s[b]]
        others[np.arange(len(s)), me] = False
        count = others.sum(1); u = d["pick"][s, me]
        ask = tell[s, me]
        if borrows is not None:
            ask = ask & ~borrows["takes"][s, me]
        p = slip[s, me] if per_similar is None else per_similar * count
        wrong = np.where(own[s] & (g == group[s, me]), d["slip"][s, me] < p, ~ask) & (count > 0)
        s, me, u, others, count = s[wrong], me[wrong], u[wrong], others[wrong], count[wrong]
        if nearest:
            gap = np.abs(places - me[:, None]) + 0.5 * ((places < me[:, None]) == (u[:, None] < 0.5))
            j[s] = np.where(others, gap, np.inf).argmin(1)
        else:
            j[s] = (others.cumsum(1) > (u * count).astype(np.int64)[:, None]).argmax(1)
        k = j >= 0; taken[row[k], i[k]] = j[k]; here[row[k], j[k]] = False
    return taken


def is_wrong(taken):
    """違う傘を持ち帰ったか（人ごと）"""
    return (taken >= 0) & (taken != np.arange(taken.shape[1]))


def by_turn(d, x):
    """人ごとの表を、帰る順の表に並べかえる"""
    return np.take_along_axis(x, d["order"], 1)


def own_gone(d, taken):
    """帰る番が来たとき、自分の傘がもうなかったか（人ごと）"""
    runs, n = taken.shape; turn = np.empty((runs, n), np.int64); left = np.full((runs, n), n, np.int64)
    np.put_along_axis(turn, d["order"], np.broadcast_to(np.arange(n), (runs, n)), 1)
    r, i = np.nonzero(taken >= 0); left[r, taken[r, i]] = turn[r, i]
    return left < turn


def rings(taken):
    """全員が1本ずつ取ったとき、人→取った傘の持ち主…とたどった輪の人数（人ごと。自分の傘なら1）"""
    n = taken.shape[1]; me = np.arange(n); size = np.zeros(taken.shape, np.int64); at = taken.copy()
    for k in range(1, n + 1):
        size[(at == me) & (size == 0)] = k
        if (size > 0).all():
            break
        at = np.take_along_axis(taken, at, 1)
    return size


def expected_wrong(same, slip=SLIP):
    """見分けのつかない傘が same 本のとき、違う傘を持ち帰る人数の見込み（全部の場合を足した計算）。
    残り m 人のうち、自分の傘がもうない人 g 人の割合をたどる"""
    now, total = {0: 1.0}, 0.0
    for m in range(same, 0, -1):
        nxt = {}
        def add(k, v):
            nxt[k] = nxt.get(k, 0.0) + v
        for g, q in now.items():
            gone = q * g / m; total += gone
            if g:
                add(g - 1, gone * g / m); add(g, gone * (m - g) / m)
            have = q * (m - g) / m; s = slip if m > 1 else 0.0; total += have * s
            add(g, have * (1 - s))
            if m > 1:
                add(g, have * s * g / (m - 1)); add(g + 1, have * s * (m - 1 - g) / (m - 1))
        now = nxt
    return total


def expected_pct(people=PEOPLE, kinds=KINDS, slip=SLIP):
    """見た目がどれも同じ割合のとき、違う傘を持ち帰る人の割合（%）の見込み（全部の場合を足した計算）"""
    from math import comb
    q = 1 / kinds
    return 100 / people * kinds * sum(comb(people, k) * q ** k * (1 - q) ** (people - k) * expected_wrong(k, slip)
                                      for k in range(1, people + 1))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    d = draws(); g = kinds_even(d); t = go_home(d, g); w = is_wrong(t); o = by_turn(d, w)
    told = go_home(d, g, tell=True); z = rings(t); wrong_all = w.sum()
    return {"run1_kind_1_to_10": g[0, :10].tolist(), "run1_order_1_to_10": d["order"][0, :10].tolist(),
            "run1_slip_1_to_3": d["slip"][0, :3].tolist(), "run1_pick_1_to_3": d["pick"][0, :3].tolist(),
            "wrong_people_runs_1_to_10": w.sum(1)[:10].tolist(), "wrong_total": int(wrong_all),
            "wrong_pct": float(100 * w.mean()), "wrong_people_mean": float(w.sum(1).mean()),
            "no_wrong_runs_pct": float(100 * (w.sum(1) == 0).mean()),
            "first10_pct": float(100 * o[:, :10].mean()), "last10_pct": float(100 * o[:, -10:].mean()),
            "own_gone_pct": float(100 * own_gone(d, t).mean()),
            "tell_wrong_pct": float(100 * is_wrong(told).mean()), "tell_none_pct": float(100 * (told < 0).mean()),
            "ring3_people_pct": float(100 * (z >= 3).sum() / wrong_all),
            "expected_pct": float(expected_pct())}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
