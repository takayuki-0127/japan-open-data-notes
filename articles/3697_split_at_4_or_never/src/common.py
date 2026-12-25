"""共通：フォント・保存先・立ち話の輪の共通の場（場の種3693）"""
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


# ---------------- 共通の場（場の種3693） ----------------
# 40人が90分、立ったまま話す架空の集まり。1分ごとに、輪を抜ける→輪が分かれる→1人の人が声をかける、の順に動かし、
# その分の終わりに、だれとだれが同じ輪にいるかを数える。動き方の決まりは、どれも作成者が置いたもの。
FIELD_SEED = 3693
RUNS = 1000                   # 会の数
PEOPLE = 40                   # 集まる人
MINUTES = 90                  # 会の長さ（分）
LEAVE = 0.08                  # 輪にいる人が1分に抜ける割合
ACT = 0.5                     # 1人でいる人が1分に声をかける割合
CAP = 8                       # 1つの輪に入れる人数
SPLIT_AT = 6                  # この人数から、輪が分かれることがある
SPLIT_P = 0.3                 # その輪が1分に2つに分かれる割合

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "party1_circles_min_1_to_5": [12, 12, 11, 11, 11],
    "party1_inside_min_1_to_5": [27, 32, 32, 34, 32],
    "party1_met_person_1_to_5": [28, 24, 28, 32, 31],
    "party1_alone_person_1_to_5": [9, 15, 6, 26, 11],
    "party1_mean_met": 27.8,
    "mean_circle_size": 3.1557,
    "mean_circle_size_after_5": 3.1753,
    "mean_circles": 10.763,
    "mean_alone_pct": 15.0883,
    "mean_met": 25.3369,
    "mean_met_5min": 15.4748,
    "mean_met_at_45": 16.261,
    "mean_speak": 24.2167,
    "all_met_pairs": 506737,
    "all_alone_minutes": 543179,
    "all_leaves": 241909,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """会ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """会ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の会を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 会を動かす ----
def hold_party(seed=FIELD_SEED, people=PEOPLE, minutes=MINUTES, runs=RUNS, leave=LEAVE, act=ACT, cap=CAP,
               split_at=SPLIT_AT, split_p=SPLIT_P, pairs=0, host_every=None, host_pick="any", choose="person",
               look=None, leave_by_size=False, tables=0, table_move=0.5, extra_seed=None, marks=()):
    """runs 回の会をまとめて動かす。「組」は、いつも一緒に動く1人か2人。2人連れがいなければ、組＝人。
    leave は1つの値か、組ごとの値の並び。split_at=None なら輪は分かれない。
    pairs：2人連れの数（組の並びは、1人の人が先、2人連れが後ろ）。
    host_every：この分数ごとに、世話役がそのとき1人でいる人を全員、空きのある輪へ案内する（"any" はでたらめ、"small" は人数の少ない輪）。
    choose：声をかける先の選び方。"person" は、空きのある先にいる人から1人をでたらめに選び、その人のいる先（主な場）。
            "any" は人数によらずどの先も同じ確率、"new" はまだ話していない人の多い先、"big" は人数の多い先、
            "share" はまだ話していない人の割合の高い先（どれも、同じならでたらめ）。
    look：声をかける先を、目に入ったこの数の先の中から選ぶ（None なら全部の中から）。人数の多い先ほど、人数に比例して目に入りやすい。
    leave_by_size：True なら、輪を抜ける割合を「leave×輪の人数÷3」にする（大きい輪ほど抜けやすい）。
    tables：飲み物の卓の数。0なら卓を置かない。同じ卓の人にしか声をかけられない。輪を抜けたとき table_move の割合で別の卓へ移り、
            声をかけようとして卓に相手がいなければ別の卓へ移る。
    extra_seed：世話役・卓・look で使う乱数の種。marks：話した相手の数を途中でも数える分。
    返り値の dict：together［会×組×組］（同じ輪にいた分数）、alone［会×組］（1人でいた分数）、speak［会×組］（1人が話せる分の合計）、
    circles・inside［会×分］（輪の数、輪にいる人数）、size_count［会×人数］（その人数の輪の、分ごとの延べ数）、
    guided［会］（案内した延べ人数）、moves［会×組］（輪を自分から抜けた回数）、weight［組］、met_mark［分→会×組］"""
    U = people - pairs; w = np.ones(U, np.int64); w[U - pairs:] = 2 if pairs else 1
    rng = np.random.default_rng([seed, 0]); ex = np.random.default_rng([extra_seed, 1]) if extra_seed is not None else None
    R = runs; row = np.arange(R)[:, None]; ids = np.arange(U)
    g = np.broadcast_to(ids, (R, U)).copy()                 # いる輪の名札（その輪の、番号のいちばん小さい組の番号）
    size = np.broadcast_to(w, (R, U)).copy()                # 名札ごとの人数
    units = np.ones((R, U), np.int64)                       # 名札ごとの組の数（2以上なら輪）
    together = np.zeros((R, U, U), np.uint8 if minutes < 256 else np.uint16)
    alone = np.zeros((R, U), np.int64); speak = np.zeros((R, U)); moves = np.zeros((R, U), np.int64); guided = np.zeros(R, np.int64)
    circles = np.zeros((R, minutes), np.int64); inside = np.zeros((R, minutes), np.int64)
    size_count = np.zeros((R, cap + 3), np.int64); met_mark = {}
    at = ex.integers(0, tables, (R, U)) if tables else None

    def relabel(lab, top):
        """名札を付け直し、人数と組の数を数え直す"""
        first = np.zeros((R, top), np.int64)
        for i in range(U - 1, -1, -1):
            first[row[:, 0], lab[:, i]] = i
        new = first[row, lab]; key = (row * U + new).ravel()
        return new, np.bincount(key, np.broadcast_to(w, (R, U)).ravel(), R * U).astype(np.int64).reshape(R, U), np.bincount(key, minlength=R * U).reshape(R, U)

    for t in range(1, minutes + 1):
        u_leave, u_act, u_order, u_pick, u_side, u_split = rng.random((6, R, U))
        in_circle = units[row, g] > 1; free = ~in_circle
        # 1. 抜ける
        out = in_circle & (u_leave < (leave * size[row, g] / 3 if leave_by_size else leave)); moves += out
        if tables:
            shift = ex.random((2, R, U)); hop = out & (shift[0] < table_move)
            at = np.where(hop, (at + 1 + (shift[1] * (tables - 1)).astype(np.int64)) % tables, at)
        g, size, units = relabel(np.where(out, U + ids, g), 2 * U)
        # 2. 分かれる：でたらめに並べて、人数の合計が半分を超えない所までの組が新しい輪になる
        if split_at is not None:
            cut = (size >= split_at) & (units > 1) & (u_split < split_p)
            if cut.any():
                part = cut[row, g]; lab = g.copy()
                for r in np.flatnonzero(cut.any(1)):
                    for s in np.flatnonzero(cut[r]):
                        m = np.flatnonzero(g[r] == s); m = m[np.argsort(u_side[r, m])]
                        go = m[np.cumsum(w[m]) <= size[r, s] // 2]; lab[r, go] = U + go.min()
                g, size, units = relabel(lab, 2 * U)
        # 3. 声をかける：その分の始めに1人でいた人のうち act の割合が、でたらめな順に1人ずつ
        go = free & (u_act < act); order = np.argsort(np.where(go, u_order, 2.0), 1); count = go.sum(1)
        for k in range(int(count.max())):
            r = np.flatnonzero(count > k); i = order[r, k]
            still = units[r, i] == 1; r, i = r[still], i[still]                 # 先に声をかけられて輪に入った人は動かない
            if not len(r):
                continue
            ok = (units[r] > 0) & (size[r] + w[i][:, None] <= cap); ok[np.arange(len(r)), i] = False
            if tables:
                ok &= at[r] == at[r, i][:, None]
            if look:
                key = np.where(ok, -np.log(1 - ex.random(ok.shape)) / np.maximum(size[r], 1), np.inf); ok &= key <= np.sort(key, 1)[:, look - 1:look]
            if choose in ("new", "big", "share"):
                if choose == "big":
                    score = size[r].astype(float)
                else:
                    new = (together[r, i] == 0) * w; score = np.bincount((np.arange(len(r))[:, None] * U + g[r]).ravel(), new.ravel(), len(r) * U).reshape(-1, U)
                    if choose == "share":
                        score = score / np.maximum(size[r], 1)
                score = np.where(ok, score, -1); ok &= score >= score.max(1, keepdims=True) - 1e-9
            c = np.cumsum(ok * size[r] if choose == "person" else ok, 1); n = c[:, -1]; has = n > 0
            if tables and not has.all():
                lost = ~has; at[r[lost], i[lost]] = (at[r[lost], i[lost]] + 1 + (u_pick[r[lost], i[lost]] * (tables - 1)).astype(np.int64)) % tables
            r, i, c, n = r[has], i[has], c[has], n[has]
            s = (c <= (u_pick[r, i] * n).astype(np.int64)[:, None]).sum(1)
            g[r, i] = s; size[r, s] += w[i]; units[r, s] += 1; size[r, i] = 0; units[r, i] = 0
        # 世話役の案内
        if host_every and t % host_every == 0:
            pick = ex.random((R, U))
            for i in range(U):
                r = np.flatnonzero((units[:, i] == 1) & (g[:, i] == i)); ok = (units[r] > 1) & (size[r] + w[i] <= cap)
                if host_pick == "small":
                    ok &= size[r] == np.where(ok, size[r], 99).min(1, keepdims=True)
                c = np.cumsum(ok, 1); has = c[:, -1] > 0; r, c = r[has], c[has]
                s = (c <= (pick[r, i] * c[:, -1]).astype(np.int64)[:, None]).sum(1)
                g[r, i] = s; size[r, s] += w[i]; units[r, s] += 1; size[r, i] = 0; units[r, i] = 0; guided[r] += 1
        # 4. 数える
        ring = units > 1; inn = ring[row, g]
        together += (g[:, :, None] == g[:, None, :]) & inn[:, :, None]
        alone += ~inn; speak += np.where(inn, 1.0 / size[row, g], 0.0)
        circles[:, t - 1] = ring.sum(1); inside[:, t - 1] = (size * ring).sum(1)
        size_count += np.bincount((row * (cap + 3) + np.where(ring, size, 0)).ravel(), minlength=R * (cap + 3)).reshape(R, -1)
        if t in marks:
            met_mark[t] = met_count(together, w)
    together[:, ids, ids] = 0
    return dict(together=together, alone=alone, speak=speak, circles=circles, inside=inside, size_count=size_count,
                guided=guided, moves=moves, weight=w, met_mark=met_mark)


# ---- 数える ----
def met_count(together, w=None, least=1):
    """話した相手の数［会×組］：同じ輪にいた分が least 分以上の人の数（自分は入れない）"""
    U = together.shape[1]; hit = together >= least; hit[:, np.arange(U), np.arange(U)] = False
    return (hit * (1 if w is None else w)).sum(2)


def mean_met(p, least=1):
    """会ごとの、1人あたりの話した相手の数"""
    return met_count(p["together"], p["weight"], least).mean(1)


def alone_pct(p, minutes=MINUTES):
    """会ごとの、1人でいた時間の割合（%）"""
    return p["alone"].mean(1) * 100 / minutes


def circle_size(p, skip=0):
    """輪の人数の平均：分ごとの輪を全部1つずつ数えた、人数の合計と輪の数（会ごと）。平均は ratio_band で出す"""
    return p["inside"][:, skip:].sum(1), p["circles"][:, skip:].sum(1)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    p = hold_party(marks=(45,)); met = met_count(p["together"]); a, b = circle_size(p); a5, b5 = circle_size(p, 5)
    return {"party1_circles_min_1_to_5": p["circles"][0, :5].tolist(), "party1_inside_min_1_to_5": p["inside"][0, :5].tolist(),
            "party1_met_person_1_to_5": met[0, :5].tolist(), "party1_alone_person_1_to_5": p["alone"][0, :5].tolist(),
            "party1_mean_met": float(met[0].mean()), "mean_circle_size": float(a.sum() / b.sum()),
            "mean_circle_size_after_5": float(a5.sum() / b5.sum()), "mean_circles": float(p["circles"].mean()),
            "mean_alone_pct": float(alone_pct(p).mean()), "mean_met": float(met.mean()), "mean_met_5min": float(mean_met(p, 5).mean()),
            "mean_met_at_45": float(p["met_mark"][45].mean()), "mean_speak": float(p["speak"].mean()),
            "all_met_pairs": int(met.sum()) // 2, "all_alone_minutes": int(p["alone"].sum()), "all_leaves": int(p["moves"].sum())}


def rounded(d, nd=4):
    r = lambda v: round_half_up(v, nd) if isinstance(v, float) else v
    return {k: [r(i) for i in v] if isinstance(v, list) else r(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
