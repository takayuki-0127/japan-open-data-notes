"""共通：フォント・保存先・ほしい物の交換会の共通の場（場の種3669）"""
from pathlib import Path
from heapq import heappush, heappop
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


# ---------------- 共通の場（場の種3669） ----------------
# 50人が1品ずつ持ち寄り、ほかの人の品からほしい品を順に書く（上の3つを使う）。人の番号は会場に来た順でもある。
# 「取りかえられた人」＝書いた品のどれかを受け取り、自分の品をだれかに渡した人。
FIELD_SEED = 3669
FAIRS = 1000                  # 会の数（1つの会ごとに、ほしい品を引き直す）
PEOPLE = 50                   # 1つの会の人数（＝品の数）
WANTS = 3                     # 1人が書くほしい品の数
HOT_PART = 0.2                # 人気の品の割合（50品なら10品）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "fair1_wants_person_1_to_3": [[42, 5, 10], [32, 40, 16], [30, 28, 7]],
    "fair1_hot_items": [12, 14, 16, 24, 25, 27, 35, 39, 40, 49],
    "fair1_people_two_three_any_come": [12, 22, 47, 23],
    "all_pairs": 4551,
    "all_people_two": 8104, "all_people_three": 21170, "all_people_any": 46700,
    "all_people_come": 29804, "all_people_any_hot60": 35109,
    "mean_people_two": 8.104, "mean_people_three": 21.17, "mean_people_any": 46.7,
    "mean_people_come": 29.804, "mean_people_any_hot60": 35.109,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """会ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√会の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """会ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の会を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- 場を作る ----
def draw_wants(seed=FIELD_SEED, fairs=FAIRS, people=PEOPLE, top=WANTS, share=None):
    """ほしい品［会×人×順位］（0から数える品の番号＝持ち主の番号。左ほど強くほしい）。
    share を入れると、人気の品（全体の2割。会ごとにでたらめに選ぶ）が選ばれる重みの合計を share にする"""
    wait = -np.log1p(-np.random.default_rng([seed, 0, people]).random((fairs, people, people)))
    if share is not None:
        hot = hot_items(seed, fairs, people); k = int(round(people * HOT_PART))
        weight = np.where(hot, share / k, (1 - share) / (people - k))
        wait = wait / weight[:, None, :]
    wait[:, np.arange(people), np.arange(people)] = np.inf      # 自分の品は書かない
    return np.argsort(wait, axis=2, kind="stable")[:, :, :top]


def hot_items(seed=FIELD_SEED, fairs=FAIRS, people=PEOPLE):
    """人気の品かどうか［会×品］"""
    place = np.random.default_rng([seed, 1, people]).random((fairs, people)).argsort(1).argsort(1)
    return place < int(round(people * HOT_PART))


# ---- まとめて決める ----
def best_any(wants, gain=None):
    """どんな長さの輪でもよいとき、いちばん多くの人が取りかえられる組み方。返り値 get[人]＝受け取る品（自分の番号なら取りかえなし）。
    gain を入れると、gain[順位] の合計がいちばん大きい組み方（整数）。同じ良さの組み方がいくつもあるときは、品の番号の順で先に見つかった1つ"""
    n = len(wants); gain = [1] * max([1, *map(len, wants)]) if gain is None else gain; top = max(gain)
    edges = [sorted((int(j), top - gain[r]) for r, j in enumerate(w)) + [(i, top)] for i, w in enumerate(wants)]
    pu, pv, owner, get = [0] * n, [0] * n, [-1] * n, [-1] * n
    for s in range(n):
        dist, back, done, heap = {}, {}, {}, []
        i, base = s, 0
        while True:
            for j, c in edges[i]:
                d = base + c - pu[i] - pv[j]
                if j not in done and d < dist.get(j, 1 << 60):
                    dist[j] = d; back[j] = i; heappush(heap, (d, j))
            while True:
                base, j = heappop(heap)
                if j not in done:
                    break
            done[j] = base
            if owner[j] < 0:
                break
            i = owner[j]
        pu[s] += base
        for c, d in done.items():
            if owner[c] >= 0:
                pu[owner[c]] += base - d
            pv[c] += d - base
        while True:
            i = back[j]; owner[j] = i; j, get[i] = get[i], j
            if i == s:
                break
    return get


def rings_of(get):
    """受け取り先 get を輪に分ける（取りかえなしの人は入れない）"""
    seen, out = set(), []
    for i in range(len(get)):
        if i not in seen and get[i] != i:
            ring = [i]; j = get[i]
            while j != i:
                ring.append(j); j = get[j]
            seen.update(ring); out.append(ring)
    return out


def short_rings(wants, limit=3):
    """できる2人の組と（limit=3 なら）3人の輪の一覧"""
    w = [set(map(int, x)) for x in wants]; out = []
    for i in range(len(w)):
        for j in w[i]:
            if j > i and i in w[j]:
                out.append((i, j))
            if limit >= 3 and j > i:
                out += [(i, j, k) for k in w[j] if k > i and k != j and i in w[k]]
    return sorted(out)


def best_short(wants, limit=2):
    """2人の組だけ（limit=2）か3人の輪まで（limit=3）で、いちばん多くの人が取りかえられる組み方（輪の一覧）"""
    masks = {}
    for ring in short_rings(wants, limit):
        masks.setdefault(sum(1 << i for i in ring), ring)
    return [masks[m] for m in _pack(tuple(masks), {})[1]]


def _pack(sets, memo):
    """重ならない組の選び方で、人数の合計がいちばん大きいもの（全部を調べる。つながりのない所は分けて調べる）"""
    if not sets:
        return 0, ()
    if len(sets) == 1:
        return bin(sets[0]).count("1"), sets
    if sets in memo:
        return memo[sets]
    group, rest, grew = sets[0], list(sets[1:]), True
    part = [sets[0]]
    while grew:
        grew, left = False, []
        for m in rest:
            if m & group:
                group |= m; part.append(m); grew = True
            else:
                left.append(m)
        rest = left
    if rest:
        a, b = _pack(tuple(sorted(part)), memo), _pack(tuple(rest), memo)
        best = (a[0] + b[0], a[1] + b[1])
    else:
        count = {}
        for m in sets:
            x = m
            while x:
                low = x & -x; count[low] = count.get(low, 0) + 1; x ^= low
        leaf = None
        if all(bin(m).count("1") == 2 for m in sets):          # 2人の組だけなら、相手が1人しかいない人を先に組んでよい
            leaf = next((m for m in sets if any(c == 1 and m & v for v, c in count.items())), None)
        if leaf is not None:
            a = _pack(tuple(m for m in sets if not m & leaf), memo); best = (a[0] + 2, a[1] + (leaf,))
        else:
            v = max(count, key=lambda k: (count[k], -k))
            best = _pack(tuple(m for m in sets if not m & v), memo)
            for s in sets:
                if s & v:
                    a = _pack(tuple(m for m in sets if not m & s), memo)
                    if a[0] + bin(s).count("1") > best[0]:
                        best = (a[0] + bin(s).count("1"), a[1] + (s,))
    memo[sets] = best
    return best


# ---- 来た順に成立させる ----
def as_they_come(wants, limit=None):
    """番号の順に1人ずつ来て、待っている人と輪ができたらすぐ成立させる。いちばん短い輪を選び、
    同じ長さなら先に来た人の品を先にたどる。返り値：成立した輪の一覧（成立した順）"""
    waiting, out = set(), []
    for t in range(len(wants)):
        waiting.add(t); back = {t: None}; line, step, found = [t], 1, None
        while line and found is None and (limit is None or step <= limit):
            nxt = []
            for i in line:
                for j in sorted(map(int, wants[i])):
                    if j == t and i != t:
                        found = i; break
                    if j in waiting and j not in back:
                        back[j] = i; nxt.append(j)
                if found is not None:
                    break
            line = nxt; step += 1
        if found is not None:
            ring = []
            while found is not None:
                ring.append(found); found = back[found]
            out.append(ring[::-1]); waiting -= set(ring)
    return out


def people_in(rings):
    """輪に入った人の数"""
    return sum(map(len, rings))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    w = draw_wants(); hot = draw_wants(share=0.6)
    two = [people_in(best_short(x, 2)) for x in w]; three = [people_in(best_short(x, 3)) for x in w]
    anyr = [people_in(rings_of(best_any(x))) for x in w]; come = [people_in(as_they_come(x)) for x in w]
    hany = [people_in(rings_of(best_any(x))) for x in hot]
    return {"fair1_wants_person_1_to_3": (w[0, :3] + 1).tolist(),
            "fair1_hot_items": (np.flatnonzero(hot_items()[0]) + 1).tolist(),
            "fair1_people_two_three_any_come": [two[0], three[0], anyr[0], come[0]],
            "all_pairs": sum(len(short_rings(x, 2)) for x in w),
            "all_people_two": sum(two), "all_people_three": sum(three), "all_people_any": sum(anyr),
            "all_people_come": sum(come), "all_people_any_hot60": sum(hany),
            "mean_people_two": float(np.mean(two)), "mean_people_three": float(np.mean(three)),
            "mean_people_any": float(np.mean(anyr)), "mean_people_come": float(np.mean(come)),
            "mean_people_any_hot60": float(np.mean(hany))}


def rounded(got):
    """field_check() の小数を四捨五入で小数4桁にする"""
    return {k: round_half_up(v, 4) if isinstance(v, float) else v for k, v in got.items()}
