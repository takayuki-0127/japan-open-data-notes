"""共通：フォント・保存先・靴下の片割れの共通の場（場の種3789）"""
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


# ---------------- 共通の場（場の種3789） ----------------
# 20組・40枚の架空の靴下が、かごの中でまざっている。1枚ずつ取り出し、机に同じ柄があれば組にし、なければ机に置く。
# どちらの足にもはける靴下と置く。取り出す順・なくなり方・はける回数の決まりは、どれも作成者が置いたもの。
FIELD_SEED = 3789
RUNS = 20000                  # 1回の片付けをくり返す数
PAIRS = 20                    # 組の数（靴下は2倍の枚数）
WEEK_RUNS = 20000             # 週ごとに進める場面のくり返し
DAY_RUNS = 2000               # 日ごとに進める場面のくり返し

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first8_socks": [12, 23, 1, 10, 38, 33, 9, 16],
    "run1_desk_1_to_12": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 10],
    "run1_peak": 11,
    "run1_peak_at": 11,
    "run1_compare": 192,
    "mean_peak": 12.0214,
    "exact_peak": 12.0265,
    "mean_peak_at": 18.7056,
    "mean_desk_at_20": 10.2705,
    "formula_desk_at_20": 10.2564,
    "mean_compare": 210.0802,
    "exact_compare": 210.0,
    "mean_pairs_lost10": 11.151,
    "all_peak": 240428,
    "all_compare": 4201603,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√個数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """回ごとの値 a・b の、平均どうしの割り算 a÷b と幅（同じ番号の回を組にする）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * (a - r * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(r - h), float(r + h)


# ---- かごから取り出す順 ----
def draw_order(seed=FIELD_SEED, pairs=PAIRS, runs=RUNS, near=0.0, left_first=False):
    """取り出す順［回×枚］。靴下 i は組 i//2 の片方。[種, 組の数] から random((回, 枚)) を1回で引き、小さい順に取り出す。
    near：相手どうしが近くにかたまる強さ（0 はでたらめ、1 なら必ず隣）。left_first：各組の1枚目が全部先に出てくる"""
    rng = np.random.default_rng([seed, pairs]); key = rng.random((runs, 2 * pairs))
    if near:
        key = (1 - near) * key + near * np.repeat(rng.random((runs, pairs)), 2, axis=1)
    if left_first:
        key = key + np.tile([0.0, 1.0], pairs)
    return np.argsort(key, axis=1, kind="stable")


def pattern_of(sock, kinds=None):
    """靴下の番号→柄の番号。None なら組ごとに全部違う柄、10なら10種類（20組なら同じ柄が2組ずつ）"""
    return sock // 2 if kinds is None else sock // 2 % kinds


def desk_path(order, kinds=None):
    """1枚取り出すたびの、机に並ぶ片方の枚数［回×枚］（組にできたら机から1枚減る）"""
    R, N = order.shape; pat = pattern_of(order, kinds); odd = np.zeros((R, kinds or N // 2), bool); s = np.zeros(R, np.int64)
    out = np.zeros((R, N), np.int64); r = np.arange(R)
    for t in range(N):
        p = pat[:, t]; hit = odd[r, p]; s += np.where(hit, -1, 1); odd[r, p] = ~hit; out[:, t] = s
    return out


def peak_exact(pairs=PAIRS):
    """全部違う柄のとき。机のいちばん多い枚数の確からしさと、枚数ごとの平均の片方（式）を、数え上げで出す"""
    N = 2 * pairs; p = np.zeros((pairs + 2, pairs + 2)); p[0, 0] = 1            # p[いまの枚数, これまでの最大]
    for k in range(N):
        q = np.zeros_like(p)
        for s in range(min(k, pairs) + 1):
            m = s / (N - k)
            if s:
                q[s - 1] += p[s] * min(m, 1)
            if m < 1:
                a = p[s] * (1 - m); q[s + 1, s + 1:] += a[s + 1:]; q[s + 1, s + 1] += a[:s + 1].sum()
        p = q
    dist = p.sum(0); k = np.arange(1, N + 1)
    return dist, k * (N - k) / (N - 1)


# ---- 1枚ずつ見比べる ----
def fold(order, kinds=None, similar=0, mistake=0.0, rng=None, seek="old", take=None):
    """机の片方と1枚ずつ見比べながら組を作る。seek："old" は先に置いた物から、"new" はあとから置いた物から見比べ、
    "right" は正しい相手が机にあれば必ずそれを選び、ないときだけ似た柄と間違える。
    similar：よく似た柄の組の数（0 なら似た柄はない）。似た柄の片方と見比べるたびに mistake の割合で組にしてしまう。
    take：取り出す靴下だけ True の表［回×靴下の番号］（一部だけで組を作るとき）。
    返り値：compare［回］見比べた回数、peak［回］机のいちばん多い枚数、wrong［回］違う相手の組に入った靴下の枚数、
    left［回］最後に机に残った枚数、desk［回×靴下の番号］机に残った靴下"""
    R, N = order.shape; r = np.arange(R); desk = np.zeros((R, N), bool); at = np.zeros((R, N), np.int64)
    comp = np.zeros(R, np.int64); peak = np.zeros(R, np.int64); wrong = np.zeros(R, np.int64); s = np.zeros(R, np.int64)
    order_view = slice(None, None, -1) if seek == "new" else slice(None)
    for t in range(N):
        new = order[:, t]; go = np.ones(R, bool) if take is None else take[r, new]
        if t:
            on = desk[:, :t][:, order_view]; old = at[:, :t][:, order_view]; pn = pattern_of(new, kinds)[:, None]; po = pattern_of(old, kinds)
            right = on & (po == pn); bad = np.zeros_like(right)
            if similar and mistake:
                bad = on & ~right & (po // similar == pn // similar) & (rng.random((R, t)) < mistake)
                if seek == "right":
                    bad &= ~right.any(1)[:, None]
            hit = right | bad; got = hit.any(1) & go; i = hit.argmax(1); seen = np.cumsum(on, axis=1)
            comp += np.where(go, np.where(got, seen[r, i], s), 0); wrong += 2 * (got & bad[r, i]); j = t - 1 - i if seek == "new" else i
            desk[r[got], j[got]] = False
        else:
            got = np.zeros(R, bool)
        at[:, t] = new; desk[:, t] = go & ~got; s += np.where(go, np.where(got, -1, 1), 0); peak = np.maximum(peak, s)
    rest = np.zeros((R, N), bool); a, b = np.nonzero(desk); rest[a, at[a, b]] = True
    return dict(compare=comp, peak=peak, wrong=wrong, left=s, desk=rest)


def compare_exact(pairs):
    """全部違う柄を1つの山から組にするとき、見比べる回数の平均（式。組の数×(組の数＋1)÷2 と同じ）：片方が s 枚ある所へ1枚出すと、相手がなければ s 回、あれば平均 (s+1)÷2 回"""
    N = 2 * pairs; p = np.zeros(pairs + 2); p[0] = 1; total = 0.0
    for k in range(N):
        q = np.zeros_like(p)
        for s in range(min(k, pairs) + 1):
            m = min(s / (N - k), 1); total += p[s] * (m * (s + 1) / 2 + (1 - m) * s)
            if s:
                q[s - 1] += p[s] * m
            if m < 1:
                q[s + 1] += p[s] * (1 - m)
        p = q
    return total


def by_people(order, people):
    """かごの山を people 人ででたらめに同じ枚数ずつ（割り切れなければ1枚違い）に分け、同時に別々に組を作る。
    そのあと1人目が、自分の机はそのままに、ほかの人の残りを1枚ずつ見比べて組にする。
    返り値：left［回］手もとに相手のない靴下の合計、longest［回］いちばん多く見比べた人の回数、pool［回］持ち寄ってから見比べる回数、
    all［回］全員の見比べる回数の合計（持ち寄る前）"""
    R, N = order.shape; r = np.arange(R)[:, None]; who = np.arange(N) * people // N; each = []; first = None; rest = np.zeros((R, N), bool)
    for h in range(people):
        take = np.zeros((R, N), bool); take[r, order[:, who == h]] = True; f = fold(order, take=take); each.append(f["compare"]); rest |= f["desk"]
        first = f["left"] if h == 0 else first
    each = np.array(each); f = fold(order, take=rest)          # 1人目の残りが先に並ぶ（1人目の分どうしは、もう見比べてあるので引く）
    return dict(left=rest.sum(1), longest=each.max(0), pool=f["compare"] - first * (first - 1) // 2, all=each.sum(0), after=f["left"])


def by_color(order, sizes):
    """先に色で分けた山（1色に sizes 組ずつ）を1つずつ片付ける。返り値：見比べる回数の合計［回］、机のいちばん多い枚数［回］"""
    R, N = order.shape; edge = np.cumsum([0, *sizes]); comp = np.zeros(R, np.int64); peak = np.zeros(R, np.int64)
    for a, b in zip(edge[:-1], edge[1:]):
        f = fold(order, take=np.broadcast_to((np.arange(N) // 2 >= a) & (np.arange(N) // 2 < b), (R, N))); comp += f["compare"]; peak = np.maximum(peak, f["peak"])
    return comp, peak


# ---- 机の置き場に限りがある ----
def limited_desk(room, seed, pairs=PAIRS, runs=RUNS, aside=False):
    """机に room 枚までしか置けないとき、組を作り終えるまでに手に取る回数［回］。全部違う柄。
    置けない分はかごに戻してまたまぜる。aside=True なら、横によけておき、かごが空になってから戻す"""
    rng = np.random.default_rng([seed, 1]); N = 2 * pairs; box = np.tile(np.arange(N), (runs, 1)); n = np.full(runs, N); side = np.zeros((runs, N), bool)
    desk = np.zeros((runs, pairs), bool); s = np.zeros(runs, np.int64); took = np.zeros(runs, np.int64); live = np.arange(runs)
    while len(live):
        i = (rng.random(len(live)) * n[live]).astype(np.int64); x = box[live, i]; q = x // 2; took[live] += 1
        hit = desk[live, q]; put = ~hit & (s[live] < room); back = ~hit & ~put; out = np.ones(len(live), bool) if aside else ~back
        desk[live[hit], q[hit]] = False; desk[live[put], q[put]] = True; s[live] += put.astype(np.int64) - hit
        o = live[out]; n[o] -= 1; box[o, i[out]] = box[o, n[o]]
        if aside:
            side[live[back], x[back]] = True
            for e in live[(n[live] == 0) & side[live].any(1)]:
                f = np.nonzero(side[e])[0]; box[e, :len(f)] = f; n[e] = len(f); side[e] = False
        live = live[n[live] > 0]
    return took


def limited_exact(room, pairs=PAIRS):
    """同じ決まり（かごに戻してまぜる）の、手に取る回数の平均を数え上げで出す"""
    from functools import lru_cache
    @lru_cache(None)
    def go(b, s):                                             # かごに b 枚、机に s 枚
        if b == 0:
            return 0.0
        if s == room:
            return b / s + go(b - 1, s - 1)
        return 1 + (s / b * go(b - 1, s - 1) if s else 0) + ((b - s) / b * go(b - 1, s + 1) if b > s else 0)
    return go(2 * pairs, 0)


# ---- なくす ----
def pairs_left(order, lost, kinds=None):
    """取り出す順の始めの lost 枚をなくした物とみなし、残りで作れる組の数［回］"""
    R = len(order); pat = pattern_of(order[:, lost:], kinds); kinds = kinds or order.shape[1] // 2; key = (np.arange(R)[:, None] * kinds + pat).ravel()
    return (np.bincount(key, minlength=R * kinds).reshape(R, kinds) // 2).sum(1)


def wait_weeks(wait, seed, lose=0.02, come_back=0.7, found=0.3, weeks=52, per_week=1, runs=WEEK_RUNS, pairs=PAIRS):
    """なくした靴下があとから出てくる1年。1週ごとに、はいている組の1枚ずつが lose でなくなり、前の週までになくした物のうち出てくる物が
    found で見つかる。なくした物の come_back があとから出てくる。片割れは wait 週待って捨てる（None なら捨てない、0 なら見つけたその週）。
    取ってある片割れはなくならない。per_week：1週を分ける数（割合は同じ1週あたりになるよう直す）。
    返り値：組の数［回］（最後の週の終わり）、片割れの枚数［回×刻み］（捨てたあと）、出てきたときに相手がもうない枚数［回］、捨てた枚数［回］"""
    rng = np.random.default_rng([seed, 1]); a = 1 - (1 - lose) ** (1 / per_week); b = 1 - (1 - found) ** (1 / per_week)
    st = np.zeros((runs, pairs, 2), np.int8)                 # 0 手もとにある、1 なくなって、あとで出てくる、2 もうない
    age = np.full((runs, pairs, 2), -1, np.int64); steps = weeks * per_week; kept = np.zeros((runs, steps)); late = np.zeros(runs, np.int64); thrown = np.zeros(runs, np.int64)
    for t in range(steps):
        u = rng.random((3, runs, pairs, 2)); worn = (st == 0).all(2)[:, :, None]
        out = worn & (u[0] < a); come = (st == 1) & (u[2] < b); st[come] = 0; late += (come & (st[:, :, ::-1] == 2)).sum((1, 2))
        st[out & (u[1] < come_back)] = 1; st[out & (u[1] >= come_back)] = 2
        home = st == 0; single = home & ~home[:, :, ::-1]; age = np.where(single, age + 1, -1)
        if wait is not None:
            bin_ = single & (age >= wait * per_week); st[bin_] = 2; age[bin_] = -1; thrown += bin_.sum((1, 2)); single &= ~bin_
        kept[:, t] = single.sum((1, 2))
    return (st == 0).all(2).sum(1), kept, late, thrown


def buy_more(same, seed, lose=0.01, weeks=156, line=14, buy=6, per_week=1, runs=WEEK_RUNS, pairs=PAIRS, start_same=False):
    """組が line 組を切るたびに buy 組を買い足す3年。はいている組の1枚ずつが1週に lose でなくなる。片割れは捨てずに取っておき、なくならない。
    same："diff" は1組ずつ全部違う柄、"batch" は1回に買う分だけ同じ柄で回ごとに違う柄、"same" はいつも同じ柄。始めの20組は全部違う柄（start_same なら全部、買う柄と同じ）。
    返り値：買い足した回数［回］、最後にたまった片割れ［回］、最後の組の数［回］"""
    rng = np.random.default_rng([seed, 1]); a = 1 - (1 - lose) ** (1 / per_week)
    solo = np.full(runs, 0 if start_same else pairs); left = np.zeros(runs, np.int64)          # 1組ずつ違う柄の、そろった組の数と片割れ
    many = np.zeros((runs, 1 if same != "batch" else 60), np.int64); times = np.zeros(runs, np.int64); r = np.arange(runs)
    if start_same:
        many[:, 0] = 2 * pairs
    for _ in range(weeks * per_week):
        broke = rng.binomial(solo, 1 - (1 - a) ** 2); both = rng.binomial(broke, a / (2 - a)); solo -= broke; left += broke - both
        many -= rng.binomial(many // 2 * 2, a); need = solo + (many // 2).sum(1) < line
        times += need
        if same == "diff":
            solo += buy * need
        else:
            many[r[need], (times[need] - 1) if same == "batch" else 0] += 2 * buy
    return times, left + (many % 2).sum(1), solo + (many // 2).sum(1)


# ---- はく ----
def wear_out(kinds, seed, mean=60, shape=4, floor=7, pick="any", weekly=False, runs=DAY_RUNS, pairs=PAIRS):
    """1日1組はき、あなの空いた1枚だけを捨てる。はける組が floor 組を下回った日［回］と、そのとき残る片割れ［回］。
    はける回数は、平均 mean・ばらつき mean÷√shape の、右にすその長い分布を四捨五入した1以上の整数。
    pick："any" はそろう組からでたらめ、"least" はその柄のはける靴下のうち、はいた回数の少ない2枚を持つ柄を選ぶ。
    weekly：7日ごとにまとめて洗い、それまで同じ靴下は使えない（足りなければその日に洗う）"""
    lr = np.random.default_rng([seed, 0]); rng = np.random.default_rng([seed, 1]); N = 2 * pairs
    life = np.maximum(1, np.floor(lr.gamma(shape, mean / shape, (runs, N)) + 0.5)).astype(np.int64)
    pat = pattern_of(np.arange(N), kinds); one = np.eye(kinds, dtype=np.int64)[pat]; used = np.zeros((runs, N), np.int64); day = np.zeros(runs, np.int64); rest = np.zeros(runs, np.int64)
    clean = np.ones((runs, N), bool); live = np.arange(runs); d = 0
    while len(live):
        d += 1; ok = used[live] < life[live]
        if weekly:
            if d % 7 == 1:
                clean[:] = True
            c = ok & clean[live]; none = ((c @ one) // 2).sum(1) == 0; clean[live[none]] = True; c = ok & clean[live]
        else:
            c = ok
        u = rng.random((len(live), N + 1)); key = np.where(c, u[:, :N] + (used[live] * 2 if pick == "least" else 0), np.inf)
        can = (c @ one) // 2
        if pick == "least":
            best = np.full((len(live), kinds), np.inf)
            for k in range(kinds):
                best[:, k] = np.partition(key[:, pat == k], 1, axis=1)[:, :2].sum(1)
            k = best.argmin(1)
        else:
            cum = np.cumsum(can, axis=1); k = (cum <= (u[:, N] * cum[:, -1])[:, None]).sum(1)
        key = np.where(pat[None, :] == k[:, None], key, np.inf); two = np.argpartition(key, 1, axis=1)[:, :2]
        used[live[:, None], two] += 1; clean[live[:, None], two] = False
        have = (used[live] < life[live]) @ one; end = (have // 2).sum(1) < floor
        day[live[end]] = d; rest[live[end]] = (have[end] % 2).sum(1); live = live[~end]
    return day, rest


def drawer(back, seed, at_random=0.0, wash=7, days=365, runs=DAY_RUNS, pairs=PAIRS):
    """引き出しの上から1日1組はく1年。wash 日ごとに洗い、でたらめな順に重ねて back="top" は上に、"bottom" は下に戻す。
    at_random：上からでなく、引き出しの中からでたらめに取る日の割合。返り値：はいた日数［回×組］"""
    rng = np.random.default_rng([seed, 1]); r = np.arange(runs); pos = np.tile(np.arange(pairs, dtype=float), (runs, 1)); inside = np.ones((runs, pairs), bool); worn = np.zeros((runs, pairs), np.int64)
    for d in range(1, days + 1):
        u = rng.random((runs, pairs + 1)); rand = u[:, pairs] < at_random
        i = np.where(inside, np.where(rand[:, None], u[:, :pairs], pos), np.inf).argmin(1); worn[r, i] += 1; inside[r, i] = False
        if d % wash == 0:
            u = rng.random((runs, pairs)); new = u - d * 10 if back == "top" else u + d * 10 + pairs
            pos = np.where(inside, pos, new); inside[:] = True
    return worn


def top_share(worn, n=5):
    """いちばんはいた n 組が、全部の日の何%を受け持ったか［回］"""
    return np.sort(worn, axis=1)[:, -n:].sum(1) * 100 / worn.sum(1)


# ---- 確かめ ----
def field_check():
    """共通の場の確かめの値（丸める前）"""
    o = draw_order(); d = desk_path(o); f = fold(o); peak = d.max(1); first = d.argmax(1) + 1
    dist, avg = peak_exact()
    return {"run1_first8_socks": o[0, :8].tolist(), "run1_desk_1_to_12": d[0, :12].tolist(), "run1_peak": int(peak[0]), "run1_peak_at": int(first[0]), "run1_compare": int(f["compare"][0]),
            "mean_peak": float(peak.mean()), "exact_peak": float((dist * np.arange(len(dist))).sum()), "mean_peak_at": float(first.mean()), "mean_desk_at_20": float(d[:, 19].mean()), "formula_desk_at_20": float(avg[19]),
            "mean_compare": float(f["compare"].mean()), "exact_compare": float(compare_exact(PAIRS)), "mean_pairs_lost10": float(pairs_left(o, 10).mean()),
            "all_peak": int(peak.sum()), "all_compare": int(f["compare"].sum())}


def rounded(got, nd=4):
    return {k: round_half_up(v, nd) if isinstance(v, float) else v for k, v in got.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, rounded({k: v})[k], v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
