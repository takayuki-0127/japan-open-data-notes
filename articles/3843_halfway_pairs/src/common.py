"""共通：フォント・保存先・裏返した札合わせの共通の場（場の種3837）"""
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



# ---------------- 共通の場（場の種3837） ----------------
# 20組40枚の絵札を裏返して並べ、1手に2枚ずつめくる。同じ絵なら取り、違えば裏に戻す。
# めくる人は、直前に見た札をM枚まで、場所と絵の両方で覚える（あふれたら古い札から忘れる）。
FIELD_SEED = 3837
PAIRS = 20                     # 組の数（札は40枚）
RUNS = 20_000                  # 1つの置き方で遊ぶ回数
BATCH = 1_000                  # まとめて進める回数（1,000回ごとに乱数を作り直す）
ALL = 10_000                   # 全部覚える（札の枚数より大きい数なら何でもよい）
LIMIT = 100_000                # 手数の打ち切り（ここまで続いたら止めて知らせる）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_first10_faces": [11, 2, 10, 0, 4, 10, 18, 18, 15, 14],
    "all_first5_hands": [31, 32, 32, 31, 33],
    "all_mean_hands": 31.7581,
    "all_sum_hands": 635162,
    "all_mean_lucky": 0.6981,
    "m10_first5_hands": [36, 33, 32, 33, 38],
    "m10_mean_hands": 34.6616,
    "m10_sum_hands": 693232,
    "m10_mean_lucky": 0.9255,
    "m8_first5_hands": [39, 42, 33, 41, 41],
    "m8_mean_hands": 38.6997,
    "m8_sum_hands": 773994,
    "m8_mean_lucky": 1.1974,
    "m6_first5_hands": [42, 47, 40, 51, 52],
    "m6_mean_hands": 46.8536,
    "m6_sum_hands": 937071,
    "m6_mean_lucky": 1.684,
    "m5_first5_hands": [44, 60, 55, 63, 57],
    "m5_mean_hands": 54.0383,
    "m5_sum_hands": 1080766,
    "m5_mean_lucky": 2.0989,
    "two_m8_mean_hands": 38.6997,
    "two_m8_first_player": 10.0083,
    "exact_all_hands": 31.7608,
    "exact_all_lucky": 0.6963,
    "exact_none_hands": 400.0,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(x):
    """平均と、数えた回数による幅（平均±1.96×標準誤差）"""
    x = np.asarray(x, float)
    m, e = x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - e), float(m + e)


def share_band(hit):
    """割合（%）と、数えた回数による幅"""
    p = float(np.mean(hit)); e = 1.96 * np.sqrt(p * (1 - p) / len(hit))
    return 100 * p, 100 * (p - e), 100 * (p + e)


def ratio_band(x, y):
    """別々に遊んだ x の平均÷y の平均と、数えた回数による幅（2つの平均の散らばりから出す近似）"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = x.mean() / y.mean()
    e = 1.96 * r * np.sqrt(x.var(ddof=1) / len(x) / x.mean() ** 2 + y.var(ddof=1) / len(y) / y.mean() ** 2)
    return float(r), float(r - e), float(r + e)


def _kth(mask, u):
    """行ごとに、mask が真の所から1つを同じ出やすさで選ぶ"""
    c = np.cumsum(mask, axis=1, dtype=np.int32)
    k = (u * c[:, -1]).astype(np.int32)
    return np.argmax(c > k[:, None], axis=1)


def _forget_over(K, stamp, keep):
    """覚えている札が M 枚を超えた人は、見たのがいちばん古い札から忘れる"""
    for p, m in enumerate(keep):
        if m >= K.shape[2]:
            continue
        while True:
            over = np.flatnonzero(K[:, p].sum(axis=1) > m)
            if not len(over):
                break
            old = np.argmin(np.where(K[over, p], stamp[over], np.iinfo(np.int32).max), axis=1)
            K[over, p, old] = False


def _slip_to(here, p, u_slip, u_way, slip, cols, ways):
    """札 p の場所を、割合 slip で、まだ机にある隣の1つと覚え違える。隣が残っていなければ正しく覚える"""
    n = here.shape[1]; rows = np.arange(len(p)); q = p.copy()
    cand = np.zeros((len(p), 4), bool); pos = np.zeros((len(p), 4), np.int64)
    for j, step in enumerate((-1, 1, -cols, cols)[:ways]):
        t = p + step
        ok = (t >= 0) & (t < n)
        if j < 2:
            ok &= (t // cols) == (p // cols)
        t = np.where(ok, t, 0)
        cand[:, j] = ok & here[rows, t]; pos[:, j] = t
    go = (u_slip < slip) & cand.any(axis=1)
    if go.any():
        q[go] = pos[go, _kth(cand[go], u_way[go])]
    return q


def play(keep=(ALL,), seed=FIELD_SEED, runs=RUNS, pairs=PAIRS, copies=2, odd=0, second="new", again=True,
         slip=0.0, cols=8, ways=4, fade=0.0, enter="after", hold=False, renew=True, order="any"):
    """札合わせを runs 回遊ぶ。
    keep：人ごとの覚える枚数 M（人の数だけ並べる）。始める人は、遊びの回ごとに順に入れかえる
    copies：同じ絵の枚数、odd：相手のない札の枚数
    second：1枚目の相手が分からないときの2枚目。"new"＝覚えていない札、"seen"＝覚えている札（人ごとに並べてもよい）
    again：組を取った人が続けてめくる
    slip：場所を1つ隣と覚え違える割合（cols 列に並べ、ways=4 なら前後左右、2 なら左右の隣）
    fade：1手ごとに、覚えている札をこの割合で忘れる（人ごとに並べてもよい）
    enter："after"＝めくった2枚を手の終わりに覚える、"at once"＝1枚目をめくった時に覚える（あふれた札を先に忘れる）
    hold：組が分かっていても、覚えていない札があるうちは取らない
    renew：覚えている札をまた見たとき、いま見たものとして新しくする
    order：分かっている組が2つ以上あるときに先に取る組。"any"＝絵の番号が小さい組（並べ方がでたらめなので、でたらめに選ぶのと同じ）、
    "new"＝いちばん新しく見た札のある組、"old"＝いちばん古く見た札のある組
    返り値：hands＝終わるまでの手数、got_at＝k組目を取った手（回×組）、lucky＝相手を知らずに合った組の数、
    score＝人ごとの取った組（回×人。始めた人からの順でなく、keep の順）、first＝始めた人の番号"""
    P = len(keep); second = (second,) * P if isinstance(second, str) else tuple(second)
    ntake = pairs; N = 2 * pairs + odd; kinds = 2 * pairs // copies + odd
    base_face = np.concatenate([np.arange(2 * pairs) // copies, 2 * pairs // copies + np.arange(odd)]).astype(np.int64)
    hands = np.zeros(runs, np.int64); got_at = np.zeros((runs, ntake), np.int64)
    lucky = np.zeros(runs, np.int64); score = np.zeros((runs, P), np.int64); first = np.arange(runs) % P
    fades = np.broadcast_to(np.asarray(fade, float), (P,))
    use_seen = np.array([s == "seen" for s in second])
    for lo in range(0, runs, BATCH):
        ids = np.arange(lo, min(runs, lo + BATCH)); T = len(ids)
        face = np.random.default_rng([seed, lo // BATCH, 0]).permuted(np.tile(base_face, (T, 1)), axis=1)   # 札の並べ方
        rng = np.random.default_rng([seed, lo // BATCH, 1])          # めくる札の選び方・覚え違い・忘れ方
        here = np.ones((T, N), bool); bel = face.copy()              # bel＝その場所にあると覚えている絵
        stamp = np.zeros((T, N), np.int32); K = np.zeros((T, P, N), bool)
        who = first[ids].copy(); taken = np.zeros(T, np.int64); t = 0
        while len(ids):
            t += 1
            if t > LIMIT:
                raise RuntimeError("手数が打ち切りを超えた")
            T = len(ids); rows = np.arange(T); u = rng.random((T, 2))
            know = K[rows, who]
            cnt = np.bincount((rows[:, None] * kinds + bel)[know], minlength=T * kinds).reshape(T, kinds)
            pf = cnt >= 2; has = pf.any(axis=1)
            unk = here & ~know; none = ~unk.any(axis=1)
            if hold:
                has &= none
            g = np.argmax(pf, axis=1)
            unk[none] = here[none]
            a = _kth(unk, u[:, 0])
            if has.any():                                            # 組が分かっている：新しく見た方からめくる
                h = np.flatnonzero(has)
                if order != "any":
                    z = know[h] & pf[h[:, None], bel[h]]
                    e = np.argmax(np.where(z, stamp[h], -1), axis=1) if order == "new" else np.argmin(np.where(z, stamp[h], np.iinfo(np.int32).max), axis=1)
                    g[h] = bel[h, e]
                a[h] = np.argmax(np.where(know[h] & (bel[h] == g[h, None]), stamp[h], -1), axis=1)
            f = face[rows, a]
            if enter == "at once":
                fresh = ~K[rows, :, a]
                K[rows, :, a] = True; stamp[rows, a] = np.where(renew | fresh.any(axis=1), 2 * t, stamp[rows, a])
                _forget_over(K, stamp, keep); know = K[rows, who]
            know[rows, a] = False
            m = know & (bel == f[:, None]); found = m.any(axis=1)
            b = np.argmax(np.where(m, stamp, -1), axis=1)            # 相手を覚えていれば、それをめくる
            nf = np.flatnonzero(~found)
            if len(nf):
                k2 = know[nf]; other = here[nf].copy(); other[np.arange(len(nf)), a[nf]] = False
                pick = other & ~k2
                sw = use_seen[who[nf]] & k2.any(axis=1)
                pick[sw] = k2[sw]
                empty = ~pick.any(axis=1); pick[empty] = other[empty]
                b[nf] = _kth(pick, u[nf, 1])
            hit = face[rows, b] == f
            w = np.flatnonzero(hit); x = np.flatnonzero(~hit)
            if len(w):
                here[w, a[w]] = False; here[w, b[w]] = False
                K[w, :, a[w]] = False; K[w, :, b[w]] = False
                got_at[ids[w], taken[w]] = t; taken[w] += 1
                lucky[ids[w]] += ~found[w]; score[ids[w], who[w]] += 1
                if slip:                                             # 取り終えた絵の、まちがった覚えは消す
                    gone = ~(here[w] & (face[w] == f[w, None])).any(axis=1); v = w[gone]
                    K[v] &= ~(bel[v] == f[v, None])[:, None, :]
            if len(x):
                us = rng.random((T, 4)) if slip else None
                for j, c in enumerate((a, b)):
                    q = c[x]
                    if slip:
                        q = _slip_to(here[x], q, us[x, 2 * j], us[x, 2 * j + 1], slip, cols, ways)
                    old = K[x, :, q].any(axis=1)
                    stamp[x, q] = np.where(renew | ~old, 2 * t + j, stamp[x, q])
                    bel[x, q] = face[x, c[x]]; K[x, :, q] = True
                _forget_over(K, stamp, keep)
            if fades.any():
                K &= rng.random(K.shape) >= fades[None, :, None]
            who = np.where(hit & again, who, (who + 1) % P)
            done = taken == ntake
            if done.any():
                hands[ids[done]] = t; s = ~done
                ids, face, here, bel, stamp, K, who, taken = (z[s] for z in (ids, face, here, bel, stamp, K, who, taken))
    return dict(hands=hands, got_at=got_at, lucky=lucky, score=score, first=first)


def by_turn(r):
    """人ごとの取った組を、始めた人・2番目・…の順に並べ直す"""
    P = r["score"].shape[1]
    return np.take_along_axis(r["score"], (r["first"][:, None] + np.arange(P)) % P, axis=1)


def exact_all(pairs=PAIRS):
    """全部覚える人の手数と、偶然合う組の平均（式。まだ1枚も見ていない絵 a 種と、片方だけ見た絵 b 種で順に出す）"""
    from functools import lru_cache

    @lru_cache(None)
    def e(a, b):
        if a == 0 and b == 0:
            return 0.0, 0.0
        n = 2 * a + b; h = l = 0.0
        if b:
            x = e(a, b - 1); h += b / n * (1 + x[0]); l += b / n * x[1]
        if a:
            p = 2 * a / n; m = n - 1
            x = e(a - 1, b); h += p / m * (1 + x[0]); l += p / m * (1 + x[1])
            if b:                                                    # 2枚目が覚えている絵：次の手で取る
                x = e(a - 1, b); h += p * b / m * (2 + x[0]); l += p * b / m * x[1]
            if a > 1:
                x = e(a - 2, b + 2); q = p * 2 * (a - 1) / m; h += q * (1 + x[0]); l += q * x[1]
        return h, l
    return e(pairs, 0)


def exact_none(pairs=PAIRS, copies=2):
    """まったく覚えない人の手数の平均（式。残りの札からでたらめに2枚めくって同じ絵になる割合の逆数を足す）"""
    from functools import lru_cache

    @lru_cache(None)
    def e(left):
        n = sum(left)
        if n == 0:
            return 0.0
        same = sum(c * (c - 1) for c in left); s = n * (n - 1) / same
        for c in set(left):
            z = list(left); z.remove(c); z.append(c - 2)
            s += left.count(c) * c * (c - 1) / same * e(tuple(sorted(y for y in z if y)))
        return s
    return e((copies,) * (2 * pairs // copies))


def field_check():
    """共通の場の確かめの値（場の種3837、20,000回ずつ）"""
    got = {}
    rng = np.random.default_rng([FIELD_SEED, 0, 0])
    got["run1_first10_faces"] = [int(v) for v in rng.permuted(np.tile(np.arange(40) // 2, (BATCH, 1)), axis=1)[0, :10]]
    for name, m in (("all", ALL), ("m10", 10), ("m8", 8), ("m6", 6), ("m5", 5)):
        r = play((m,))
        got[f"{name}_first5_hands"] = [int(v) for v in r["hands"][:5]]
        got[f"{name}_mean_hands"] = float(r["hands"].mean())
        got[f"{name}_sum_hands"] = int(r["hands"].sum())
        got[f"{name}_mean_lucky"] = float(r["lucky"].mean())
    r = play((8, 8))
    got["two_m8_mean_hands"] = float(r["hands"].mean())
    got["two_m8_first_player"] = float(by_turn(r)[:, 0].mean())
    got["exact_all_hands"], got["exact_all_lucky"] = exact_all()
    got["exact_none_hands"] = exact_none()
    return got


def rounded(d, nd=4):
    f = lambda v: [f(x) for x in v] if isinstance(v, (list, tuple)) else (v if isinstance(v, int) else round_half_up(v, nd))
    return {k: f(v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check()
    for k, v in got.items():
        print(k, v)
    print("all_equal", rounded(got) == FIELD_EXPECTED)
