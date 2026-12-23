"""共通：フォント・保存先・自動の旋律の共通の場（場の種3429）"""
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
PURPLE = "#7b5ea7"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ================ 1. 手本の曲の作り方（ここだけを取り出しても使える） ================
# 音は12の高さ（0〜11の番号。0がいちばん低い）。次の音は、直前の1音だけで決まる割合の表から引く。
# 表の重み＝（その音の出やすさ NOTE_W）×（直前の音との幅の出やすさ STEP_W）。行ごとに足して1にする。
# 偏りの強さ bias は、この重みを bias 乗してから割合にする。大きいほど、次の音の候補が少ない音に集まる。
FIELD_SEED = 3429
NOTES = 12
NOTE_W = (15, 1, 10, 1, 12, 6, 1, 14, 1, 8, 1, 4)        # 音0〜11の出やすさ（よく出る音7つ、めったに出ない音5つ）
STEP_W = (8, 15, 25, 10, 6, 4, 1, 1, 1, 1, 1, 1)          # 直前の音との幅0〜11の出やすさ（上がるのも下がるのも同じ）
WEAK, MAIN, STRONG = 0.6, 1.0, 1.4                        # 偏りの強さ：弱い・主・強い


def first_share(bias=MAIN):
    """曲の1音目の割合［12］：音の出やすさ NOTE_W だけで決める"""
    w = np.array(NOTE_W, float) ** bias
    return w / w.sum()


def next_share(bias=MAIN):
    """直前の音（行）ごとの、次の音（列）の割合［12×12］"""
    a = np.arange(NOTES); w = np.array(NOTE_W, float)[None, :] * np.array(STEP_W, float)[np.abs(a[:, None] - a[None, :])]
    w = w ** bias
    return w / w.sum(1, keepdims=True)


def note_share(length, bias=MAIN):
    """長さ length の曲で、何音目かごとの音の割合［length×12］（表から計算した値）"""
    P = next_share(bias); r = [first_share(bias)]
    for _ in range(length - 1):
        r.append(r[-1] @ P)
    return np.array(r)


def make_songs(u, bias=MAIN):
    """0〜1の乱数 u［…×曲の長さ］から手本の曲（音の番号）を作る。1音に乱数を1つ使う"""
    cut = np.cumsum(next_share(bias), 1); c0 = np.cumsum(first_share(bias)); x = np.zeros(u.shape, np.int8)
    x[..., 0] = np.minimum(np.searchsorted(c0, u[..., 0], side="right"), NOTES - 1)
    for j in range(1, u.shape[-1]):
        v, b = u[..., j], x[..., j - 1]; y = np.zeros(v.shape, np.int8)
        for a in range(NOTES):
            m = b == a; y[m] = np.minimum(np.searchsorted(cut[a], v[m], side="right"), NOTES - 1)
        x[..., j] = y
    return x


def spread_of_next(bias=MAIN, length=32):
    """次の音の候補がいくつに集まるか：1÷（次の音の割合の2乗の合計）を、直前の音の出る割合で平均した数"""
    P = next_share(bias); f = note_share(length, bias)[:-1].mean(0)
    return float((f / (P ** 2).sum(1)).sum())


# ================ 2. この場の手本と、旋律の作り方 ================
# 手本の組1,000。1組に32音の曲が100曲あり、主はその頭の20曲。組ごとに20本の旋律を作る（合わせて20,000本）。
SETS, SONGS_MAX, SONGS, LEN, MADE = 1000, 100, 20, 32, 20
RUN = 8                                  # 「同じ続き」と数える音の数
END = 12                                 # 曲の終わりの印（使う場面だけ）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "next_after_note0_pct": [23.0769, 2.8846, 48.0769, 1.9231, 13.8462, 4.6154, 0.1923, 2.6923, 0.1923, 1.5385, 0.1923, 0.7692],
    "spread_weak": 6.6777,
    "spread_main": 4.2293,
    "spread_strong": 3.0914,
    "song1_first12": [7, 11, 9, 6, 7, 5, 7, 4, 2, 0, 0, 3],
    "other1_first12": [0, 4, 7, 5, 4, 2, 4, 6, 7, 0, 2, 5],
    "u_first3": [0.0353, 0.1244, 0.1655],
    "note_share_pct": [15.2959, 1.1767, 17.8117, 1.5044, 17.7017, 9.8789, 1.6094, 19.3955, 1.1569, 10.4945, 0.8405, 3.1339],
    "new_song_same_pct": 0.4724,
    "k1_same_pct": 0.637,
    "k1_unseen_pct": 0.4996,
    "k1_stop_pct": 0.005,
    "k1_mean_len": 31.9994,
    "k2_same_pct": 1.3868,
    "k2_unseen_pct": 0.5257,
    "k2_stop_pct": 3.505,
    "k2_mean_len": 31.4921,
    "k3_melody1": [7, 11, 9, 11, 9, 7, 4, 5, 4, 5, 7, 8, 9, 7, 7, 4, 0, 2, 4, 9, 9, 7, 9, 7, 4, 4, 2, 0, 2, 0, 5, 4],
    "k3_same_pct": 12.433,
    "k3_unseen_pct": 0.5038,
    "k3_stop_pct": 18.525,
    "k3_mean_len": 29.36,
    "k4_same_pct": 51.7487,
    "k4_unseen_pct": 0.5403,
    "k4_stop_pct": 38.555,
    "k4_mean_len": 27.0142,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """組ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√組の数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """組ごとの数 a・b の、合計どうしの割り算と幅。手本の組を1つの単位にする"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / b.mean() / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def gap_band(a, b, c, d):
    """同じ組での2つの割合の差 a÷b − c÷d と幅。組ごとに対にして出す"""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); r, q = a.sum() / b.sum(), c.sum() / d.sum()
    h = 1.96 * ((a - r * b) / b.mean() - (c - q * d) / d.mean()).std(ddof=1) / np.sqrt(len(a))
    return float(r - q), float(r - q - h), float(r - q + h)


def boot_band(fn, *cols, reps=1000):
    """組ごとの値の列 cols の平均から fn で出す値と、組を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0])
    r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i].mean() for x in c])
    return float(fn(*[x.mean() for x in c])), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def make_field(seed=FIELD_SEED, bias=MAIN):
    """手本 hand［組×100曲×32音］、別に作った曲 other［同じ形］、旋律に使う乱数 u［組×20本×32］。
    乱数は [種,0]・[種,1]・[種,2] の順の3つの流れ。偏りの強さを替えても乱数は同じ"""
    shape = (SETS, SONGS_MAX, LEN)
    hand = make_songs(np.random.default_rng([seed, 0]).random(shape), bias)
    other = make_songs(np.random.default_rng([seed, 1]).random(shape), bias)
    return hand, other, np.random.default_rng([seed, 2]).random((SETS, MADE, LEN))


def codes(x, k):
    """続く k 音を1つの番号にする［…×（長さ−k＋1）］"""
    n = x.shape[-1] - k + 1; c = np.zeros(x.shape[:-1] + (n,), np.int64)
    for i in range(k):
        c = c * NOTES + np.maximum(x[..., i:i + n], 0)
    return c


def next_table(hand, k, end=False, top=None):
    """直前 k 音の並びごとの、次の音の表。手本に出た所を1つずつ並べて持つ（組＋並びの番号 key、次の音 nxt）。
    end=True なら曲の終わりの印も次の音として数える。
    top=3 なら、並びごとによく続いた上から3つの音だけを残す（同じ回数なら、手本で先に出た音）"""
    S = len(hand); c = codes(hand, k); y = hand[..., k:]
    if end:
        y = np.concatenate([y, np.full(y.shape[:-1] + (1,), END, np.int8)], -1)
    else:
        c = c[..., :-1]
    key = (c + np.arange(S)[:, None, None] * NOTES ** k).ravel(); nxt = np.ascontiguousarray(y).ravel()
    o = np.argsort(key, kind="stable"); key, nxt = key[o], nxt[o]
    if top:
        pair, first, inv, cnt = np.unique(key * 13 + nxt, return_index=True, return_inverse=True, return_counts=True)
        g = pair // 13; r = np.lexsort((first, -cnt, g)); gs = g[r]
        start = np.r_[True, gs[1:] != gs[:-1]]; at = np.arange(len(r)); rank = np.empty(len(r), np.int64)
        rank[r] = at - np.maximum.accumulate(np.where(start, at, 0))
        ok = rank[inv.ravel()] < top; key, nxt = key[ok], nxt[ok]
    return {"k": k, "key": key, "nxt": nxt}


def look(T, last, sid, v):
    """直前の音 last［本×k］に続く音を、手本に出た所から同じ割合で1つ選ぶ（乱数 v）。出た所がなければ −1"""
    q = codes(last, T["k"])[:, 0] + sid * NOTES ** T["k"]
    lo = np.searchsorted(T["key"], q, "left"); n = np.searchsorted(T["key"], q, "right") - lo
    i = np.minimum(lo + np.minimum((v * n).astype(np.int64), np.maximum(n - 1, 0)), len(T["key"]) - 1)
    return np.where(n > 0, T["nxt"][i], -1)


def grow(hand, u, k, back=(), top=None, table=None, lent=None):
    """旋律を作る。始めの k 音は、手本からでたらめに選んだ1曲の頭の k 音（乱数は u の1列目）。
    j 音目は u の j 列目で選ぶ。次の音が見つからなければ back の短い続きを順に見て、それでもなければそこで終える。
    返り値：旋律［組×本×長さ］。止まった後は −1。lent は始めに借りる音の数（書かなければ k）"""
    S, M, L = u.shape; sid = np.repeat(np.arange(S), M); v = u.reshape(S * M, L)
    pick = np.minimum((v[:, 0] * hand.shape[1]).astype(np.int64), hand.shape[1] - 1)
    out = np.full((S * M, L), -1, np.int8); n0 = lent or k; out[:, :n0] = hand[sid, pick, :n0]
    Ts = [table or next_table(hand, k, top=top)] + [next_table(hand, b, top=top) for b in back]
    live = np.arange(S * M)
    for j in range(n0, L):
        y = np.full(len(live), -1, np.int64)
        for T in Ts:
            m = np.flatnonzero(y < 0)
            if len(m):
                w = live[m]; y[m] = look(T, out[w, j - T["k"]:j], sid[w], v[w, j])
        out[live, j] = y; live = live[y >= 0]
    return out.reshape(S, M, L)


def lengths(mel):
    """旋律の長さ（音の数）［組×本］"""
    return (mel >= 0).sum(-1)


def same_run(hand, mel, run=RUN):
    """旋律の続く run 音が、その組の手本のどこかに同じ順で出てくるか［組×本×始まりの位置］と、その続きがあるか"""
    S = len(hand); s = np.arange(S)[:, None, None] * NOTES ** run
    H = np.sort((codes(hand, run) + s).ravel()); q = codes(mel, run) + s; ok = mel[..., run - 1:] >= 0
    i = np.minimum(np.searchsorted(H, q), len(H) - 1)
    return (H[i] == q) & ok, ok


def per_set(hit, ok):
    """組ごとの、当たった続きの数と、続きの数"""
    return hit.sum((1, 2)), ok.sum((1, 2))


def share_of_same(hand, mel, run=RUN):
    """手本と同じ run 音の続き÷旋律の続きの数（全部の旋律を合わせる）と幅。割合のまま返す"""
    return ratio_band(*per_set(*same_run(hand, mel, run)))


def field_check():
    """共通の場の確かめの値（丸める前）"""
    P = next_share(); hand, other, u = make_field(); h, o = hand[:, :SONGS], other[:, :SONGS]
    g = {"next_after_note0_pct": (100 * P[0]).tolist(), "spread_weak": spread_of_next(WEAK), "spread_main": spread_of_next(),
         "spread_strong": spread_of_next(STRONG), "song1_first12": hand[0, 0, :12].tolist(),
         "other1_first12": other[0, 0, :12].tolist(), "u_first3": u[0, 0, :3].tolist(),
         "note_share_pct": (100 * np.bincount(h.ravel(), minlength=NOTES) / h.size).tolist(),
         "new_song_same_pct": 100 * share_of_same(h, o)[0]}
    for k in (1, 2, 3, 4):
        m = grow(h, u, k)
        if k == 3:
            g["k3_melody1"] = m[0, 0].tolist()
        g["k%d_same_pct" % k] = 100 * share_of_same(h, m)[0]
        g["k%d_unseen_pct" % k] = 100 * share_of_same(o, m)[0]
        g["k%d_stop_pct" % k] = float(100 * (lengths(m) < LEN).mean())
        g["k%d_mean_len" % k] = float(lengths(m).mean())
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
