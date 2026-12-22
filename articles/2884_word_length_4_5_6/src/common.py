"""共通：フォント・保存先・企画174の共通の場（場の種2877）"""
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


# ---------------- 企画174 共通の場（場の種2877） ----------------
# 決まった字数の架空の言葉を、1回試すごとに返る手がかり（場所も合う／文字だけ合う／ない）で当てる遊び。
# 言葉は文字の番号（0〜19。見せるときは A〜T）の並び。言葉の番号は一覧の中の順。
FIELD_SEED = 2877
N_LETTERS = 20
N_FIRST = 5                    # A〜E の5文字（偶数番目の場所に多い組）。残りの F〜T の15文字は奇数番目の場所に多い
MIX = 0.05                     # 多い組と違う組の文字が入る割合（どの場所でも5%）
BLOCK = 2000                   # 1まとまりの語の数（答えの一覧＝1つ目のまとまり）
N_BLOCKS = 5                   # 試してよい語＝5まとまり＝10,000語
N_FAMILY = 20                  # 1まとまりの中の「1文字だけ違う8語の組」の数
FAMILY_SIZE = 8
LIMIT = 6                      # 回数の上限
LETTERS = "ABCDEFGHIJKLMNOPQRST"

FIELD_EXPECTED = {
    "words": 10000,
    "first5": ["RCFBT", "SEFCH", "FBIBQ", "IEFEF", "HDQDO"],
    "last": "GALES",
    "letters_sum": 334458,
    "family_words": 160,
    "repeat_words": 886,
    "clue_0_on_1": 45,
    "clue_sum": 171676074,
    "best_first": "HAFBG",
    "best_no": 689,
    "best_left": 42.976,
    "best_max": 148,
    "all_left_mean": 153.7719,
    "letter_first": "GBFAC",
    "letter_no": 9,
    "letter_left": 49.001,
    "best_counts": [0, 1, 150, 890, 725, 173, 32, 17, 9, 3],
    "best_total": 7146,
    "best_mean": 3.573,
    "best_over6": 29,
    "letter_mean": 3.62,
}   # field_check() の値（企画の詳しい決まりの「共通の場の確かめの値」）


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---- 言葉の一覧 ----
def letter_p(mix=MIX):
    """場所ごとの文字の出る割合（1行目＝奇数番目の場所、2行目＝偶数番目の場所）。
    A〜E は組の中の k 番目が 1÷(k＋1)、F〜T は 1÷(k＋3) に比例。偶数番目は A〜E が95%、奇数番目は F〜T が95%"""
    a = 1.0 / (np.arange(1, N_FIRST + 1) + 1); a /= a.sum()
    b = 1.0 / (np.arange(1, N_LETTERS - N_FIRST + 1) + 3); b /= b.sum()
    return np.stack([np.concatenate([a * q, b * (1 - q)]) for q in (mix, 1 - mix)])


def make_field(seed=FIELD_SEED, length=5, n_blocks=N_BLOCKS, mix=MIX, block=BLOCK, n_family=N_FAMILY):
    """場：words（語の数×字数 の文字の番号）、family（組の番号。組でない語は−1）。
    1まとまりごとに、①8語の組を n_family 個（もとの語・変える場所・入れる8文字の順に引く。前に出た語があれば引き直す）、
    ②残りの語を4,000語ずつ引いて、まだない語を順に足す、③まとまりの中の順を混ぜる、の順に乱数を引く。
    語は 0〜1の一様乱数（語の数×字数）を、場所ごとの累積の割合に当てて文字にする"""
    rng = np.random.default_rng(seed)
    p = letter_p(mix)
    cum = [p[k % 2].cumsum() for k in range(length)]
    base = N_LETTERS ** np.arange(length)[::-1]

    def draw(n):
        u = rng.random((n, length))
        return np.stack([np.minimum(np.searchsorted(cum[k], u[:, k], side="right"), N_LETTERS - 1)
                         for k in range(length)], axis=1)

    seen = set(); W = []; FA = []
    for b in range(n_blocks):
        ws = []; fa = []
        f = 0
        while f < n_family:
            w = draw(1)
            pos = int(rng.integers(length))
            ch = rng.permutation(N_LETTERS)[:FAMILY_SIZE]
            g = np.repeat(w, FAMILY_SIZE, axis=0); g[:, pos] = ch
            codes = (g @ base).tolist()
            if any(c in seen for c in codes):
                continue
            seen.update(codes); ws += g.tolist(); fa += [b * n_family + f] * FAMILY_SIZE; f += 1
        while len(ws) < block:
            d = draw(4000)
            for c, w in zip((d @ base).tolist(), d.tolist()):
                if c not in seen:
                    seen.add(c); ws.append(w); fa.append(-1)
                    if len(ws) == block:
                        break
        o = rng.permutation(block)
        W.append(np.array(ws)[o]); FA.append(np.array(fa)[o])
    return {"words": np.concatenate(W).astype(np.uint8), "family": np.concatenate(FA)}


def text(w):
    return "".join(LETTERS[i] for i in w)


def has_repeat(words):
    """同じ文字が2つ以上入る語か"""
    s = np.sort(words, axis=1)
    return (s[:, 1:] == s[:, :-1]).any(axis=1)


# ---- 手がかり ----
def clues(guess, answers):
    """試す語（行）×答え（列）の手がかりの番号。場所ごとに 0＝ない・1＝文字だけ合う・2＝場所も合う を3進の数にする。
    同じ文字が2つある語は、場所の合う分を先に決め、残りを左から、答えに残っている数だけ「文字だけ合う」にする"""
    G = np.asarray(guess); A = np.asarray(answers); L = A.shape[1]
    left0 = np.stack([(A == c).sum(1) for c in range(N_LETTERS)]).astype(np.int8)   # 文字×答え：答えの中の数
    out = np.zeros((len(G), len(A)), dtype=np.uint8 if L <= 5 else np.uint16)
    for i0 in range(0, len(G), 500):
        g = G[i0:i0 + 500]
        hit = np.stack([g[:, k][:, None] == A[:, k][None, :] for k in range(L)])     # 字×語×答え
        r = np.zeros(hit.shape[1:], dtype=out.dtype)
        for k in range(L):
            same = g == g[:, [k]]                                                    # 同じ文字の場所
            left = left0[g[:, k]].copy()
            for j in range(L):
                left -= (hit[j] & same[:, j][:, None])                               # 場所の合った分
                if j < k:
                    left -= ((~hit[j]) & same[:, j][:, None])                        # 左の同じ文字に使った分
            r = r * 3 + np.where(hit[k], 2, (left > 0).astype(out.dtype)).astype(out.dtype)
        out[i0:i0 + 500] = r
    return out


def n_clue(length=5):
    return 3 ** length


def first_split(C, length=5):
    """試す語ごとの、手がかりごとに残る候補の数（語×手がかりの種類）"""
    n = n_clue(length)
    return np.stack([np.bincount(r, minlength=n) for r in C])


def mean_left(split):
    """手がかりのあとに残る候補の数の平均（答えごとの平均。当たったときは1語と数える）"""
    return (split.astype(np.int64) ** 2).sum(1) / split.sum(1)


def letter_score(words, answers):
    """よく出る文字の多さ：その文字の入る答えの数を、語の中の違う文字について足した値"""
    have = np.stack([(answers == c).any(1).sum() for c in range(N_LETTERS)])
    return np.array([have[np.unique(w)].sum() for w in words])


# ---- 試し方 ----
def play_left(C, first, length=5, choose="reduce", score=None, trace=False):
    """基本の試し方：残った候補の中から選ぶ。C は答え×答え の手がかり、first は最初の語の番号。
    choose="reduce"：次の手がかりのあとに残る候補の平均がいちばん少ない語（同じなら番号の小さい語）
    choose="letters"：score（語ごとの点）がいちばん大きい候補（同じなら番号の小さい語）
    返り値：答えごとの、当てるまでの回数（上限なしで当たるまで続けた回数）。trace=True なら回ごとの残りの候補の数も"""
    n = C.shape[1]; K = n_clue(length); win = K - 1
    cnt = np.zeros(n, dtype=np.int64); left = []
    alive = np.arange(n); grp = np.zeros(n, dtype=np.int64); pick = np.array([first]); t = 0
    while len(alive):
        t += 1
        c = C[pick[grp], alive].astype(np.int64)
        done = c == win
        cnt[alive[done]] = t
        _, inv, size = np.unique(grp * K + c, return_inverse=True, return_counts=True)
        if trace:
            z = np.zeros(n, dtype=np.int64); z[alive] = size[inv]; left.append(z)
        alive, inv = alive[~done], inv[~done]
        if not len(alive):
            break
        o = np.argsort(inv, kind="stable"); alive = alive[o]
        _, grp, size = np.unique(inv[o], return_inverse=True, return_counts=True)
        start = np.concatenate([[0], np.cumsum(size)[:-1]])
        if choose == "letters":
            s = -score[alive].astype(np.float64)
        else:
            m = size[grp]                                      # 語ごとに、同じ組の候補の全部と組にする
            row = np.repeat(np.arange(len(alive)), m)
            col = np.arange(len(row)) - np.repeat(np.cumsum(m) - m, m) + np.repeat(start[grp], m)
            k = np.bincount(row * K + C[alive[row], alive[col]], minlength=len(alive) * K).reshape(-1, K)
            s = (k * k).sum(1).astype(np.float64)
        o = np.lexsort((alive, s, grp))
        pick = alive[o[start]]
    return (cnt, left) if trace else cnt


def play_any(CA, first, length=5):
    """答えになり得ない語も試してよい試し方。CA は試してよい語×答え の手がかり（先頭の語が答えの一覧と同じ順）。
    残りの平均がいちばん少ない語、同じなら候補の語、それも同じなら番号の小さい語"""
    n = CA.shape[1]; K = n_clue(length); win = K - 1
    cnt = np.zeros(n, dtype=np.int64)
    stack = [(np.arange(n), first, 1)]
    while stack:
        S, g, t = stack.pop()
        c = CA[g, S]
        cnt[S[c == win]] = t
        for v in np.unique(c):
            if v == win:
                continue
            T = S[c == v]; m = len(T)
            if m <= 2:
                nxt = T[0]
            else:
                q = _sumsq(CA[np.ix_(T, T)], K)
                nxt = T[int(np.argmin(q))]
                if q.min() > m:                                # 候補の語で全部を分けられないときだけ全部の語を見る
                    a = _sumsq(CA[:, T], K)
                    if a.min() < q.min():
                        nxt = int(np.argmin(a))
            stack.append((T, nxt, t + 1))
    return cnt


def _sumsq(M, K):
    """行ごとの、同じ手がかりになる答えの数の2乗の合計"""
    M = np.sort(M, axis=1); r, m = M.shape
    new = np.ones((r, m), dtype=bool); new[:, 1:] = M[:, 1:] != M[:, :-1]
    at = np.flatnonzero(new.ravel()); size = np.diff(np.append(at, r * m)).astype(np.int64)
    return np.bincount(at // m, weights=size * size, minlength=r)


def best_total(C, first=None, length=5):
    """残った候補から選ぶ決まりの中で、全部の答えの回数の合計がいちばん少なくなる試し方の合計（全部の試し方を、
    見込みのない枝を捨てながら調べる）。C は答え×答え。返り値：(合計, 調べた状態の数)。小さい一覧（200語ほど）で使う"""
    K = n_clue(length); win = K - 1; memo = {}

    def low(M):
        """語ごとの下限：n＋Σ(2×組の大きさ−1)＝3n−2−（当たり以外の手がかりの種類の数）"""
        S = np.sort(M, axis=1)
        return 3 * len(M) - 2 - ((S[:, 1:] != S[:, :-1]).sum(1))

    def solve(S):
        n = len(S)
        if n <= 2:
            return 2 * n - 1
        key = S.tobytes()
        if key in memo:
            return memo[key]
        M = C[np.ix_(S, S)]; lo = low(M); best = 10 ** 9
        for i in np.argsort(lo, kind="stable"):
            if lo[i] >= best:
                break
            tot = n; rest = int(lo[i]) - n
            c = M[i]
            groups = [S[c == v] for v in np.unique(c) if v != win]
            for T in sorted(groups, key=len, reverse=True):
                m = len(T); rest -= 2 * m - 1; tot += solve(T)
                if tot + rest >= best:
                    break
            else:
                best = tot
        memo[key] = best
        return best

    n = C.shape[0]
    if first is None:
        return solve(np.arange(n)), len(memo)
    c = C[first]
    return n + sum(solve(np.flatnonzero(c == v)) for v in np.unique(c) if v != win), len(memo)


def field_check():
    """共通の場の確かめの値"""
    F = make_field(); W = F["words"]; A = W[:BLOCK]; fam = F["family"][:BLOCK] >= 0
    C = clues(A, A); sp = first_split(C); ml = mean_left(sp); sc = letter_score(A, A)
    b, q = int(ml.argmin()), int(sc.argmax()); c = play_left(C, b); rep = has_repeat(A)
    return {
        "words": len(W), "first5": [text(w) for w in W[:5]], "last": text(W[-1]), "letters_sum": int(W.astype(int).sum()),
        "family_words": int(fam.sum()), "repeat_words": int(rep.sum()), "clue_0_on_1": int(C[0, 1]), "clue_sum": int(C.astype(np.int64).sum()),
        "best_first": text(A[b]), "best_no": b, "best_left": round_half_up(ml[b], 4), "best_max": int(sp[b].max()),
        "all_left_mean": round_half_up(ml.mean(), 4), "letter_first": text(A[q]), "letter_no": q, "letter_left": round_half_up(ml[q], 4),
        "best_counts": np.bincount(c).tolist(), "best_total": int(c.sum()), "best_mean": round_half_up(c.mean(), 4),
        "best_over6": int((c > LIMIT).sum()), "letter_mean": round_half_up(play_left(C, q).mean(), 4),
    }


if __name__ == "__main__":
    import json, time
    t0 = time.time(); u0 = time.process_time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2), "cpu", round(time.process_time() - u0, 2))
