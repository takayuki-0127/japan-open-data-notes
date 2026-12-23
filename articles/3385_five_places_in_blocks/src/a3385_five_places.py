"""3385 5つの場所の4場面ずつを続けて撮る決まりを足すと、待つ回の合計は何倍に増えるのか？（撮影の順番）

共通の場（場の種3381）の出番の表1,000通り。20場面を話の順と関係なく4場面ずつ5つの場所に分け、
同じ場所の4場面を続けて撮る決まりの中で、待つ回の合計を入れかえで少なくする。決まりなしの「入れかえで決めた順」と比べる。
"""
import json
from itertools import permutations
import numpy as np
from common import *

NO = 3385
SRC = "出典：作成者が置いた架空のデータ（記事3385。場の乱数の種 3381）"
CHECK = 300                              # 場所の分け方を変える確かめに使う表の数
NAMES = "ABCDEFGH"
REMAKE = range(338101, 338106)           # 出番の表を作り直す種（5通り）


def rng(*s):
    return np.random.default_rng([NO, *s])


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"


def span(rows, key):
    v = [r[key][0] if isinstance(r[key], (list, tuple)) else r[key] for r in rows]; return [min(v), max(v)]


def table_panel(ax, m, order, title, width=None, block=0):
    """1つの出番の表を、撮る順に並べて描く。黒＝出番、水色＝待つ回、白＝最初の出番より前と最後の出番より後。
    block を渡すと、その場面数ごとにすき間を空ける"""
    x = m[order]; w = waiting(x[:, None])[:, 0]; wd = np.ones(len(x)) if width is None else width[order]; left = np.r_[0, np.cumsum(wd)[:-1]]
    if block:
        left = left + .4 * (np.arange(len(x)) // block)
    for i in range(len(x)):
        for p in range(PEOPLE):
            c = INK if x[i] >> p & 1 else LIGHT if w[i] >> p & 1 else "white"
            ax.add_patch(plt.Rectangle((left[i], p), wd[i], 1, fc=c, ec=GRAY, lw=.6))
    ax.set_xlim(-.03, left[-1] + wd[-1] + .03); ax.set_ylim(PEOPLE + .03, -.03); ax.set_yticks(np.arange(PEOPLE) + .5); ax.set_yticklabels(list(NAMES))
    ax.set_xticks(left + wd / 2); ax.set_xticklabels([int(s) + 1 for s in order], fontsize=8.5); ax.tick_params(length=0); ax.set_title(title, fontsize=11.5, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    return left, wd


def table_key(fig, y=.0):
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=INK, label="出番"), plt.Rectangle((0, 0), 1, 1, fc=LIGHT, ec=GRAY, label="待つ回"), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, label="最初の出番より前・最後の出番より後")],
               loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, y))


def start():
    got = rounded(field_check()); ok = got == FIELD_EXPECTED; print("共通の場の確かめ", ok, flush=True)
    M = make_field(); P, w = base_orders(M)
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}, M, P, w


def write(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def places(kind, T, L, g):
    """場所の番号［場面×表］。any＝話の順と関係なく分ける、near＝話の順で続く L 場面が同じ場所"""
    b = np.repeat(np.arange(SCENES // L), L)
    return np.tile(b[:, None], (1, T)) if kind == "near" else b[np.argsort(g.random((SCENES, T)), 0)]


def place_search(M, G, g, L=4, tries=TRIES, starts=STARTS):
    """場所の番号 G が同じ L 場面ずつを続けて撮る。場所の中の2場面か、場所どうしの順のどちらかを半々で入れかえ、待つ回が増えなければ残す"""
    n, T = M.shape; R = T * starts; c = np.arange(R); B = n // L
    head = np.argsort(G, 0, kind="stable"); inner = np.argsort(g.random((B, L, R)), 1); o = np.argsort(g.random((B, R)), 0)
    H = np.take_along_axis(np.tile(head, (1, starts)).reshape(B, L, R), inner, 1); P = np.take_along_axis(H, o[:, None, :].repeat(L, 1), 0).reshape(n, R)
    X = take(np.tile(M, (1, starts)), P); now = total_wait(X); q = np.arange(L)[:, None]
    for _ in range(tries):
        a = g.integers(0, B, R); b = (a + g.integers(1, B, R)) % B; u = g.integers(0, L, R); v = (u + g.integers(1, L, R)) % L
        inn = g.random(R) < .5
        I = np.where(inn, a * L + u, a * L + q); J = np.where(inn, np.where(q == 0, a * L + v, a * L + u), b * L + q)
        for Z in (P, X):
            for x in range(L):
                t = Z[I[x], c]; Z[I[x], c] = Z[J[x], c]; Z[J[x], c] = t
        w = total_wait(X); bad = np.flatnonzero(w > now); now = np.minimum(now, w)
        for Z in (P, X):
            for x in range(L):
                i, j = I[x][bad], J[x][bad]; t = Z[i, bad]; Z[i, bad] = Z[j, bad]; Z[j, bad] = t
    w = now.reshape(starts, T); s = w.argmin(0); t = np.arange(T); return P[:, s * T + t], w[s, t]


def least_in_places(M, G, L=4):
    """確かめ用：場所ごとに続けて撮る順の、待つ回の合計の本当のいちばん小さい値［表］。
    先に撮り終えた場所の組ごとに、次の場所の中の並べ方（L の階乗通り）を全部試す"""
    n, T = M.shape; B = n // L; X = take(M, np.argsort(G, 0, kind="stable")).reshape(B, L, T); U = np.bitwise_or.reduce(X, 1)
    union = lambda S: np.bitwise_or.reduce(np.stack([U[b] for b in range(B) if S >> b & 1] + [np.zeros(T, U.dtype)]), 0)
    full = (1 << B) - 1; best = {0: np.zeros(T, np.int64)}; perms = [list(p) for p in permutations(range(L))]
    for S in range(1, full + 1):
        v = None
        for b in range(B):
            if S >> b & 1:
                before, after = union(S ^ 1 << b), union(full ^ S)
                inside = np.stack([total_wait(np.concatenate([before[None], X[b][p], after[None]])) for p in perms]).min(0)
                z = best[S ^ 1 << b] + inside; v = z if v is None else np.minimum(v, z)
        best[S] = v
    return best[full]


def moves(y):
    """撮る順に並べた場所の番号から、場所の移りの数［表］"""
    return (y[1:] != y[:-1]).sum(0)


def measure(M, P, w, G, z):
    f = random_wait(counts(M)).sum(0); b = np.take_along_axis(G, P, 0)
    r = {"free": mean_band(w), "places": mean_band(z), "times": ratio_band(z, w), "more": mean_band(z - w), "random_formula": float(f.mean()),
         "cut_free_pct": boot_band(lambda x, y: 100 * (1 - y / x), f, w), "cut_places_pct": boot_band(lambda x, y: 100 * (1 - y / x), f, z),
         "moves_free": mean_band(moves(b)), "not_more_pct": 100 * float((z <= w).mean()), "above_story_pct": 100 * float((z > total_wait(M)).mean()), "above_random_pct": 100 * float((z >= f).mean())}
    return r


def main():
    out, M, P, w = start(); G = places("any", TABLES, 4, rng(FIELD_SEED, 0)); Q, z = place_search(M, G, rng(FIELD_SEED, 1)); r = measure(M, P, w, G, z)
    assert (z == total_wait(take(M, Q))).all() and (moves(np.take_along_axis(G, Q, 0)) == 4).all()
    d = z - w; t = z / np.maximum(w, 1)
    r.update({"story": float(total_wait(M).mean()), "more_q10_q50_q90": [int(q_inv(d, q)) for q in (.1, .5, .9)], "more_min_max": [int(d.min()), int(d.max())],
              "times_q10_q50_q90": [float(q_inv(t, q)) for q in (.1, .5, .9)]})
    out["main"] = r; print(r, flush=True)
    ex = least_in_places(M, G); fr = np.array([least_wait(M[:, i]) for i in range(100)])
    out["true_least"] = {"places_tables": TABLES, "places_least": float(ex.mean()), "places_same_pct": 100 * float((ex == z).mean()), "places_worst": int((z - ex).max()),
                         "free_tables": 100, "free_least": float(fr.mean()), "free_swap": float(w[:100].mean()), "free_same_pct": 100 * float((fr == w[:100]).mean()), "free_worst": int((w[:100] - fr).max())}
    print(out["true_least"], flush=True)
    out["remake"] = []
    for s in REMAKE:
        # 作り直しは、場所の並べ方と場所の中の並べ方を全部試す計算で出す（主な場では入れかえと同じ値になることを上で確かめる）
        A = make_field(s); B, v = base_orders(A, s); H = places("any", TABLES, 4, rng(s, 0)); out["remake"].append({"seed": s, **measure(A, B, v, H, least_in_places(A, H))}); print(s, flush=True)
    out["remake_range"] = {k: span(out["remake"], k) for k in ("free", "places", "times", "more")}; print(out["remake_range"], flush=True)
    m, u = M[:, :CHECK], w[:CHECK]; rows = []
    for kind, name in (("any", "話の順と関係なく分ける"), ("near", "話の順で続く場面が同じ場所")):
        for L in (2, 4, 5, 10):
            g2 = places(kind, CHECK, L, rng(FIELD_SEED, 2, L)); y = place_search(m, g2, rng(FIELD_SEED, 3, L), L)[1] if L == 10 else least_in_places(m, g2, L); a, b, c = ratio_band(y, u)
            rows.append({"kind": kind, "how": name, "scenes_in_a_place": L, "places": SCENES // L, "wait": float(y.mean()), "times": a, "low": b, "high": c, "not_more_pct": 100 * float((y <= u).mean())}); print(rows[-1], flush=True)
    y = least_in_places(M, places("near", TABLES, 4, None)); out["near_1000"] = {"wait": mean_band(y), "times": ratio_band(y, w), "gap": mean_band(z - y)}
    out["check_free_300"] = float(u.mean()); out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    wcsv(DATA / "per_table.csv", [{"table": i + 1, "story": int(a), "free": int(b), "places": int(c)} for i, (a, b, c) in enumerate(zip(total_wait(M), w, z))])
    wcsv(DATA / "first_table.csv", [{"scene": s + 1, "people": "".join(NAMES[p] for p in range(8) if M[s, 0] >> p & 1), "place": int(G[s, 0]) + 1, "at_free": int(np.flatnonzero(P[:, 0] == s)[0]) + 1, "at_places": int(np.flatnonzero(Q[:, 0] == s)[0]) + 1} for s in range(20)])
    write(out)

    # ---- 図1：1つ目の表の見本 ----
    fig, axs = plt.subplots(2, 1, figsize=(9.6, 7)); fig.subplots_adjust(hspace=.5, bottom=.13)
    for ax, o, t in ((axs[0], P[:, 0], f"決まりなし：待つ回の合計 {w[0]}回"), (axs[1], Q[:, 0], f"場所ごとに続けて撮る：待つ回の合計 {z[0]}回")):
        left = table_panel(ax, M[:, 0], o, t, block=4 if ax is axs[1] else 0)[0]
        for i, s in enumerate(o):
            ax.text(left[i] + .5, 9.55, "①②③④⑤"[G[s, 0]], ha="center", va="center", fontsize=11)
        ax.text(-.25, 8.55, "場面", ha="right", va="center", fontsize=9); ax.text(-.25, 9.55, "場所", ha="right", va="center", fontsize=9)
    table_key(fig); save(fig, f"a{NO}_first_table.png", SRC + "。1つ目の表。すき間は場所の境")

    # ---- 図2：待つ回の合計 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    v = [("でたらめな順（式）", (r["random_formula"],) * 3, ORANGE, "none"), ("話の順", mean_band(total_wait(M)), GREEN, "none"), ("入れかえで決めた順\n（決まりなし）", r["free"], BLUE, "none"), ("5つの場所ごとに\n続けて撮る", r["places"], LIGHT, INK)]
    for i, (n, b, c, e) in enumerate(v):
        ax.bar(i, b[0], .6, color=c, ec=e, lw=.9); ax.plot([i, i], b[1:], color=INK, lw=1.4); ax.text(i, b[2] + 1.2, f"{lab(b[0])}回", ha="center")
    ax.set_xticks(range(4)); ax.set_xticklabels([n for n, *_ in v]); ax.set_ylim(0, 80); ax.set_ylabel("待つ回の合計（8人分、表の平均）")
    ax.set_title(f"場所ごとに続ける決まりを足すと、この場では{lab(r['times'][0])}倍"); save(fig, f"a{NO}_totals.png", SRC + "。1,000通りの平均。黒い線は平均の幅")

    # ---- 図3：場所の分け方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for j, (k, h) in enumerate((("any", ""), ("near", "////"))):
        for i, q in enumerate([x for x in rows if x["kind"] == k]):
            x = i + (j - .5) * .38; ax.bar(x, q["times"], .36, color=LIGHT, ec=INK, lw=.9, hatch=h, label=q["how"] if i == 0 else None)
            ax.plot([x, x], [q["low"], q["high"]], color=INK, lw=1.4); ax.text(x, q["high"] + .04, lab(q["times"]), ha="center", fontsize=9.5)
    ax.axhline(1, color=INK, ls=":", lw=1.2, label="増えない（1倍）"); ax.set_xticks(range(4)); ax.set_xticklabels([f"{L}場面×{20 // L}か所" for L in (2, 4, 5, 10)]); ax.set_ylim(0, 2.95)
    ax.set_ylabel("決まりなしの待つ回の何倍か"); ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=9.5); ax.set_title("何倍になるかは、場所の分け方で変わる")
    save(fig, f"a{NO}_cases.png", SRC + f"。{CHECK}通りの表で数えた確かめ。黒い線は倍の幅")


if __name__ == "__main__":
    main()
