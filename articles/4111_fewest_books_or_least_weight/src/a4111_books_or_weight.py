"""冊数がいちばん少ない動かし方と、重さがいちばん少ない動かし方で、動かす重さは何%違うか"""
import csv, json, time
from common import *

NO = 4111
SRC = "作成者が置いた架空の本棚の1段（記事4111）。共通の場の乱数の種 4101、くり返しの種 4111"


def fresh(k=1):
    """場面の乱数。置き方を変えるときも、毎回この始めから引き直す"""
    return np.random.default_rng([NO, k])


def remake(k):
    """場の作り直し（k＝1〜5）"""
    return np.random.default_rng([NO * 100 + k, 1])


def m(x):
    """平均と、±1.96×標準誤差"""
    return {"mean": float(np.mean(x)), "pm": half_width(x)}


def deep(v):
    if isinstance(v, dict): return {str(k): deep(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [deep(x) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v)
    return v


def table(path, names, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(names); w.writerows([deep(list(r)) for r in rows])


def field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}




def keep_tables(z, w):
    """段ごとに、冊数最多で残す選び方の数、その重さの平均・最大・最小、重さ最大で残すときの重さ・冊数・残す本"""
    R, n = z.shape; L = np.ones((R, n), int); C = np.ones((R, n)); S = w.copy(); hi = w.copy(); lo = w.copy(); B = w.copy(); P = np.full((R, n), -1)
    for i in range(n):
        wi = w[:, i]
        for j in range(i):
            up = z[:, j] < z[:, i]
            new = up & (L[:, j] + 1 > L[:, i]); eq = up & (L[:, j] + 1 == L[:, i])
            c, s, h, o = C[:, j], S[:, j] + C[:, j] * wi, hi[:, j] + wi, lo[:, j] + wi
            C[:, i] = np.where(new, c, np.where(eq, C[:, i] + c, C[:, i])); S[:, i] = np.where(new, s, np.where(eq, S[:, i] + s, S[:, i]))
            hi[:, i] = np.where(new, h, np.where(eq, np.maximum(hi[:, i], h), hi[:, i])); lo[:, i] = np.where(new, o, np.where(eq, np.minimum(lo[:, i], o), lo[:, i]))
            L[:, i] = np.where(new, L[:, j] + 1, L[:, i])
            b = up & (B[:, j] + wi > B[:, i]); B[:, i] = np.where(b, B[:, j] + wi, B[:, i]); P[:, i] = np.where(b, j, P[:, i])
    top = L.max(1); at = L == top[:, None]; cnt = (C * at).sum(1)
    kept = np.zeros((R, n), bool); i = B.argmax(1); r = np.arange(R)
    while (i >= 0).any():
        on = i >= 0; kept[r[on], i[on]] = True; i = np.where(on, P[r, np.maximum(i, 0)], -1)
    return {"top": top, "count": cnt, "avg": (S * at).sum(1) / cnt, "heavy": np.where(at, hi, -1).max(1), "light": np.where(at, lo, 1e9).min(1), "best": B.max(1), "kept": kept, "L": L, "C": C}


def by_weight_group(w, share, groups=4):
    """段の中の重い順に4つの組へ分け、動かさない本の割合（%）を組ごとに出す"""
    rank = (-w).argsort(1, kind="stable").argsort(1); size = w.shape[1] // groups
    return [m(np.where(rank // size == g, share, 0).sum(1) / size * 100) for g in range(groups)]


def look(z, w):
    q = keep_tables(z, w); T = w.sum(1); n = z.shape[1]; K = q["kept"].sum(1)
    a, b = T - q["avg"], T - q["best"]; easy, hard = T - q["heavy"], T - q["light"]; k = b.mean() / a.mean()
    pm = 1.96 * np.std((a - b) - (1 - k) * a, ddof=1) / math.sqrt(len(a)) / a.mean() * 100
    r = {"moved_weight_pct_books_rule": m(a / T * 100), "moved_weight_pct_weight_rule": m(b / T * 100), "less_pct": float((1 - k) * 100), "less_pct_pm": float(pm),
         "less_pct_mean_of_shelves": m((1 - b / a) * 100), "less_pct_p10_p90": [float(v) for v in np.percentile((1 - b / a) * 100, [10, 90])],
         "less_pct_vs_lightest_tie": float((1 - b.sum() / easy.sum()) * 100), "less_pct_vs_heaviest_tie": float((1 - b.sum() / hard.sum()) * 100),
         "tie_share_of_gap_pct": float((a - easy).sum() / (a - b).sum() * 100) if (a - b).sum() > 0 else 0.0,
         "books_fewest": m(n - q["top"]), "books_weight_rule": m(n - K), "books_more": m(q["top"] - K),
         "ties_median": float(np.median(q["count"])), "only_one_pct": float((q["count"] == 1).mean() * 100), "same_number_of_books_pct": m((K == q["top"]) * 100)}
    return r, q


def tie_share(z, q):
    """冊数最少の選び方全部のうち、その本を動かさない選び方の割合（本ごと）"""
    n = z.shape[1]; back = keep_tables((n + 1 - z)[:, ::-1], np.ones(z.shape)); L, C = back["L"][:, ::-1], back["C"][:, ::-1]
    return np.where(q["L"] + L - 1 == q["top"][:, None], q["C"] * C / q["count"][:, None], 0)


def try_all(runs=200, books=8):
    """別の作り：8冊の段で、残す本の選び方を全部試して照らす"""
    g = np.random.default_rng([NO, 77]); z = shelves(g, runs, books); w = weights(g, runs, books); q = keep_tables(z, w); bad = 0
    share = tie_share(z, q)
    for r in range(runs):
        ok = []
        for s in range(1, 1 << books):
            i = [j for j in range(books) if s >> j & 1]
            if all(z[r, a] < z[r, b] for a, b in zip(i, i[1:])): ok.append((len(i), w[r, i].sum(), i))
        t = max(a for a, _, _ in ok); v = [x for a, x, _ in ok if a == t]; top = max(ok, key=lambda x: x[1])
        each = np.bincount([j for a, _, i in ok if a == t for j in i], minlength=books) / len(v)
        bad += not (t == q["top"][r] and len(v) == q["count"][r] and abs(np.mean(v) - q["avg"][r]) < 1e-9 and abs(max(v) - q["heavy"][r]) < 1e-9
                    and abs(min(v) - q["light"][r]) < 1e-9 and top[2] == np.flatnonzero(q["kept"][r]).tolist() and np.abs(each - share[r]).max() < 1e-9)
    return {"shelves": runs, "mismatch": int(bad)}


def main():
    out = {"field_check": field()}
    g = fresh(); z = shelves(g, 4000); w = weights(g, 4000); out["main"], q = look(z, w)
    re = []
    for i in range(1, 6):
        g = remake(i); y = shelves(g, 4000); re.append(look(y, weights(g, 4000))[0])
    keys = ("less_pct", "less_pct_vs_lightest_tie", "less_pct_vs_heaviest_tie"); out["remake"] = {k: [r[k] for r in re] for k in keys} | {"books_more": [r["books_more"]["mean"] for r in re]}
    out["remake_min_max"] = {k: [min(v), max(v)] for k, v in out["remake"].items()}
    g = fresh(11); y = shelves(g, 40000); out["more_runs_40000"] = look(y, weights(g, 40000))[0]
    out["kept_by_weight_group_pct"] = {"weight_rule": by_weight_group(w, q["kept"]), "books_rule": by_weight_group(w, tie_share(z, q))}
    rank = (-w).argsort(1, kind="stable").argsort(1); out["heaviest_book_kept_pct"] = {"weight_rule": m((q["kept"] & (rank == 0)).sum(1) * 100), "books_rule": m(np.where(rank == 0, tie_share(z, q), 0).sum(1) * 100)}
    # 重さの置き方
    V = {}
    for sd in (0.1, 0.3, 0.8, 1.2):
        g = fresh(); y = shelves(g, 2000); V[f"重さのばらつき{sd}"] = look(y, weights(g, 2000, spread=sd))[0]
    g = fresh(); y = shelves(g, 2000); V["2割の本だけ4倍重い"] = look(y, np.where(g.random((2000, BOOKS)) < 0.2, 4.0, 1.0))[0]
    g = fresh(); y = shelves(g, 2000); v = np.sort(np.exp(0.5 * g.standard_normal((2000, BOOKS))), 1); V["番号の大きい本ほど重い"] = look(y, v[np.arange(2000)[:, None], y - 1])[0]
    for n in (20, 80):
        g = fresh(); y = shelves(g, 1000, n); V[f"{n}冊の段"] = look(y, weights(g, 1000, n))[0]
    g = fresh(); y = take_and_scatter(g, 2000); V["10冊だけ戻した段"] = look(y, weights(g, 2000))[0]
    out["variants"] = V; out["try_all_8_books"] = try_all()
    g = fresh(); wide = {sd: weights(np.random.default_rng([NO, 13]), 2000, spread=sd) for sd in (0.1, 0.3, 0.5, 0.8, 1.2)}
    out["heaviest_over_lightest_median"] = {sd: float(np.median(x.max(1) / x.min(1))) for sd, x in wide.items()}
    names = {"主な場（ばらつき0.5）": out["main"]} | V
    table(RES / "variants.csv", ["case", "less_pct", "less_pct_pm", "less_pct_vs_lightest_tie", "less_pct_vs_heaviest_tie", "tie_share_of_gap_pct", "books_fewest", "books_weight_rule", "same_number_of_books_pct"],
          [[c, r["less_pct"], r["less_pct_pm"], r["less_pct_vs_lightest_tie"], r["less_pct_vs_heaviest_tie"], r["tie_share_of_gap_pct"], r["books_fewest"]["mean"], r["books_weight_rule"]["mean"], r["same_number_of_books_pct"]["mean"]] for c, r in names.items()])
    lab = ["重い10冊", "2番目の10冊", "3番目の10冊", "軽い10冊"]; G = out["kept_by_weight_group_pct"]
    table(RES / "kept_by_weight_group.csv", ["group", "weight_rule_pct", "weight_rule_pm", "books_rule_pct", "books_rule_pm"], [[lab[i], G["weight_rule"][i]["mean"], G["weight_rule"][i]["pm"], G["books_rule"][i]["mean"], G["books_rule"][i]["pm"]] for i in range(4)])

    # 図1：ばらつきごとの差
    sd = [0.1, 0.3, 0.5, 0.8, 1.2]; r = [out["main"] if s == 0.5 else V[f"重さのばらつき{s}"] for s in sd]; fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = np.arange(5)
    ax.bar(x - 0.2, [a["less_pct"] for a in r], 0.38, color=ORANGE, label="冊数最少の選び方の平均と比べる"); ax.bar(x + 0.2, [a["less_pct_vs_lightest_tie"] for a in r], 0.38, color=ORANGE, alpha=0.45, label="冊数最少の中でいちばん軽い選び方と比べる")
    for i, a in enumerate(r):
        ax.text(i - 0.2, a["less_pct"] + 0.4, f"{round_half_up(a['less_pct'], 1)}%", ha="center", fontsize=9.5); ax.text(i + 0.2, a["less_pct_vs_lightest_tie"] + 0.4, f"{round_half_up(a['less_pct_vs_lightest_tie'], 1)}%" if a["less_pct_vs_lightest_tie"] >= 0.05 else "ほぼ0%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{s}" + ("\n（主な場）" if s == 0.5 else "") for s in sd]); ax.set_ylim(0, 27); ax.set_xlabel("重さのばらつき（対数で見た標準偏差）"); ax.set_ylabel("重さ最少の方が少ない割合（%）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title("動かす重さの差は、重さのばらつきで1%足らずから2割あまりまで動く"); save(fig, "a4111_by_spread.png", SRC, y=-0.07)
    # 図2：1段の例
    T = w.sum(1); a = T - q["avg"]; b = T - q["best"]; share = 1 - b / a
    i = next(j for j in range(len(a)) if q["count"][j] == 1 and 0.045 < share[j] < 0.06 and q["kept"][j].sum() == q["top"][j] - 1 and abs(a[j] / T[j] - 0.752) < 0.03)
    row = z[i].tolist(); P = [-1] * BOOKS; L = [1] * BOOKS
    for j in range(BOOKS):
        for k in range(j):
            if row[k] < row[j] and L[k] + 1 > L[j]: L[j] = L[k] + 1; P[j] = k
    s = np.zeros(BOOKS, bool); j = L.index(max(L))
    while j >= 0: s[j] = True; j = P[j]
    out["example"] = {"shelf": i + 1, "books": [int(BOOKS - s.sum()), int(BOOKS - q["kept"][i].sum())], "moved_weight": [float(a[i]), float(b[i])], "less_pct": float(share[i] * 100)}
    table(DATA / "one_shelf.csv", ["place_from_left", "number", "weight", "stays_fewest_books", "stays_least_weight"], [[j + 1, row[j], w[i, j], int(s[j]), int(q["kept"][i, j])] for j in range(BOOKS)])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True)
    for ax, on, c, t, v in ((axes[0], s, ORANGE, "冊数最少", a[i]), (axes[1], q["kept"][i], GREEN, "重さ最少", b[i])):
        ax.bar(range(BOOKS), w[i], 0.82, color=[c if o else LIGHT for o in on])
        for j in range(BOOKS): ax.text(j, w[i, j] + 0.04, row[j], ha="center", fontsize=7.5, color=INK if on[j] else GRAY)
        ax.set_ylabel("重さ（比）"); ax.set_ylim(0, w[i].max() * 1.15); ax.set_xlim(-0.7, 39.7); ax.set_xticks([]); ax.set_title(f"{t}：{int(BOOKS - on.sum())}冊・重さ{round_half_up(v, 2):.2f}を動かす（濃い色＝動かさない本）", fontsize=11, loc="left")
    axes[1].set_xlabel("左から右へ並んだ40冊（棒の上は番号）"); fig.suptitle("1冊多く動かしても、重さの合計は少なくなる段", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a4111_one_shelf.png", SRC + f"。差が5%前後で、冊数最少の選び方が1通り、重さ最少は1冊多い最初の段（{i + 1}段目）を選んだ")
    # 図3：重い順の組
    fig, ax = plt.subplots(figsize=(8, 4.3)); x = np.arange(4)
    for o, k, c, t in ((-0.2, "books_rule", ORANGE, "冊数最少（選び方の平均）"), (0.2, "weight_rule", GREEN, "重さ最少")):
        v = [e["mean"] for e in G[k]]; ax.bar(x + o, v, 0.38, color=c, label=t)
        for p, h in zip(x + o, v): ax.text(p, h + 0.7, f"{round_half_up(h, 1)}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 48); ax.set_ylabel("動かさない本の割合（%）"); ax.legend(frameon=False, fontsize=10); ax.set_title("重さ最少の動かし方は、重い本を多く残す（主な場）"); save(fig, "a4111_kept_by_weight.png", SRC)
    return out


if __name__ == "__main__":
    t0 = time.process_time(); out = main()
    (RES / f"a{NO}_main.json").write_text(json.dumps(deep(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("場の確かめ", out["field_check"]["all_equal"], "CPU秒", round(time.process_time() - t0, 1))
