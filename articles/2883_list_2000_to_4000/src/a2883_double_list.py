"""2883 答えの一覧を2,000語から4,000語にしたときの、当てるまでの回数の平均の増え（言葉当て）"""
import json, time
from common import *

NO = 2883
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"


def r4(x):
    return round_half_up(round(float(x), 10), 4)


def band(x):
    """作り直した一覧の値の平均と95%の幅（平均±1.96×標準偏差÷√一覧の数）、最小・最大"""
    x = np.asarray(x, float); m = x.mean(); h = 1.96 * x.std(ddof=1) / len(x) ** 0.5
    return {"lists": len(x), "mean": r4(m), "low": r4(m - h), "high": r4(m + h), "min": r4(x.min()), "max": r4(x.max()),
            "plus": int((x > 0).sum()), "zero": int((x == 0).sum()), "minus": int((x < 0).sum())}


def setup(A, L=5):
    """手がかりの表、最初の語ごとの残りの平均と組の大きさ、いちばん減らす語、文字の多い語"""
    C = clues(A, A); sp = first_split(C, L); ml = mean_left(sp)
    return C, sp, ml, int(ml.argmin()), int(letter_score(A, A).argmax())


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def plain_clue(g, a):
    """1文字ずつ消していく素朴な作りの手がかり"""
    rest = list(a); out = [0] * len(g)
    for i in range(len(g)):
        if g[i] == a[i]:
            out[i] = 2; rest.remove(g[i])
    for i in range(len(g)):
        if out[i] == 0 and g[i] in rest:
            out[i] = 1; rest.remove(g[i])
    return tuple(out)


def plain_play(words, first, ans):
    """候補を1つずつ絞る素朴な作りの、当てるまでの回数"""
    cand = list(range(len(words))); g = first; t = 0
    while True:
        t += 1
        if g == ans:
            return t
        c = plain_clue(words[g], words[ans])
        cand = [i for i in cand if plain_clue(words[g], words[i]) == c]
        best = None
        for i in cand:
            k = {}
            for j in cand:
                v = plain_clue(words[i], words[j]); k[v] = k.get(v, 0) + 1
            s = sum(v * v for v in k.values())
            if best is None or s < best[0]:
                best = (s, i)
        g = best[1]


def plain_check(A, first, cnt, n=30):
    """番号の等しい間隔の n 語を、素朴な作りの回数と比べる"""
    W = A.tolist(); ids = range(0, len(W), len(W) // n)
    same = [plain_play(W, first, i) == int(cnt[i]) for i in list(ids)[:n]]
    return {"answers": len(same), "same": int(sum(same))}


def field():
    got = field_check()
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dist(c, m):
    return np.bincount(c, minlength=m + 1)[1:m + 1].tolist()


def one(X, fam):
    C, sp, ml, b, _ = setup(X); c = play_left(C, b); n = len(X)
    return c, {"words": n, "first": text(X[b]), "left_mean": r4(ml[b]), "left_share_%": r4(ml[b] / n * 100), "clue_kinds": int((sp[b] > 0).sum()),
               "mean": r4(c.mean()), "total": int(c.sum()), "longest": int(c.max()), "over6": int((c > LIMIT).sum()), "over6_%": r4((c > LIMIT).mean() * 100),
               "family_words": int(fam.sum()), "mean_without_families": r4(c[~fam].mean()), "counts": np.bincount(c)[1:].tolist()}, b


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); W = F["words"]; fam = F["family"] >= 0; S = []; raw = {}
    for n in (2000, 4000, 8000):
        c, r, b = one(W[:n], fam[:n]); raw[n] = c; S.append(r)
        if n == 4000:
            out["plain_check_4000"] = plain_check(W[:n], b, c)
    out["by_size"] = S
    m = {n: raw[n].mean() for n in raw}
    out["main"] = {"gain_2000_to_4000": r4(m[4000] - m[2000]), "gain_4000_to_8000": r4(m[8000] - m[4000]),
                   "over6_gain_points_2000_to_4000": r4(((raw[4000] > LIMIT).mean() - (raw[2000] > LIMIT).mean()) * 100),
                   "gain_without_families": r4(raw[4000][~fam[:4000]].mean() - raw[2000][~fam[:2000]].mean()),
                   "first_2000_words_mean_in_4000": r4(raw[4000][:2000].mean()), "added_2000_words_mean_in_4000": r4(raw[4000][2000:].mean())}
    L = []
    for k in range(20):
        G = make_field(seed=[NO, k], n_blocks=2); X = G["words"]; f = G["family"] >= 0; r = {"list": k}
        for n in (2000, 4000):
            C, _, ml, b, _ = setup(X[:n]); c = play_left(C, b)
            r.update({f"mean_{n}": c.mean(), f"over6_{n}": (c > LIMIT).mean() * 100, f"nofam_{n}": c[~f[:n]].mean(), f"first_{n}": b})
        L.append(r)
    g = lambda k: [z[k + "_4000"] - z[k + "_2000"] for z in L]
    out["lists20"] = {"gain": band(g("mean")), "over6_gain_points": band(g("over6")), "gain_without_families": band(g("nofam")),
                      "same_first": sum(z["first_2000"] == z["first_4000"] for z in L),
                      **{k: band([z[k] for z in L]) for k in ("mean_2000", "mean_4000", "over6_2000", "over6_4000")}}

    with open(RES / "a2883_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    write_csv(RES / "by_size.csv", [{k: v for k, v in r.items() if k != "counts"} for r in S])
    write_csv(DATA / "lists20.csv", [{k: (v if isinstance(v, int) else r4(v)) for k, v in z.items()} for z in L])
    M = max(r["longest"] for r in S)
    write_csv(DATA / "counts.csv", [{"tries": i + 1, **{f"answers_{r['words']}": (r["counts"] + [0] * M)[i] for r in S}} for i in range(M)])

    fig, ax = plt.subplots(figsize=(7.8, 4.4)); x = [0, 1, 2]; y = [r["mean"] for r in S]
    ax.plot(x, [y[0] + i for i in x], ":", color=INK, lw=1.6, label="倍にするたびに1回増える目安")
    ax.plot(x, y, "o-", color=BLUE, lw=2, ms=7, label="数えた平均（残った候補から選ぶ）")
    for i, v in zip(x, y):
        ax.text(i, v - .2, f"{v}回", ha="center", va="top", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['words']:,}語" for r in S]); ax.set_xlim(-.3, 2.3); ax.set_ylim(0, 6.2); ax.set_xlabel("答えの一覧の語の数")
    ax.set_ylabel("当てるまでの回数の平均（回）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("一覧を倍にしても、この場で増えるのは1回の半分より少ない")
    save(fig, "a2883_mean_by_size.png", SRC + "。場の一覧の値")

    fig, ax = plt.subplots(figsize=(8.8, 4.3)); xx = np.arange(1, M + 1)
    for j, (r, col) in enumerate(zip(S, (LIGHT, BLUE, GRAY))):
        z = np.array(r["counts"] + [0] * (M - len(r["counts"]))) / r["words"] * 100
        ax.bar(xx + (j - 1) * .27, z, .26, color=col, label=f"{r['words']:,}語（平均{r['mean']}回）")
    ax.axvline(LIMIT + .5, color=INK, ls=":", lw=1.2); ax.text(LIMIT + .6, 30, "ここから右は\n7回以上", fontsize=9)
    ax.set_xticks(xx); ax.set_xlabel("当てるまでの回数（回）"); ax.set_ylabel("答えの中の割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("語が増えると、3回で当たる答えが減り、5回以上かかる答えが増える")
    save(fig, "a2883_counts.png", SRC + "。残った候補から選ぶ試し方。灰色の8,000語は参考")

    s = out["lists20"]["gain"]; fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(g("mean"), (np.arange(20) * 7 % 11 - 5) / 20, "o", ms=6, color=BLUE, alpha=.6); ax.plot([s["mean"]] * 2, [-.4, .4], color=BLUE, lw=2.5)
    ax.text(s["mean"], .47, f"平均 {s['mean']}回［{s['low']}〜{s['high']}］", ha="center", fontsize=9.5)
    ax.axvline(1, color=INK, ls=":", lw=1.5); ax.text(.985, .1, "1回増える目安", ha="right", fontsize=9)
    ax.set_xlim(0, 1.08); ax.set_ylim(-.6, .75); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("2,000語から4,000語にしたときの、回数の平均の増え（回）"); ax.set_title("作り直した20の一覧でも、増えは0.3回あまり（点1つが一覧1つ）")
    save(fig, "a2883_lists20.png", SRC + "。上下の散らしは見やすさのため", y=-.06)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
