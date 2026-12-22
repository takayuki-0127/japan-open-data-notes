"""2881 同じ文字が2つ以上入る答えの割合と、当てる回数の平均の差（言葉当て）"""
import json, time
from common import *

NO = 2881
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


def gap(c, rep):
    return c[rep].mean() - c[~rep].mean()


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); A = F["words"][:BLOCK]; fam = F["family"][:BLOCK] >= 0
    C, sp, ml, b, q = setup(A); rep = has_repeat(A); c = play_left(C, b); d = play_left(C, q)
    out["main"] = {
        "first": text(A[b]), "answers": len(A), "repeat_answers": int(rep.sum()), "distinct_answers": int((~rep).sum()),
        "repeat_share_%": r4(rep.mean() * 100), "mean_repeat": r4(c[rep].mean()), "mean_distinct": r4(c[~rep].mean()),
        "gap": r4(gap(c, rep)), "mean_all": r4(c.mean()), "counts_repeat": dist(c[rep], 9), "counts_distinct": dist(c[~rep], 9),
        "over6_repeat": int((c[rep] > LIMIT).sum()), "over6_distinct": int((c[~rep] > LIMIT).sum()),
        "over6_repeat_%": r4((c[rep] > LIMIT).mean() * 100), "over6_distinct_%": r4((c[~rep] > LIMIT).mean() * 100)}
    out["letter_first"] = {"first": text(A[q]), "mean_repeat": r4(d[rep].mean()), "mean_distinct": r4(d[~rep].mean()), "gap": r4(gap(d, rep))}
    nf = ~fam
    out["without_families"] = {"repeat_answers": int((rep & nf).sum()), "distinct_answers": int((~rep & nf).sum()),
                               "mean_repeat": r4(c[rep & nf].mean()), "mean_distinct": r4(c[~rep & nf].mean()), "gap": r4(gap(c[nf], rep[nf]))}
    most = np.stack([(A == k).sum(1) for k in range(N_LETTERS)]).max(0)
    kinds = np.array([len(set(w)) for w in A.tolist()])
    rows = [{"group": g, "value": int(v), "answers": int((x == v).sum()), "mean": r4(c[x == v].mean())}
            for g, x in (("いちばん多い文字の数", most), ("違う文字の種類の数", kinds)) for v in np.unique(x)]
    out["by_shape"] = rows
    # 場所ごとの文字の割合から出る、全部違う5文字になる割合（一覧の語が重ならない決まりと8語の組は入れない）
    p = letter_p(); ways = {0: 1.0}
    for k in range(5):
        nx = {}
        for s, v in ways.items():
            for l in range(N_LETTERS):
                if not s >> l & 1:
                    nx[s | 1 << l] = nx.get(s | 1 << l, 0.0) + v * p[k % 2][l]
        ways = nx
    out["formula_repeat_share_%"] = r4((1 - sum(ways.values())) * 100)
    out["plain_check"] = plain_check(A, b, c)

    L = []
    for k in range(60):
        G = make_field(seed=[NO, k], n_blocks=1); X = G["words"]; f = G["family"] < 0
        cc, _, _, bb, qq = setup(X); r = has_repeat(X); x = play_left(cc, bb); y = play_left(cc, qq)
        L.append({"list": k, "repeat_share": r.mean() * 100, "gap": gap(x, r), "gap_letter": gap(y, r), "gap_without_families": gap(x[f], r[f]),
                  "first_has_repeat": int(has_repeat(X[[bb]])[0]), "mean_repeat": x[r].mean(), "mean_distinct": x[~r].mean()})
    out["lists60"] = {k: band([z[k] for z in L]) for k in ("repeat_share", "gap", "gap_letter", "gap_without_families", "mean_repeat", "mean_distinct")}
    out["lists60"]["first_has_repeat"] = sum(z["first_has_repeat"] for z in L)

    with open(RES / "a2881_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    write_csv(RES / "by_shape.csv", rows)
    write_csv(DATA / "lists60.csv", [{k: (v if isinstance(v, int) else r4(v)) for k, v in z.items()} for z in L])
    write_csv(DATA / "counts.csv", [{"tries": i + 1, "repeat_answers": u, "distinct_answers": v} for i, (u, v) in
                                    enumerate(zip(out["main"]["counts_repeat"], out["main"]["counts_distinct"]))])

    m = out["main"]
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); x = np.arange(1, 10)
    u = np.array(m["counts_repeat"]) / rep.sum() * 100; v = np.array(m["counts_distinct"]) / (~rep).sum() * 100
    ax.bar(x - .2, v, .4, color=LIGHT, label=f"5文字とも違う答え {(~rep).sum():,}語（平均{m['mean_distinct']}回）")
    ax.bar(x + .2, u, .4, color=BLUE, label=f"同じ文字が2つ以上ある答え {rep.sum():,}語（平均{m['mean_repeat']}回）")
    for xs, z in ((x - .2, v), (x + .2, u)):
        for a, h in zip(xs, z):
            if h > 0:
                ax.text(a, h + .6, f"{round_half_up(h, 1)}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xlabel("当てるまでの回数（回）"); ax.set_ylabel("それぞれの答えの中の割合（%）"); ax.set_ylim(0, max(u.max(), v.max()) * 1.15)
    ax.legend(frameon=False, fontsize=9); ax.set_title("同じ文字のある答えは、この場では回数が多い側に寄る")
    save(fig, "a2881_counts.png", SRC + f"。残った候補から選ぶ試し方、最初の語は {text(A[b])}")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, g, lab in ((axes[0], "違う文字の種類の数", "{}種類"), (axes[1], "いちばん多い文字の数", "{}つ")):
        z = [r for r in rows if r["group"] == g and r["answers"] >= 20]
        if g == "違う文字の種類の数":
            z = z[::-1]
        ax.bar(range(len(z)), [r["mean"] for r in z], .55, color=[LIGHT] + [BLUE] * (len(z) - 1))
        for i, r in enumerate(z):
            ax.text(i, r["mean"] + .05, f"{r['mean']}回", ha="center", fontsize=9)
        ax.set_xticks(range(len(z))); ax.set_xticklabels([lab.format(r["value"]) + f"\n（{r['answers']:,}語）" for r in z]); ax.set_title(f"{g}で分ける", fontsize=11.5)
    axes[0].set_ylabel("当てるまでの回数の平均（回）"); axes[0].set_ylim(0, 4.7)
    fig.suptitle("重なりの多い答えほど、この場では回数の平均が大きい", y=1.02)
    save(fig, "a2881_by_shape.png", SRC + "。20語より少ない組は描いていない。薄い青は5文字とも違う答え")

    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for y, k, col, lab in ((1, "gap", BLUE, "候補をいちばん\n減らす語から"), (0, "gap_letter", ORANGE, "よく出る文字の\n多い語から")):
        s = out["lists60"][k]; z = np.array([w[k] for w in L])
        ax.plot(z, y + (np.arange(60) * 7 % 13 - 6) / 45, "o", ms=4, color=col, alpha=.5)
        ax.plot([s["mean"]] * 2, [y - .24, y + .24], color=col, lw=2.5)
        ax.text(s["mean"], y + .29, f"平均 {s['mean']}回", ha="center", fontsize=9)
    ax.axvline(0, color=INK, ls=":", lw=1.2); ax.set_yticks([1, 0]); ax.set_yticklabels(["候補をいちばん\n減らす語から", "よく出る文字の\n多い語から"])
    ax.set_ylim(-.45, 1.55); ax.set_xlabel("同じ文字のある答え − 5文字とも違う答え（回数の平均の差、回）")
    ax.set_title("作り直した60の一覧の差（点1つが一覧1つ）")
    save(fig, "a2881_lists60.png", SRC + "。点線は差0。上下の散らしは見やすさのため", y=-.04)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
