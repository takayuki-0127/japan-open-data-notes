"""2884 4・5・6文字の言葉で、最初の1語のあとに残る割合と、当てる回数の平均（言葉当て）"""
import json, time
from common import *

NO = 2884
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


def one(X, L):
    C, sp, ml, b, _ = setup(X, L); c = play_left(C, b, L)
    near = np.mean([((X[i] != X).sum(1) == 1).sum() for i in range(0, len(X), 10)])
    return c, b, {"left_share_%": ml[b] / len(X) * 100, "mean": c.mean(), "over6_%": (c > LIMIT).mean() * 100,
                  "clue_kinds": int((sp[b] > 0).sum()), "near_words": near, "left_mean": ml[b], "largest": int(sp[b].max()), "longest": int(c.max())}


def main():
    t0 = time.time(); out = {"field_check": field(), "field": {}, "lists20": {}, "plain_check": {}}; rows = []; raw = {}
    for L in (4, 5, 6):
        X = make_field(length=L, n_blocks=1)["words"]; c, b, r = one(X, L); raw[L] = c
        out["field"][L] = {"first": text(X[b]), **{k: (v if isinstance(v, int) else r4(v)) for k, v in r.items()},
                           "over6": int((c > LIMIT).sum()), "clue_kinds_all": 3 ** L, "counts": np.bincount(c)[1:].tolist(),
                           "repeat_share_%": r4(has_repeat(X).mean() * 100)}
        out["plain_check"][L] = plain_check(X, b, c)
        z = [{"length": L, "list": k, **one(make_field(seed=[NO, k], length=L, n_blocks=1)["words"], L)[2]} for k in range(20)]; rows += z
        out["lists20"][L] = {k: band([q[k] for q in z]) for k in ("left_share_%", "mean", "over6_%", "clue_kinds", "near_words", "longest")}
    a = {L: np.array([q["mean"] for q in rows if q["length"] == L]) for L in (4, 5, 6)}
    out["lists20"]["gap_4_minus_5"] = band(a[4] - a[5]); out["lists20"]["gap_5_minus_6"] = band(a[5] - a[6])
    m = {L: raw[L].mean() for L in raw}; out["main"] = {"gap_4_minus_5": r4(m[4] - m[5]), "gap_5_minus_6": r4(m[5] - m[6])}

    with open(RES / "a2884_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    write_csv(RES / "by_length.csv", [{"length": L, **{k: v for k, v in out["field"][L].items() if k != "counts"}} for L in (4, 5, 6)])
    write_csv(DATA / "lists20.csv", [{k: (v if isinstance(v, int) else r4(v)) for k, v in q.items()} for q in rows])
    M = max(raw[L].max() for L in raw)
    write_csv(DATA / "counts.csv", [{"tries": t, **{f"answers_{L}": int((raw[L] == t).sum()) for L in (4, 5, 6)}} for t in range(1, M + 1)])

    def bars(ax, key, unit, title, nd=None):
        v = [out["field"][L][key] for L in (4, 5, 6)]; ax.bar(range(3), v, .55, color=BLUE)
        for i, z in enumerate(v):
            ax.text(i, z + max(v) * .02, f"{z}{unit}", ha="center", fontsize=9.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["4文字", "5文字", "6文字"]); ax.set_ylim(0, max(v) * 1.15); ax.set_title(title, fontsize=11.5)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2)); bars(axes[0], "left_share_%", "%", "最初の1語のあとに残る候補の割合"); bars(axes[1], "mean", "回", "当てるまでの回数の平均")
    axes[0].set_ylabel("2,000語のうちの割合（%）"); axes[1].set_ylabel("回数（回）"); fig.suptitle("どれも2,000語の一覧。短い言葉ほど多く残り、多くかかる", y=1.02); fig.tight_layout()
    save(fig, "a2884_left_and_mean.png", SRC + "。残った候補から選ぶ試し方、場の一覧の値")

    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.2), sharex=True, sharey=True); xx = np.arange(1, M + 1)
    for ax, L in zip(axes, (4, 5, 6)):
        z = np.array([(raw[L] == t).mean() * 100 for t in xx]); ax.bar(xx, z, .7, color=BLUE); ax.axvline(LIMIT + .5, color=INK, ls=":", lw=1.2)
        ax.text(M + .4, 40, f"{L}文字　平均{out['field'][L]['mean']}回\n7回以上 {out['field'][L]['over6']}語（{out['field'][L]['over6_%']}%）", ha="right", fontsize=10)
        ax.set_ylabel("割合（%）")
    axes[2].set_xticks(xx); axes[2].set_xlabel("当てるまでの回数（回）"); axes[0].set_title("4文字では、7回以上かかる答えが長く続く")
    save(fig, "a2884_counts.png", SRC + "。残った候補から選ぶ試し方。点線の右が7回以上", y=.02)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2)); bars(axes[0], "clue_kinds", "種類", "最初の1語で出た手がかりの種類"); bars(axes[1], "near_words", "語", "1語あたりの、1文字だけ違う語の数")
    axes[0].set_ylabel("種類の数"); axes[1].set_ylabel("平均の語の数（語）"); fig.suptitle("短い言葉では、手がかりの種類が減り、似た語も増える（分けていない）", y=1.02); fig.tight_layout()
    save(fig, "a2884_two_reasons.png", SRC + "。場の一覧の値。1文字だけ違う語は10語おきの200語で数えた")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
