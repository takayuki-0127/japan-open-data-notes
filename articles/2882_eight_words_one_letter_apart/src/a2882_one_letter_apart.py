"""2882 1文字だけ違う8語の組の答えと、ほかの答えの、6回以内に当てられない割合の比（言葉当て）"""
import json, time
from common import *

NO = 2882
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


def near(X):
    """語ごとの、1文字だけ違う語の数"""
    same = np.zeros((len(X), len(X)), dtype=np.uint8)
    for k in range(X.shape[1]):
        same += X[:, k][:, None] == X[:, k][None, :]
    return (same == X.shape[1] - 1).sum(1)


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); W = F["words"]; A = W[:BLOCK]; g = F["family"][:BLOCK]; fam = g >= 0
    C, sp, ml, b, _ = setup(A); c = play_left(C, b); d = play_any(clues(W, A), b); o6 = c > LIMIT; nr = near(A)
    side = lambda x, m: {"answers": int(m.sum()), "over6": int((x[m] > LIMIT).sum()), "over6_%": r4((x[m] > LIMIT).mean() * 100),
                         "mean": r4(x[m].mean()), "max": int(x[m].max()), "counts": dist(x[m], 9)}
    out["field"] = {"first": text(A[b]), "family": side(c, fam), "other": side(c, ~fam), "ratio": r4(o6[fam].mean() / o6[~fam].mean()),
                    "mean_gap": r4(c[fam].mean() - c[~fam].mean()), "near_mean_family": r4(nr[fam].mean()), "near_mean_other": r4(nr[~fam].mean()),
                    "near_min_family": int(nr[fam].min())}
    out["field_any_word"] = {"family": side(d, fam), "other": side(d, ~fam), "mean_gap": r4(d[fam].mean() - d[~fam].mean())}
    fr = [{"family": k, "mean": r4(c[g == k].mean()), "longest": int(c[g == k].max()), "over6": int(o6[g == k].sum())} for k in range(N_FAMILY)]
    e = g == 0
    out["family0"] = {"words": [text(w) for w in A[e]], "tries": c[e].tolist(), "over6": int(o6[e].sum())}
    out["families_with_over6"] = int(sum(r["over6"] > 0 for r in fr)); out["plain_check"] = plain_check(A, b, c)

    L = []; N = []; far = []
    for k in range(100):
        G = make_field(seed=[NO, k], n_blocks=1); X = G["words"]; f = G["family"] >= 0
        cc, _, _, bb, _ = setup(X); x = play_left(cc, bb); m = near(X)
        L.append({"list": k, "family_over6": int((x[f] > LIMIT).sum()), "other_over6": int((x[~f] > LIMIT).sum()),
                  "family_mean": x[f].mean(), "other_mean": x[~f].mean()})
        N.append(m[~f]); far.append(x[~f])
    a = np.array([z["family_over6"] for z in L]); h = np.array([z["other_over6"] for z in L])
    nf, no = int(fam.sum()), int((~fam).sum()); ratio = a.sum() / (nf * 100) / (h.sum() / (no * 100))
    R = np.random.default_rng(NO).integers(0, 100, (10000, 100)); boot = a[R].sum(1) / nf / (h[R].sum(1) / no)
    out["lists100"] = {
        "family_over6_words": int(a.sum()), "family_words": nf * 100, "other_over6_words": int(h.sum()), "other_words": no * 100,
        "family_over6_%": band(a / nf * 100), "other_over6_%": band(h / no * 100),
        "ratio_of_totals": r4(ratio), "ratio_low": r4(q_inv(boot, .025)), "ratio_high": r4(q_inv(boot, .975)), "resamples": 10000,
        "other_zero_lists": int((h == 0).sum()), "other_over6_count": band(h), "family_over6_count": band(a),
        "one_list_ratio_min": r4((a[h > 0] / nf / (h[h > 0] / no)).min()), "one_list_ratio_max": r4((a[h > 0] / nf / (h[h > 0] / no)).max()),
        "family_mean": band([z["family_mean"] for z in L]), "other_mean": band([z["other_mean"] for z in L]),
        "mean_gap": band([z["family_mean"] - z["other_mean"] for z in L])}
    N = np.concatenate(N); far = np.concatenate(far)
    nb = [{"near_words": lab, "answers": int(s.sum()), "over6": int((far[s] > LIMIT).sum()), "over6_%": r4((far[s] > LIMIT).mean() * 100), "mean": r4(far[s].mean())}
          for lab, s in (("0語", N == 0), ("1語", N == 1), ("2〜3語", (N >= 2) & (N <= 3)), ("4〜6語", (N >= 4) & (N <= 6)), ("7語以上", N >= 7))]
    out["other_by_near_words"] = nb

    with open(RES / "a2882_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    write_csv(RES / "other_by_near_words.csv", nb)
    write_csv(DATA / "families.csv", fr)
    write_csv(DATA / "lists100.csv", [{k: (v if isinstance(v, int) else r4(v)) for k, v in z.items()} for z in L])

    s = out["lists100"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, (k, col) in enumerate((("family_over6_%", BLUE), ("other_over6_%", LIGHT))):
        z = s[k]; ax.bar(i, z["mean"], .5, color=col); ax.plot([i, i], [z["low"], z["high"]], color=INK, lw=1.5)
        ax.text(i, z["high"] + .4, f"{z['mean']}%\n［{z['low']}〜{z['high']}］", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"1文字だけ違う\n8語の組（{nf}語×100）", f"ほかの答え\n（{no:,}語×100）"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 20)
    ax.set_ylabel("6回以内に当てられない答えの割合（%）")
    ax.set_title(f"100の一覧の合計では {round_half_up(ratio, 1)}倍［{round_half_up(s['ratio_low'], 1)}〜{round_half_up(s['ratio_high'], 1)}］")
    save(fig, "a2882_over6_share.png", SRC + "。残った候補から選ぶ試し方。縦の線は一覧の作り直しによる95%の幅")

    fig, ax = plt.subplots(figsize=(8, 4)); n = np.bincount(h)
    ax.bar(range(len(n)), n, .7, color=LIGHT)
    for i, v in enumerate(n):
        if v:
            ax.text(i, v + .4, str(v), ha="center", fontsize=9)
    ax.set_xticks(range(len(n))); ax.set_xlabel(f"1つの一覧で、ほかの答え{no:,}語のうち6回以内に当てられない語の数（語）"); ax.set_ylabel("一覧の数（100のうち）")
    ax.set_ylim(0, n.max() * 1.15); ax.set_title("ほかの答えの外れは1つの一覧に数語しかなく、比が定まらない")
    save(fig, "a2882_other_misses.png", SRC + "。0語の一覧では比が出ない")

    fig, ax = plt.subplots(figsize=(8, 4.2)); u, v = out["field"], out["field_any_word"]
    for j, (z, col, lab) in enumerate(((u, BLUE, "残った候補から選ぶ"), (v, ORANGE, "答えになり得ない語も試してよい"))):
        y = [z["family"]["mean"], z["other"]["mean"]]; x = np.arange(2) + (j - .5) * .36
        ax.bar(x, y, .34, color=col, label=lab)
        for p, q, w in zip(x, y, (z["family"], z["other"])):
            ax.text(p, q + .06, f"{q}回\n（外れ{w['over6']}語）", ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"1文字だけ違う8語の組（{nf}語）", f"ほかの答え（{no:,}語）"]); ax.set_ylim(0, 6.2)
    ax.set_ylabel("当てるまでの回数の平均（回）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("答えになり得ない語も試せると、組の答えの遅れは縮む")
    save(fig, "a2882_two_rules.png", SRC + f"。場の一覧1つの値、最初の語はどちらも {text(A[b])}。外れ＝7回以上かかる答え")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
