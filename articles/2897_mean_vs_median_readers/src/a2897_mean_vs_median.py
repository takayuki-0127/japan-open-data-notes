"""2897 場面ごとに読まれた人数の、平均と真ん中の値の違い（分かれ道の物語）"""
import json, time
from common import *

NO = 2897
SRC = f"出典：作成者が置いた架空の物語（記事{NO}、乱数の種 {NO}）"


def band(t, nd=4):
    """（平均, 下, 上）を四捨五入して並べる"""
    return [round_half_up(z, nd) for z in t]


def R(x, nd=4):
    return round_half_up(x, nd)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def table(st, q, u):
    return readers(st, scenes_read(st, choose(u, q)))


def summary(N):
    """回ごとに、場面の平均と真ん中の値を出す"""
    m = np.median(N, axis=1); a = N.mean(1)
    v, c = np.unique(m, return_counts=True)
    o = {"runs": len(N), "scenes": N.shape[1], "mean": R(a.mean()), "median": band(mean_band(m)),
         "median_min_max": [float(m.min()), float(m.max())],
         "ratio": band(ratio_band(a, m)) if m.min() > 0 else None,
         "below_mean_%": band(mean_band(100 * (N < a[:, None]).mean(1)))}
    if len(v) <= 5:
        o["median_values_runs"] = {str(int(x)): int(y) for x, y in zip(v, c)}
    return o


def main():
    t0 = time.time(); out = {"field_check": field()}
    tree, merge = make_story("tree"), make_story("merge")
    big = make_u(NO, 100, 10000); first = big[0].copy(); S = {}
    N = table(tree, .5, big); S["tree_10000_half"] = summary(N)
    for q, name in ((.6, "6to4"), (.8, "8to2")):
        S[f"tree_10000_{name}"] = summary(table(tree, q, big))
    S["merge_10000_half"] = summary(table(merge, .5, big))
    S["merge_10000_8to2"] = summary(table(merge, .8, big)); del big
    L = last_part(tree, N); S["tree_10000_half_last_only"] = summary(L)
    u = make_u(NO, 1000, 1000)
    S["tree_1000_half"] = summary(table(tree, .5, u)); S["tree_1000_8to2"] = summary(table(tree, .8, u))
    u = make_u(NO, 10, 100000); S["tree_100000_half"] = summary(table(tree, .5, u)); del u
    out["settings"] = S

    # 式どおり：k回目のあとの1場面に来る人の見込み（半々）と、その値どおりに分かれたときの平均・真ん中
    lay = []
    for k in range(11):
        s = tree["start"][k]; X = N[:, s:s + tree["sizes"][k]]
        lay.append({"after_choice": k, "scenes": tree["sizes"][k], "expected_readers": 10000 / 2 ** k, "mean": R(X.mean()),
                    "min": int(X.min()), "max": int(X.max()), "share_below_overall_mean_%": R(100 * (X < N.mean()).mean())})
    write_csv(RES / "by_layer.csv", lay)
    even = np.concatenate([np.full(z, 10000 / 2 ** k) for k, z in enumerate(tree["sizes"])])
    out["formula"] = {"mean": R(110000 / 2047), "even_split_median": float(np.median(even)), "even_split_ratio": R(even.mean() / np.median(even)),
                      "last_layer_mean": 10000 / 1024, "last_layer_scenes_share_%": R(100 * 1024 / 2047)}

    # 素朴な作りとの照らし合わせ：1回目を1人ずつ数える
    C = choose(first, .5); d = {}
    for i in range(10000):
        w = "".join(str(int(z)) for z in C[i, :10])
        for k in range(11):
            d[w[:k]] = d.get(w[:k], 0) + 1
    v = [0] * (2047 - len(d)) + sorted(d.values())
    out["naive_check_run1"] = {"same_counts": v == sorted(N[0].tolist()), "median": v[1023], "mean": R(sum(v) / 2047)}
    assert out["naive_check_run1"]["same_counts"]
    with open(RES / "a2897_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(DATA / "runs_median.csv", [{"run": r + 1, "mean": R(N[r].mean()), "median": int(np.median(N[r])), "last_only_median": float(np.median(L[r]))} for r in range(100)])
    write_csv(DATA / "run1_readers.csv", [{"scene": i, "readers": int(x)} for i, x in enumerate(N[0])])

    mean, med = N.mean(), S["tree_10000_half"]["median"][0]
    # 図1：1回目の2,047場面を多い順に並べる
    fig, ax = plt.subplots(figsize=(8, 4.4)); m1 = int(np.median(N[0]))
    ax.plot(np.arange(1, 2048), np.sort(N[0])[::-1], color=BLUE, lw=2)
    ax.axhline(mean, color=ORANGE, lw=1.5); ax.axhline(m1, color=GREEN, lw=1.5)
    ax.text(2040, mean * 1.12, f"平均 {R(mean, 1)}人", color=ORANGE, ha="right", fontsize=10.5)
    ax.text(2040, m1 * 1.12, f"真ん中の値 {m1}人", color=GREEN, ha="right", fontsize=10.5)
    ax.set_yscale("log"); ax.set_yticks([1, 10, 100, 1000, 10000]); ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_xlim(0, 2060); ax.set_xticks([1, 500, 1000, 1500, 2047]); ax.set_xticklabels(["1", "500", "1,000", "1,500", "2,047"])
    ax.set_xlabel("読んだ人の多い順に並べた場面"); ax.set_ylabel("読んだ人（1目盛りごとに10倍）")
    ax.set_title("少しの場面に人が集まり、平均は真ん中の値よりずっと上に出る")
    save(fig, "a2897_sorted_readers.png", SRC + "。分かれたまま、半々、10,000人の1回目")

    # 図2：選ぶ所を進むごとの、場面の数と1場面を読む人
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3)); x = np.arange(11)
    ax[0].bar(x, [r["scenes"] for r in lay], color=LIGHT, width=.7); ax[0].set_ylabel("場面の数"); ax[0].set_ylim(0, 1150); ax[0].set_yticks([0, 250, 500, 750, 1000]); ax[0].set_yticklabels(["0", "250", "500", "750", "1,000"])
    for i, r in enumerate(lay):
        ax[0].text(i, r["scenes"] + 14, f"{r['scenes']:,}", ha="center", fontsize=9)
    ax[0].set_title("場面の数は1回選ぶごとに倍")
    ax[1].plot(x, [r["mean"] for r in lay], "o-", color=BLUE); ax[1].set_yscale("log")
    ax[1].set_yticks([10, 100, 1000, 10000]); ax[1].set_yticklabels(["10", "100", "1,000", "10,000"]); ax[1].set_ylim(6, 16000)
    ax[1].axhline(mean, color=ORANGE, lw=1.3); ax[1].axhline(med, color=GREEN, lw=1.3)
    ax[1].text(0, mean * .72, f"全部の場面の平均 {R(mean, 1)}人", color=ORANGE, fontsize=10, va="center")
    ax[1].text(0, med * .72, f"真ん中の値 {med:.2f}人", color=GREEN, fontsize=10, va="center")
    ax[1].set_ylabel("1場面を読んだ人の平均（1目盛りごとに10倍）"); ax[1].set_title("1場面を読む人は1回選ぶごとに半分")
    for a in ax:
        a.set_xticks(x); a.set_xlabel("何回目に選んだあとの場面か（0は始まり）")
    fig.tight_layout(); save(fig, "a2897_by_layer.png", SRC + "。分かれたまま、半々、10,000人×100回")

    # 図3：置き方ごとの倍率
    rows = [("分かれたまま・半々・10,000人", "tree_10000_half", BLUE), ("分かれたまま・6:4・10,000人", "tree_10000_6to4", LIGHT), ("分かれたまま・8:2・10,000人", "tree_10000_8to2", LIGHT),
            ("分かれたまま・半々・1,000人", "tree_1000_half", LIGHT), ("分かれたまま・半々・10万人", "tree_100000_half", LIGHT),
            ("2回ごとに合流・半々・10,000人", "merge_10000_half", GRAY), ("2回ごとに合流・8:2・10,000人", "merge_10000_8to2", GRAY)]
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); y = np.arange(len(rows))[::-1]
    for yy, (n, k, c) in zip(y, rows):
        m, lo, hi = S[k]["ratio"]; ax.barh(yy, m, color=c, height=.62); ax.plot([lo, hi], [yy, yy], color=INK, lw=1.4)
        ax.text(hi + .3, yy, f"{R(m, 2):.2f}倍", va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 25); ax.axvline(1, color=INK, lw=1, ls=":")
    ax.set_xlabel("読んだ人の平均は、真ん中の値の何倍か（黒い線は95%の幅、点線は1倍）"); ax.set_title("倍率は、偏り・人数・合流の仕方で大きく動く")
    save(fig, "a2897_ratio_by_setting.png", SRC + "。1,000人は1,000回、10,000人は100回、10万人は10回")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
