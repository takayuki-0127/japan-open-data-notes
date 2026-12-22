"""2898 たどり着いた人の割合で好まれ方を読むときの読み違え（分かれ道の物語）"""
import json, time
from common import *

NO = 2898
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


# 大事な所（3・6・9回目）だけ分かれる物語。最後の場面は、手前の大事な所3つで決まる8つの所×最後の2通り＝16
def play(u, q, r):
    """人数［回×8つの所×2通り］。手前の選ぶ所はよく選ばれる道が q、最後の選ぶ所は所ごとの r で0を選ぶ"""
    C = choose(u, q); P = (C[..., 2] * 4 + C[..., 5] * 2 + C[..., 8]).astype(np.int64)
    last = (u[..., 9] >= np.take_along_axis(r, P, 1)).astype(np.int64)
    off = np.arange(len(P))[:, None] * 16
    return np.bincount((P * 2 + last + off).ravel(), minlength=16 * len(P)).reshape(-1, 8, 2)


def reversed_share(X, T):
    """16場面から2つを選ぶ120組のうち、本当の好まれ方と順が逆になる組の割合（％、回ごと。本当が同じ値の組は分母から除く）"""
    i, j = np.triu_indices(16, 1); s = np.sign(T[:, i] - T[:, j])
    return 100 * ((np.sign(X[:, i] - X[:, j]) != s) & (s != 0)).sum(1) / np.maximum((s != 0).sum(1), 1)


def summary(u, q, r):
    N = play(u, q, r); people = u.shape[1]; true = np.stack([r, 1 - r], 2)
    assert N.sum(2).min() > 0
    arrive = N / people * 8; own = N / N.sum(2, keepdims=True)
    e1, e2 = 100 * np.abs(arrive - true).mean((1, 2)), 100 * np.abs(own - true).mean((1, 2))
    share = 100 * N.sum(2) / people; T, A, W = (z.reshape(len(N), 16) for z in (true, arrive, own))
    o = {"runs": len(N), "people": people, "miss_arrival_points": band(mean_band(e1)), "miss_own_points": band(mean_band(e2)), "difference": band(mean_band(e1 - e2)),
         "place_share_%": [R(z) for z in share.mean(0)], "min_people_at_a_place": int(N.sum(2).min()),
         "signed_miss_by_place": [band(mean_band(100 * (arrive - true)[:, k].mean(1))) for k in range(8)],
         "ratio_first_last_place": band(ratio_band(share[:, 0], share[:, 7]))}
    if np.ptp(r) > 0:
        o["reversed_pairs_arrival_%"], o["reversed_pairs_own_%"] = (band(mean_band(reversed_share(X, T))) for X in (A, W))
    return o, (N, true, arrive, own, e1, e2)


def formula(q):
    """（式）8つの所に来る割合×8と、読み違え。1つの所の2場面で本当の好まれ方の和は1なので、r によらない"""
    a = [8 * q ** (3 - b) * (1 - q) ** b for b in (0, 1, 1, 2, 1, 2, 2, 3)]
    return {"arrive_x8": [R(z) for z in a], "signed_miss_by_place": [R(50 * (z - 1)) for z in a], "miss_points": R(50 * sum(abs(z - 1) for z in a) / 8)}


def main():
    t0 = time.time(); out = {"field_check": field()}
    u = make_u(NO); r = np.random.default_rng([NO, 2]).uniform(.3, .7, (RUNS, 8)); S = {}
    S["6to4"], (N, true, arrive, own, e1, e2) = summary(u, .6, r)
    S["half"] = summary(u, .5, r)[0]; S["8to2"] = summary(u, .8, r)[0]; S["6to4_equal_liking"] = summary(u, .6, np.full((RUNS, 8), .5))[0]
    big = make_u(NO, 100, 10000); S["6to4_10000"] = summary(big, .6, r[:100])[0]; del big
    out["settings"] = S
    out["formula"] = {"half": formula(.5), "6to4": formula(.6), "8to2": formula(.8), "ratio_first_last_3_choices": R(1.5 ** 3), "ratio_first_last_9_choices": R(1.5 ** 9)}

    # 素朴な作りとの照らし合わせ：1回目を1人ずつ数える
    d = [[0, 0] for _ in range(8)]
    for i in range(PEOPLE):
        w = [0 if u[0, i, j] < .6 else 1 for j in (2, 5, 8)]; p = w[0] * 4 + w[1] * 2 + w[2]
        d[p][0 if u[0, i, 9] < r[0, p] else 1] += 1
    m1 = sum(abs(d[p][o] / 1000 * 8 - (r[0, p] if o == 0 else 1 - r[0, p])) for p in range(8) for o in (0, 1)) / 16 * 100
    out["naive_check_run1"] = {"same_counts": d == N[0].tolist(), "miss_arrival_points": R(m1), "same_miss": bool(abs(m1 - e1[0]) < 1e-9)}
    assert out["naive_check_run1"]["same_counts"] and out["naive_check_run1"]["same_miss"]
    many = [3 - bin(p).count("1") for p in range(8)]      # よく選ばれる道を通った回数
    ex = [{"place": p + 1, "popular_choices": many[p], "option": o + 1, "true_%": R(100 * true[0, p, o], 1), "people_at_place": int(N[0, p].sum()), "people": int(N[0, p, o]),
           "read_from_arrival_%": R(100 * arrive[0, p, o], 1), "read_from_own_%": R(100 * own[0, p, o], 1)} for p in range(8) for o in (0, 1)]
    with open(RES / "a2898_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "run1_example.csv", ex)
    write_csv(DATA / "runs_miss.csv", [{"run": k + 1, "miss_arrival_points": R(e1[k]), "miss_own_points": R(e2[k])} for k in range(RUNS)])

    # 図1：8つの所ごとの読み違え（向き付き）。よく選ばれる道の数の多い順
    order = [0, 1, 2, 4, 3, 5, 6, 7]
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); v = [S["6to4"]["signed_miss_by_place"][k] for k in order]
    ax.bar(range(8), [z[0] for z in v], color=[ORANGE if z[0] > 0 else BLUE for z in v], width=.65)
    ax.plot(range(8), [out["formula"]["6to4"]["signed_miss_by_place"][k] for k in order], "D", color=INK, ms=5, label="式どおりの値")
    for i, z in enumerate(v):
        ax.text(i, z[0] + (2 if z[0] > 0 else -2), f"{R(z[0], 1):+.1f}".replace("-", "−"), ha="center", va="bottom" if z[0] > 0 else "top", fontsize=10)
    ax.axhline(0, color=INK, lw=.9); ax.set_ylim(-34, 46); ax.set_xticks(range(8)); ax.set_xticklabels([f"{many[k]}回" for k in order])
    ax.set_xlabel("手前の大事な所3つのうち、よく選ばれる道を通った回数（8つの所）"); ax.set_ylabel("読んだ値−本当の好まれ方（ポイント）")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("人の集まる道の先は好まれて見え、外れた先は好まれずに見える")
    save(fig, "a2898_by_place.png", SRC + "。手前は6:4、1,000人×1,000回の平均")

    # 図2：割る数の違い
    keys = [("手前が半々\n1,000人", "half"), ("手前が6:4\n1,000人（主）", "6to4"), ("手前が8:2\n1,000人", "8to2"), ("手前が6:4\n10,000人", "6to4_10000")]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for i, (_, k) in enumerate(keys):
        for dx, m, c in ((-.2, "miss_arrival_points", ORANGE), (.2, "miss_own_points", BLUE)):
            a, lo, hi = S[k][m]; ax.bar(i + dx, a, .38, color=c, label=None if i else ("たどり着いた割合×8で読む" if dx < 0 else "直前の所に来た人で割って読む"))
            ax.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.4); ax.text(i + dx, hi + .7, f"{R(a, 1):.1f}", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels([k[0] for k in keys]); ax.set_ylim(0, 47); ax.set_ylabel("読み違えの平均（ポイント）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("人を増やしても、手前の偏りの分の読み違えは残る")
    save(fig, "a2898_two_denominators.png", SRC + "。1,000人は1,000回、10,000人は100回。黒い線は95%の幅")

    # 図3：本当の好まれ方と読んだ値（1〜30回目）
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True); x = 100 * true[:30]; col = {0: ORANGE, 7: BLUE}
    for a, z, t in ((ax[0], 100 * arrive[:30], "たどり着いた割合×8で読む"), (ax[1], 100 * own[:30], "直前の所に来た人で割って読む")):
        a.plot([28, 72], [28, 72], color=INK, lw=1)
        for p in [1, 2, 3, 4, 5, 6, 0, 7]:
            a.scatter(x[:, p].ravel(), z[:, p].ravel(), s=11, color=col.get(p, "#d3d2cc"), zorder=3 if p in col else 2,
                      label={0: "3回ともよく選ばれる道の先", 7: "3回とも選ばれにくい道の先", 1: "そのほかの6つの所"}.get(p))
        a.set_title(t, fontsize=12); a.set_xlabel("本当の好まれ方（%）"); a.set_xlim(28, 72)
    ax[0].set_ylabel("読んだ値（%）"); ax[0].set_ylim(0, 165); h, l = ax[0].get_legend_handles_labels(); ax[1].legend(h, l, frameon=False, loc="upper left", fontsize=9.5)
    fig.tight_layout(); save(fig, "a2898_true_vs_read.png", SRC + "。手前は6:4、1,000人の1〜30回目。点が斜めの線に重なれば読み違えなし")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
