"""3680 互いに相手の品をほしい2人の組は、50人・ほしい品3つの会で平均何組あり、100人になると何組になるのか？（ほしい物の交換会）

平均は式で出る。数えて、式との合い方・会ごとの散らばり・じっさいに組に入れる人の数を見る。
"""
import json
from common import *

ART = 3680
SRC = "出典：作成者が置いた架空の交換会（乱数の種 3669）"
REMAKE = [366901, 366902, 366903, 366904, 366905]


def field_result():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def err(band):
    """棒や点に付ける幅の線"""
    b = np.atleast_2d(np.array(band, float)); return [b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]]


def r2(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


KINDS = {"hot40": "人気の品に票の40%", "hot60": "人気の品に票の60%", "wants2": "書く数2つ", "wants4": "書く数4つ", "people30": "30人", "people100": "100人", "vary1to5": "書く数が1〜5でばらつく", "circles": "好みの組が2つ"}


def field(kind="base", seed=FIELD_SEED):
    """共通の場と、置き方を1つだけ変えた場（会のリスト）"""
    if kind.startswith("hot"): return draw_wants(seed, share=int(kind[3:]) / 100)
    if kind in ("wants2", "wants4"): return draw_wants(seed, top=int(kind[-1]))
    if kind == "people30": return draw_wants(seed, people=30)
    if kind == "people100": return draw_wants(seed, 300, 100)
    if kind == "vary1to5":       # 書く数が人ごとに1〜5（平均3）
        w = draw_wants(seed, top=5); k = np.random.default_rng([seed, 2]).integers(1, 6, (FAIRS, PEOPLE))
        return [[row[:m] for row, m in zip(a, b)] for a, b in zip(w.tolist(), k)]
    if kind == "circles":        # 25人ずつ2つの好みの組。自分の組の品を9倍選びやすい
        g = np.random.default_rng([seed, 3]).random((FAIRS, PEOPLE)).argsort(1).argsort(1) % 2
        wait = -np.log1p(-np.random.default_rng([seed, 0, PEOPLE]).random((FAIRS, PEOPLE, PEOPLE)))
        wait /= np.where(g[:, :, None] == g[:, None, :], 9.0, 1.0)
        wait[:, np.arange(PEOPLE), np.arange(PEOPLE)] = np.inf
        return np.argsort(wait, 2, kind="stable")[:, :, :WANTS]
    return draw_wants(seed)


SIZES = {25: 1000, 50: 1000, 100: 1000, 200: 300}


def formula(n, k):
    """2人の組み合わせの数×（書く数÷（人数−1））の2乗"""
    return n * (n - 1) / 2 * (k / (n - 1)) ** 2


def pairs(W):
    return np.array([len(short_rings(w, 2)) for w in W])


def pairs_by_table(W):
    """別の作り：だれがだれの品を書いたかの表と、その裏返しの両方に印のある所を数える"""
    M = np.zeros((len(W), len(W[0]), len(W[0])), bool); np.put_along_axis(M, np.asarray(W), True, 2)
    return (M & M.transpose(0, 2, 1)).sum((1, 2)) // 2


def main():
    out = {"field_check": field_result()}; o, V, P = {}, {}, {}
    for n, m in SIZES.items():
        W = draw_wants(fairs=m, people=n); v = V[n] = pairs(W); p = P[n] = np.array([people_in(best_short(w, 2)) for w in W]); re = [pairs(draw_wants(s, m, n)) for s in REMAKE]
        o[str(n)] = {"fairs": m, "two_person_combinations": n * (n - 1) // 2, "chance_pct": 100 * (3 / (n - 1)) ** 2, "formula": formula(n, 3), "pairs": mean_band(v), "remake": [float(x.mean()) for x in re], "all_six": mean_band(np.concatenate([v, *re])),
                     "no_pair_pct": float(100 * (v == 0).mean()), "p10_p50_p90": [int(q_inv(v, q)) for q in (.1, .5, .9)], "max": int(v.max()), "people_in_pairs": mean_band(p), "twice_pairs": float(2 * v.mean()), "same_by_table": bool((v == pairs_by_table(W)).all())}
    out["main"] = o; out["formula_100_minus_50"] = formula(100, 3) - formula(50, 3); out["counted_100_minus_50"] = float(V[100].mean() - V[50].mean()); out["formula_limit"] = 4.5
    out["kinds"] = {k: {"pairs": mean_band(pairs(field(k)))} for k in KINDS}; out["kinds"]["wants2"]["formula"] = formula(50, 2); out["kinds"]["wants4"]["formula"] = formula(50, 4); out["kinds"]["people30"]["formula"] = formula(30, 3)
    share = {n: int(round(n * .06)) for n in (50, 100, 200)}; out["write_6pct_of_items"] = {str(n): {"wants": k, "formula": formula(n, k), "pairs": mean_band(pairs(draw_wants(fairs=SIZES[n], people=n, top=k)))} for n, k in share.items()}
    write_json(out)
    write_csv(RES / "by_people.csv", ["people", "fairs", "combinations", "chance_pct", "formula", "pairs", "low", "high", "remake_min", "remake_max", "all_six_mean", "no_pair_pct", "people_in_pairs"], [[n, SIZES[n], z["two_person_combinations"], z["chance_pct"], z["formula"], *z["pairs"], min(z["remake"]), max(z["remake"]), z["all_six"][0], z["no_pair_pct"], z["people_in_pairs"][0]] for n in SIZES for z in [o[str(n)]]])
    write_csv(RES / "settings.csv", ["value", "pairs", "low", "high", "formula"], [[k, *z["pairs"], z.get("formula", "")] for k, z in out["kinds"].items()] + [[f"write_{z['wants']}_people{n}", *z["pairs"], z["formula"]] for n, z in out["write_6pct_of_items"].items()])
    top = max(V[50].max(), V[100].max()) + 1; h = {n: 100 * np.bincount(V[n], minlength=top) / len(V[n]) for n in (50, 100)}; write_csv(DATA / "pairs_per_fair.csv", ["pairs", "people50_pct", "people100_pct"], [[i, float(h[50][i]), float(h[100][i])] for i in range(top)])

    # ---- 図1：人数と組の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); nn = np.arange(10, 211); ax.plot(nn, [formula(n, 3) for n in nn], color=INK, ls=":", lw=1.8, label="式の値"); b = np.array([o[str(n)]["pairs"] for n in SIZES]); xs = list(SIZES)
    ax.errorbar(xs, b[:, 0], yerr=err(b), color=BLUE, ecolor=INK, elinewidth=1, capsize=3, marker="o", ms=8, ls="", label="数えた平均", zorder=3)
    for i, n in enumerate(SIZES): ax.scatter(np.full(5, n + 3.5), o[str(n)]["remake"], s=18, color=GRAY, label="作り直し5通り" if i == 0 else None); ax.text(n, 5.12, f"{n}人\n式 {r2(formula(n, 3))}組", ha="center", fontsize=9.5)
    ax.set_ylim(0, 6); ax.set_xlim(8, 215); ax.set_xticks(xs); ax.set_xlabel("会の人数（1人が書く品は3つのまま）"); ax.set_ylabel("互いにほしい2人の組（組）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("人数を増やしても、組の数は4.5組あまりのまま"); save(fig, "a3680_by_people.png", SRC + "。黒い線は幅")

    # ---- 図2：会ごとの散らばり ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, n in zip(axes, (50, 100)):
        ax.bar(np.arange(top), h[n], width=.84, color=BLUE, label="数えた会の割合"); ax.axvline(formula(n, 3), color=INK, ls=":", lw=1.8, label=f"式の平均 {r2(formula(n, 3))}組"); ax.set_title(f"{n}人の会", fontsize=12); ax.set_xlabel("1回の会にある、互いにほしい2人の組（組）"); ax.set_xticks(range(0, top, 2)); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axes[0].set_ylabel("会の割合（%）"); axes[0].set_ylim(0, 24); fig.tight_layout(w_pad=2); save(fig, "a3680_spread.png", SRC + "。どちらも1,000回")

    # ---- 図3：書く数を人数に合わせて増やすと ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3); s = out["write_6pct_of_items"]
    for j, (nm, c, val, f) in enumerate((("3つのまま", BLUE, [o[str(n)]["pairs"] for n in share], [formula(n, 3) for n in share]), ("会場の品の6%（3・6・12）", "white", [s[str(n)]["pairs"] for n in share], [s[str(n)]["formula"] for n in share]))):
        q = np.array(val); ax.bar(x + (j - .5) * .4, q[:, 0], width=.36, color=c, edgecolor=BLUE if j == 0 else BROWN, lw=1.8, yerr=err(q), ecolor=INK, capsize=3, label="書く数が" + nm)
        for i, v in enumerate(q): ax.text(i + (j - .5) * .4, v[2] + 1.2, r2(v[0]), ha="center", fontsize=10); ax.plot([i + (j - .5) * .4 - .19, i + (j - .5) * .4 + .19], [f[i]] * 2, color=INK, ls=":", lw=1.6, label="式の値" if i == j == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}人" for n in share]); ax.set_ylim(0, 85); ax.set_ylabel("互いにほしい2人の組（組）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("書く数も人数に合わせて増やせば、組は大きく増える"); save(fig, "a3680_write_more.png", SRC + "。黒い線は幅。200人の会は300回")


if __name__ == "__main__":
    main()
