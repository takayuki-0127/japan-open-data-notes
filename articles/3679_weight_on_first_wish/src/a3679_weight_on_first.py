"""3679 取りかえられる人の数がいちばん多い組み方と、1番ほしい品に2倍の重みを付けた組み方とで、1番ほしい品を受け取る人は何人違い、取りかえられる人は何人減るのか？（ほしい物の交換会）

同じ会・同じほしい品の一覧で、組み方の決め方だけを変える。点の合計が同じ組み方がいくつもあるので、どこまで動くかも数える。
"""
import json
from common import *

ART = 3679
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


# 点（1番の品・2番・3番…）。1,000は人数より大きい数で、「まず合計を守り、その中で選ぶ」ために使う
WAYS = {"any": (1, 1), "same_people_most_first": (1001, 1000), "same_people_least_first": (1000, 1001), "weight2": (2, 1), "weight2_most_first": (2001, 1000), "weight2_most_people": (2001, 1001)}
MORE = {"weight1.5": (3, 2), "weight3": (3, 1), "points321": (3, 2, 1)}


def count(W, gain, first_only=False):
    """会ごとの、1番の品を受け取る人と、取りかえられる人"""
    F, T = [], []
    for w in W:
        x = [r[:1] for r in w] if first_only else w; k = max(map(len, x)); get = best_any(x, [*gain, *[gain[-1]] * 5][:k])
        F.append(sum(g == int(r[0]) for g, r in zip(get, w))); T.append(sum(g != i for i, g in enumerate(get)))
    return np.array(F), np.array(T)


def scene(W, more=False):
    v = {k: count(W, g) for k, g in {**WAYS, **(MORE if more else {})}.items()}
    if more: v["first_only"] = count(W, (1,), True)
    a, b, s = v["any"], v["weight2"], v["same_people_most_first"]
    o = {"ways": {k: {"first": mean_band(f), "people": mean_band(t)} for k, (f, t) in v.items()}, "first_gain": mean_band(b[0] - a[0]), "people_lost": mean_band(a[1] - b[1]),
         "first_gain_no_loss": mean_band(s[0] - a[0]), "first_gain_beyond": mean_band(b[0] - s[0]), "people_lost_least": mean_band(a[1] - v["weight2_most_people"][1]), "people_lost_most": mean_band(a[1] - v["weight2_most_first"][1]),
         "first_beyond_least": mean_band(v["weight2_most_people"][0] - s[0]), "first_beyond_most": mean_band(v["weight2_most_first"][0] - s[0]),
         "fairs": len(W), "fairs_no_loss": int((a[1] == b[1]).sum()), "people_lost_max": int((a[1] - b[1]).max()), "people_equal_when_kept": bool((s[1] == a[1]).all() and (v["same_people_least_first"][1] == a[1]).all()),
         "score_equal_weight2": bool(all((v[k][0] + v[k][1] == b[0] + b[1]).all() for k in ("weight2_most_first", "weight2_most_people")))}
    return o, v


def small_check(fairs=200, n=6):
    """別の作り：6人の会で受け取り方を全部（720通り）たどり、点の合計のいちばん大きい値と照らす"""
    from itertools import permutations
    P = np.array(list(permutations(range(n)))); W = draw_wants(ART, fairs, n); same = 0
    for w in W:
        rank = np.full((n, n), -1); rank[np.arange(n)[:, None], w] = np.arange(3); R = rank[np.arange(n), P]; good = ((R >= 0) | (P == np.arange(n))).all(1); ok = True
        for g in (*WAYS.values(), *MORE.values()):
            g3 = [*g, *[g[-1]] * 3][:3]; pt = np.array([*g3, 0])[R[good]].sum(1).max(); get = best_any(w, g3); ok &= pt == sum(g3[rank[i, j]] for i, j in enumerate(get) if j != i)
        same += ok
    return {"fairs": fairs, "same": int(same)}


def main():
    out = {"field_check": field_result(), "small_check": small_check()}; o, v = scene(field(), True); out["main"] = o
    out["remake"] = {str(s): scene(field(seed=s))[0] for s in REMAKE}; out["kinds"] = {k: scene(field(k))[0] for k in KINDS}; write_json(out)
    H = ["first_any", "first_same_people", "first_weight2", "people_any", "people_weight2", "first_gain", "first_gain_low", "first_gain_high", "people_lost", "people_lost_low", "people_lost_high", "first_gain_no_loss"]
    row = lambda z: [z["ways"][k]["first"][0] for k in ("any", "same_people_most_first", "weight2")] + [z["ways"][k]["people"][0] for k in ("any", "weight2")] + [*z["first_gain"], *z["people_lost"], z["first_gain_no_loss"][0]]
    write_csv(RES / "settings.csv", ["changed", "value"] + H, [["main", "base"] + row(o)] + [[g, k] + row(z) for g in ("remake", "kinds") for k, z in out[g].items()])
    write_csv(DATA / "ways.csv", ["way", "first", "first_low", "first_high", "people", "people_low", "people_high"], [[k, *z["first"], *z["people"]] for k, z in o["ways"].items()])
    lost = np.bincount(v["any"][1] - v["weight2"][1]); write_csv(DATA / "people_lost.csv", ["people_lost", "fairs"], [[i, int(k)] for i, k in enumerate(lost)])

    # ---- 図1：3つの組み方 ----
    T = [("any", "順位を見ない\n（見つかった1つ）", "white", None), ("same_people_most_first", "人数を保って\n1番を多く", "white", "///"), ("weight2", "1番に2倍の重み", ORANGE, None)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
    for ax, key, ttl in ((axes[0], "first", "1番ほしい品を受け取る人"), (axes[1], "people", "取りかえられる人")):
        for i, (k, nm, c, h) in enumerate(T):
            b = o["ways"][k][key]; ax.bar(i, b[0], width=.62, color=c, edgecolor=ORANGE, lw=1.6, hatch=h, yerr=err(b), ecolor=INK, capsize=3); ax.text(i, b[2] + .8, f"{r2(b[0])}人", ha="center")
        ax.set_xticks(range(3)); ax.set_xticklabels([t[1] for t in T], fontsize=10); ax.set_title(ttl, fontsize=12); ax.set_ylim(0, 52)
    lo = o["ways"]["same_people_least_first"]["first"][0]; axes[0].axhline(lo, xmin=.03, xmax=.62, color=INK, lw=1.4, ls="--", label=f"人数を保ったまま、1番がいちばん少ない組み方（{r2(lo)}人）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    axes[0].set_ylabel("50人のうちの人数"); fig.tight_layout(w_pad=2); save(fig, "a3679_three_ways.png", SRC + "。黒い線は幅")

    # ---- 図2：重みの大きさ ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); D = [("any", "順位を見ない（見つかった1つ）", (10, -4), "white"), ("same_people_most_first", "人数を保って1番を多く", (-10, 9), "white"), ("weight1.5", "1.5倍", (10, 4), ORANGE), ("points321", "3点・2点・1点", (-12, -5), ORANGE), ("weight2", "2倍", (10, 2), ORANGE), ("weight3", "3倍", (10, -2), ORANGE)]
    for k, nm, off, c in D:
        a, b = o["ways"][k]["first"], o["ways"][k]["people"]; ax.errorbar(a[0], b[0], xerr=err(a), yerr=err(b), color=ORANGE, ecolor=INK, elinewidth=1, capsize=2, marker="o", ms=9, mfc=c, mec=ORANGE, mew=1.6); ax.annotate(nm, (a[0], b[0]), xytext=off, textcoords="offset points", ha="right" if off[0] < 0 else "left", va="center")
    ax.set_xlabel("1番ほしい品を受け取る人（軸は14人から）"); ax.set_ylabel("取りかえられる人（軸は43人から）"); ax.set_xlim(14, 30); ax.set_ylim(43, 47.6); ax.set_title("人数を保ったまま増やせる分と、人数と引きかえの分"); save(fig, "a3679_weights.png", SRC + "。白い丸は人数がいちばん多い組み方、塗った丸は重みを付けた組み方。黒い線は幅")

    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True); Z = [("主な場", o)] + [(KINDS[k], out["kinds"][k]) for k in KINDS]; y = np.arange(len(Z))
    b = np.array([z["first_gain"] for _, z in Z]); s = np.array([z["first_gain_no_loss"][0] for _, z in Z]); axes[0].barh(y, b[:, 0], height=.62, color=ORANGE, xerr=err(b), ecolor=INK, capsize=3, label="2倍の重みで増える分"); axes[0].barh(y, s, height=.3, color="white", edgecolor=ORANGE, hatch="///", label="うち、人数を保って増やせる分")
    c = np.array([z["people_lost"] for _, z in Z]); axes[1].barh(y, c[:, 0], height=.62, color=ORANGE, xerr=err(c), ecolor=INK, capsize=3)
    axes[0].set_yticks(y); axes[0].set_yticklabels([n for n, _ in Z]); axes[0].invert_yaxis(); axes[0].set_xlabel("人"); axes[1].set_xlabel("人"); axes[0].set_title("1番の品を受け取る人の増え", fontsize=12); axes[1].set_title("取りかえられる人の減り", fontsize=12); axes[0].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2); fig.tight_layout(w_pad=2)
    save(fig, "a3679_settings.png", SRC + "。順位を見ない組み方との差。100人の場は300回。黒い線は幅", y=-.05)


if __name__ == "__main__":
    main()
