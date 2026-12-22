"""2890 物語の分かれ道を、選ぶ所の数で足して数えるのと、たどれる道の数で数えるのとで、選ぶ所10回の物語の大きさは何倍違うのか？（分かれ道の物語）

足す数え方（10）と道の数え方（2の10乗）の違いは式どおり。
新しく数えるのは、架空の物語100本×200組で、2つの数え方の順が書く場面の数の順と逆になる2本の組の割合（乱数の種 2890）。
"""
import json
import time
from matplotlib.ticker import FuncFormatter
from common import *

SRC = "出典：作成者が置いた架空の物語"
NAME = {"tree": "分かれたまま", "merge": "2回ごとに合流", "key": "大事な所だけ分かれる"}
COLOR = {"tree": ORANGE, "merge": BLUE, "key": GREEN}


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi}


def rband(a, b):
    m, lo, hi = ratio_band(a, b)
    return {"ratio": m, "lo": lo, "hi": hi}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{z:.6f}" if isinstance(z, float) else str(z) for z in r) + "\n")


def field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
KEYS2 = ("sum", "paths")
KNAME = {"sum": "選ぶ所の数（足す）", "paths": "たどれる道の数（掛ける）"}


def random_sets(sets=200, stories=100):
    """架空の物語 stories 本を sets 組：[分かれ方, 選ぶ所の数, 道の数, 書く場面の数]"""
    g = np.random.default_rng(2890); rules = tuple(NAME); out = []
    for _ in range(sets):
        X = []
        for _ in range(stories):
            n = int(g.integers(5, 13)); op = [int(z) for z in g.integers(2, 4, n)]; r = int(g.integers(0, 3))
            kw = {"keys": tuple(int(z) for z in g.choice(np.arange(1, n + 1), 3, replace=False))} if rules[r] == "key" else {}
            s = make_story(rules[r], n, op, **kw); X.append((r, n, s["paths"], s["total"]))
        out.append(X)
    return np.array(out, np.int64)


def reversed_pct(X, pick=None):
    """書く場面の数の順と逆になる2本の組の割合（％）、組ごと。同じ数で並ぶ2本は除く。pick＝分かれ方で2本を絞る関数"""
    i, j = np.triu_indices(X.shape[1], 1); out = {k: [] for k in KEYS2}; tie = {k: [] for k in KEYS2}
    for Y in X:
        w = np.sign(Y[i, 3] - Y[j, 3]); ok = np.ones(len(i), bool) if pick is None else pick(Y[i, 0], Y[j, 0])
        for c, k in ((1, "sum"), (2, "paths")):
            d = np.sign(Y[i, c] - Y[j, c]); m = (d != 0) & (w != 0) & ok
            out[k].append(100 * (d[m] != w[m]).mean()); tie[k].append(100 * (d[ok] == 0).mean())
    return out, tie


def main():
    t0 = time.time()
    out = {"field_check": field()}
    st = {r: make_story(r) for r in NAME}
    out["main"] = {"sum_choice_points": 10, "paths": st["tree"]["paths"], "ratio": st["tree"]["paths"] / 10, "sum_options": 20, "ratio_to_sum_options": st["tree"]["paths"] / 20}
    # 書いてある選ぶ所を全部足す：k回目の選ぶ所は、そこへ来たときの場面の数だけ書く（合流したあとの選ぶ所は1つ）
    def written(s):
        return int(sum(np.prod([s["opts"][j - 1] for j in m if j != k], dtype=np.int64) for k, m in enumerate(s["mem"]) if k))
    out["same_paths_other_scenes"] = {r: {"sum_choice_points": 10, "paths": s["paths"], "written_choice_points": written(s), "scenes": s["total"]} for r, s in st.items()}
    out["by_choices"] = [{"n": n, "paths": 2 ** n, "ratio": 2 ** n / n} for n in range(5, 13)]

    X = random_sets()
    groups = {"all": None, "same_rule": lambda a, b: a == b, "other_rule": lambda a, b: a != b}
    groups.update({f"both_{r}": (lambda a, b, q=q: (a == q) & (b == q)) for q, r in enumerate(NAME)})
    res = {}
    for g, p in groups.items():
        v, tie = reversed_pct(X, p)
        res[g] = {**{k: band(v[k]) for k in KEYS2}, "sum_minus_paths": band(np.subtract(v["sum"], v["paths"])), "tied_pct": {k: float(np.mean(tie[k])) for k in KEYS2}}
        if g == "all":
            keep = v
    out["reversed_pairs_pct"] = res
    out["mix"] = {"stories": int(X.shape[0] * X.shape[1]), "rule_share_pct": {r: float(100 * (X[..., 0] == q).mean()) for q, r in enumerate(NAME)},
                  "same_rule_pairs_pct": float(np.mean([100 * (Y[np.triu_indices(100, 1)[0], 0] == Y[np.triu_indices(100, 1)[1], 0]).mean() for Y in X]))}
    dump("a2890_main.json", out)
    wcsv(RES / "reversed_pairs.csv", ["pairs", "sum_pct", "sum_lo", "sum_hi", "paths_pct", "paths_lo", "paths_hi"],
         [[g] + [r[k][z] for k in KEYS2 for z in ("mean", "lo", "hi")] for g, r in res.items()])
    wcsv(DATA / "stories_set1.csv", ["story", "分かれ方", "選ぶ所の数", "道の数", "書く場面の数"], [[i + 1, list(NAME.values())[r], n, p, t] for i, (r, n, p, t) in enumerate(X[0].tolist())])
    wcsv(DATA / "reversed_per_set.csv", ["set", "選ぶ所の数_逆の割合", "道の数_逆の割合"], [[i + 1, float(a), float(b)] for i, (a, b) in enumerate(zip(keep["sum"], keep["paths"]))])

    comma = FuncFormatter(lambda v, p: f"{v:,.0f}")
    # ---- 図1：4つの数え方 ----
    fig, ax = plt.subplots(figsize=(8.4, 4))
    lab = ["選ぶ所の数\n（足す）", "選べるものの数\n（足す）", "たどれる道の数\n（掛ける）", "書く場面の数"]
    a, b = [10, 20, 1024, st["tree"]["total"]], [10, 20, 1024, st["merge"]["total"]]
    for i in range(4):
        same = a[i] == b[i]
        ax.plot([a[i], b[i]], [i, i], color=GRAY, lw=1.5, zorder=1)
        if same:
            ax.scatter([a[i]], [i], s=80, color=INK, zorder=3); ax.text(a[i] * 1.18, i, f"{a[i]:,}（どちらも同じ）", va="center", fontsize=9.5)
        else:
            for r, v in (("tree", a[i]), ("merge", b[i])):
                ax.scatter([v], [i], s=80, color=COLOR[r], zorder=3); ax.text(v, i + .3, f"{NAME[r]} {v:,}", ha="center", va="center", fontsize=9.5, color=COLOR[r])
    ax.set_xscale("log"); ax.set_xlim(6, 9000); ax.set_ylim(3.6, -.5); ax.xaxis.set_major_formatter(comma)
    ax.set_yticks(range(4)); ax.set_yticklabels(lab); ax.set_xlabel("数（10倍ごとの目盛り）")
    ax.set_title("選ぶ所10回の物語。道の数では、合流したかどうかが見えない")
    save(fig, "a2890_four_counts.png", SRC + "（選ぶ所10回、1回に2通り。式の値）")

    # ---- 図2：道の数と書く場面の数（1組目の100本） ----
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for q, r in enumerate(NAME):
        m = X[0][:, 0] == q; ax.scatter(X[0][m, 2], X[0][m, 3], s=28, color=COLOR[r], alpha=.85, label=NAME[r])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
    ax.set_xlabel("たどれる道の数（10倍ごとの目盛り）"); ax.set_ylabel("書く場面の数（10倍ごとの目盛り）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("道の数が同じくらいでも、書く場面の数は分かれ方で大きく違う")
    save(fig, "a2890_paths_vs_scenes.png", SRC + "100本（乱数の種 2890 の1組目）")

    # ---- 図3：順が逆になる組 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); gs = [("all", "全部の組"), ("other_rule", "分かれ方が違う2本"), ("same_rule", "分かれ方が同じ2本")]
    top = max(res[g][k]["hi"] for g, _ in gs for k in KEYS2)
    for o, k, c in ((-.2, "sum", GRAY), (.2, "paths", GREEN)):
        v = [res[g][k] for g, _ in gs]; m = [z["mean"] for z in v]
        ax.bar(np.arange(3) + o, m, .38, color=c, label=KNAME[k], yerr=[[z["mean"] - z["lo"] for z in v], [z["hi"] - z["mean"] for z in v]], capsize=3, ecolor=INK)
        for i, z in enumerate(v):
            ax.text(i + o, z["hi"] + top * .02, f"{round_half_up(z['mean'], 2):.2f}%", ha="center", fontsize=9)
    ax.axhline(50, color=GRAY, lw=1, ls="--"); ax.text(2.45, 50.8, "50%＝順が分からないのと同じ", ha="right", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in gs]); ax.set_ylim(0, max(top * 1.3, 62)); ax.set_ylabel("書く場面の数の順と逆になる組（%）")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5); ax.set_title("書く量の順を取り違えるのは、分かれ方が違う2本を比べるとき")
    save(fig, "a2890_reversed_pairs.png", SRC + "100本を200組（乱数の種 2890）。縦の線は平均の95%の幅")
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
