"""3353 当日に1人抜けて円の16か所のうち1か所を空けてよいとき、残る15人の合計がいちばん短くなるように決め直すと、行き先の変わる人は平均何人なのか？（隊形の移り変わり）

共通の場（場の種3345）のでたらめ→円。16人の合計を短く決めたあと、1人を同じ割合で選んで抜き、残る15人の合計がいちばん短くなるように決め直す。
もとの行き先と違う人を数える。
"""
import json
import numpy as np
from common import (make_field, circle, grid, two_rows, wedge, spread, table, shortest_sum, shortest_longest, walk, mean_band, ratio_band, q_inv,
                    round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, SIDE, RES, DATA, save, plt, BLUE, GREEN, INK)

SRC = "出典：作成者が置いた架空の場（記事3353。乱数の種 3345）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"


def redo(S, G, decide=shortest_sum, seed=FIELD_SEED):
    """1人抜けて決め直す。同点は、距離に1000万分の1より小さい数を足して1つに決める"""
    N, n = S.shape[:2]; r = np.arange(N); gone = np.random.default_rng([seed, 3]).integers(0, n, N)
    C = table(S, G) + 1e-7 * np.random.default_rng([seed, 4]).random((N, n, G.shape[1])); first = decide(C)
    rest = np.argsort(np.arange(n) == gone[:, None], 1, kind="stable")[:, :-1]
    R = C[r[:, None], rest]; old = first[r[:, None], rest]; new = decide(R)
    return {"gone": gone, "rest": rest, "first": first, "old": old, "new": new, "changed": (new != old).sum(1), "a": walk(R, old), "b": walk(R, new), "empty": first[r, gone]}


def brief(z):
    m = mean_band(z["changed"]); s = ratio_band(z["b"].sum(1), z["a"].sum(1))
    return {"changed_mean": m[0], "changed_low": m[1], "changed_high": m[2], "none_pct": 100 * float((z["changed"] == 0).mean()), "q90": int(q_inv(z["changed"], .9)), "most": int(z["changed"].max()),
            "left_empty_total": float(z["a"].sum(1).mean()), "redo_total": float(z["b"].sum(1).mean()), "shrink_pct": 100 * (1 - s[0]), "shrink_low": 100 * (1 - s[2]), "shrink_high": 100 * (1 - s[1])}


def one_chain(z):
    """変わった人が、抜けた人の場所から始まる1本の玉突きになっているか（空いた場所へ1人、その人の元の場所へ次の1人…とたどる）"""
    ok = np.zeros(len(z["gone"]), bool)
    for k in range(len(ok)):
        came = {int(p): int(o) for p, o in zip(z["new"][k], z["old"][k])}; at, n = int(z["empty"][k]), 0
        while at in came and came[at] != at:
            at = came[at]; n += 1
        ok[k] = n == z["changed"][k]
    return ok


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S, G, _ = make_field(); K = spread(circle()); z = redo(S, K); ch = z["changed"]; out["main"] = brief(z)
    d = z["b"] - z["a"]; mv = z["new"] != z["old"]; N = len(S)
    out["main"].update({"median": int(q_inv(ch, .5)), "within2_pct": 100 * float((ch <= 2).mean()), "five_or_more_pct": 100 * float((ch >= 5).mean()),
                        "one_chain_pct": 100 * float(one_chain(z).mean()), "farther_people": mean_band((mv & (d > 0)).sum(1)), "nearer_people": mean_band((mv & (d < 0)).sum(1)),
                        "someone_farther_pct": 100 * float((mv & (d > 0)).any(1).mean()), "longest_left_empty": float(z["a"].max(1).mean()), "longest_redo": float(z["b"].max(1).mean())})
    by = []
    for k in range(int(ch.max()) + 1):
        q = ch == k; by.append({"changed": k, "moves": int(q.sum()), "pct": 100 * float(q.mean()), "shrink": float((z["a"] - z["b"]).sum(1)[q].mean()) if q.any() else 0.})
    out["by_changed"] = by; wcsv(DATA / "by_changed.csv", by)
    out["remake"] = [{"seed": s, **brief(redo(make_field(s)[0], K, seed=s))} for s in range(FIELD_SEED * 100 + 1, FIELD_SEED * 100 + 6)]
    v = [r["changed_mean"] for r in out["remake"]]; out["remake_range"] = [min(v), max(v)]
    v = [r["shrink_pct"] for r in out["remake"]]; out["remake_shrink_range"] = [min(v), max(v)]
    cs = []
    add = lambda nm, *a: cs.append({"case": nm, **brief(redo(*a))})
    add("でたらめ→でたらめ", S, G); add("でたらめ→格子", S, spread(grid())); add("でたらめ→2列", S, spread(two_rows())); add("でたらめ→くさび形", S, spread(wedge())); add("格子→円", spread(grid()), K)
    for n in (8, 32):
        add(f"でたらめ→円・{n}人", make_field(n=n)[0], spread(circle(n)))
    for r in (2., 3.):
        add(f"でたらめ→円・半径{r:g}", S, spread(circle(r=r)))
    add("でたらめ→円・最長を短く決める", S, K, shortest_longest)
    out["cases"] = cs; wcsv(RES / "cases.csv", cs)
    ex = int(np.flatnonzero(ch == 3)[0]); out["example_move"] = ex + 1
    wcsv(DATA / "example_move.csv", [{"person": int(p) + 1, "x": float(S[ex, p, 0]), "y": float(S[ex, p, 1]), "place_before": int(o) + 1, "place_after": int(w) + 1} for p, o, w in zip(z["rest"][ex], z["old"][ex], z["new"][ex])])
    with open(RES / "a3353_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：1つの移り変わりの見本 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 5.4)); C = circle(); g = z["gone"][ex]
    for ax, to, t in ((axs[0], z["old"][ex], "抜けた人の場所を空けたまま"), (axs[1], z["new"][ex], "合計が短くなるように決め直す")):
        ax.set_aspect("equal"); ax.set_xlim(-.2, SIDE + .2); ax.set_ylim(-.2, SIDE + .2); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(INK)
        for p, o, w in zip(z["rest"][ex], z["old"][ex], to):
            c = z["new"][ex][list(z["rest"][ex]).index(p)] != o; q = S[ex, p]
            ax.plot([q[0], C[w, 0]], [q[1], C[w, 1]], color=BLUE, lw=3.2 if c else 1.2, zorder=2)
            ax.scatter(*q, s=95, fc="white", ec=INK, hatch="////" if c else "", zorder=3)
        ax.scatter(C[:, 0], C[:, 1], s=30, marker="s", color=INK, zorder=4); ax.scatter(*S[ex, g], s=95, marker="x", color=INK, lw=2.2, zorder=4)
        e = (set(range(16)) - set(to.tolist())).pop(); ax.scatter(*C[e], s=210, marker="s", fc="none", ec=INK, ls=":", lw=1.5, zorder=4)
        ax.set_title(f"{t}\n15人の合計 {lab((z['a'] if ax is axs[0] else z['b'])[ex].sum())}", fontsize=12)
    H = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=9, label="始めの場所"), plt.scatter([], [], s=95, fc="white", ec=INK, hatch="////", label="行き先の変わる人"), plt.Line2D([], [], marker="s", ls="", color=INK, ms=5, label="次の場所"),
         plt.Line2D([], [], marker="x", ls="", color=INK, ms=9, mew=2.2, label="抜けた人"), plt.scatter([], [], s=170, marker="s", fc="none", ec=INK, ls=":", lw=1.5, label="空く場所"), plt.Line2D([], [], color=BLUE, lw=1.2, label="道（太い線は変わる人）")]
    fig.legend(handles=H, loc="lower center", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(.5, .0), columnspacing=1.2)
    save(fig, "a3353_example.png", SRC + f"。でたらめ→円の{ex + 1}通り目（行き先の変わる人が3人の、最初の例）")

    # ---- 図2：変わる人数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); x = [r["changed"] for r in by]; y = [r["pct"] for r in by]; ax.bar(x, y, .7, color=BLUE)
    for a, b in zip(x, y):
        ax.text(a, b + .5, lab(b), ha="center", fontsize=9.5, zorder=5, bbox={"fc": "white", "ec": "none", "pad": .6})
    m = out["main"]["changed_mean"]; ax.axvline(m, color=INK, ls=":", lw=1.3, zorder=0, label=f"平均 {lab(m)}人"); ax.legend(frameon=False); ax.set_xticks(x); ax.set_ylim(0, 31)
    ax.set_xlabel("行き先の変わる人の数（残る15人のうち）"); ax.set_ylabel("移り変わりの割合（%）"); ax.set_title("平均は2人あまりでも、0人から14人まで分かれる（でたらめ→円）")
    save(fig, "a3353_by_changed.png", SRC + "。10,000通りの移り変わり")

    # ---- 図3：置き方を変える ----
    z3 = [("主な置き方（でたらめ→円・16人）", out["main"])] + [(r["case"], r) for r in cs]; fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for i, (n, r) in enumerate(z3):
        ax.barh(i, r["changed_mean"], .62, color=GREEN if "最長" in n else BLUE); ax.plot([r["changed_low"], r["changed_high"]], [i, i], color=INK, lw=1.4)
        ax.text(r["changed_high"] + .06, i, f"{lab(r['changed_mean'])}人", va="center", fontsize=10)
    ax.set_yticks(range(len(z3))); ax.set_yticklabels([n for n, _ in z3]); ax.invert_yaxis(); ax.set_xlim(0, 4.6); ax.set_xlabel("行き先の変わる人の平均の数（空けたままにするなら、どれも0人）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="合計を短く決める"), plt.Rectangle((0, 0), 1, 1, color=GREEN, label="最長を短く決める")], frameon=False, loc="lower center", bbox_to_anchor=(.4, -.24), ncol=2)
    ax.set_title("変わる人の数は、形・人数・決め方で動く")
    save(fig, "a3353_cases.png", SRC + "。黒い線は平均の幅", y=-.1)


if __name__ == "__main__":
    main()
