"""3480 前の字に応じて次の字が決まりやすい文章では、字をばらばらの順に並べた文章より、続いて5字が同じになる偶然の組は何倍多いのか？（似た文章探し）

共通の場（場の種3477）の使い回しのない文章と、1本の中で字の順を入れかえた文章（場面の種3480）で、偶然の組を比べる。
続き方の決まりから作り直した5通り、線の字数、続き方の決まりやすさ、組ではなく位置で数えた倍率も並べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の文章（乱数の種 3477）"
REMAKES = tuple(347701 + i for i in range(5))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def band(v):
    """平均と幅。数や割合なので、幅の下は0で止める"""
    m, a, b = mean_band(v)
    return [m, max(a, 0.0), b]


def num(x, nd=4):
    """四捨五入して、3桁ごとの区切りを付けた文字（図の中の数字）"""
    s = f"{round_half_up(x, nd):,.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


SHUFFLE_SEED = 3480
LINE = 5
MANY = 40                                      # くり返し（主な場と作り直し）


def go(k, sets, seed=FIELD_SEED, habit=None, n=TEXTS, whole=False):
    """集まりごとに、続き方のある文章の 組・位置、ばらばらの順の 組・位置（k 字の続きを持つもの）"""
    h = habit or make_habit(seed); a = []
    for r in range(sets):
        T = one_set(r, seed, h, n=n, pairs=0)["texts"]; g = np.random.default_rng([SHUFFLE_SEED, seed, r]); v = []
        U = g.permutation(T.ravel()).reshape(T.shape) if whole else g.permuted(T, axis=1)
        for X in (T, U):
            x, y, _, _ = same_places(X, k); v += [np.unique(x * n + y).size, x.size]
        a.append(v)
    return np.array(a, float)


def pack(a, h, k, n=TEXTS):
    """数えた値と、比べる式（続き方のある側は次の字も同じになる割合、ばらばらの側は1字目が同じになる割合だけで決まる）"""
    f = float((h["share"] ** 2).sum()); p = n * (n - 1) // 2
    r = {"texts": n, "sets": len(a), "pairs_all": p, "habit_pairs": band(a[:, 0]), "shuffled_pairs": band(a[:, 2]), "habit_places": band(a[:, 1]), "shuffled_places": band(a[:, 3]),
         "habit_pairs_pct": 100 * float(a[:, 0].mean()) / p, "shuffled_pairs_pct": 100 * float(a[:, 2].mean()) / p, "same_first_pct": 100 * f, "same_next_pct": 100 * h["same"],
         "formula_habit_places": expect_places(h, k, n), "formula_shuffled_places": float(f ** k * (LENGTH - k + 1) ** 2 * p), "formula_places_times": float((h["same"] / f) ** (k - 1))}
    if a[:, 2].mean() >= 1:                    # ばらばらの側が平均1組に届かないときは、倍率を出さない
        r["pairs_times"] = list(ratio_band(a[:, 0], a[:, 2])); r["places_times"] = list(ratio_band(a[:, 1], a[:, 3]))
    return r


def main():
    out = checked(); h = make_habit(); a = go(LINE, MANY, habit=h); out["main"] = M = pack(a, h, LINE); out["main"]["places_per_pair"] = float(a[:, 1].mean() / a[:, 0].mean())
    out["remake"] = []
    for sd in REMAKES:
        g = make_habit(sd); out["remake"].append({"seed": sd, **pack(go(LINE, MANY, sd, g), g, LINE)})
    out["line"] = {str(k): pack(go(k, s, habit=h, n=n), h, k, n) for k, s, n in ((3, 20, 300), (4, 20, 300), (6, 60, TEXTS), (7, 60, TEXTS))}; out["line"]["5"] = {k: v for k, v in M.items() if k != "places_per_pair"}
    out["steep"] = {}
    for s in (0., 1.1, 1.5):
        g = make_habit(steep=s); out["steep"][str(s)] = pack(go(LINE, 30, habit=g, n=500), g, LINE, 500)
    w = go(LINE, MANY, habit=h, whole=True); out["whole_shuffle"] = {"shuffled_pairs": band(w[:, 2]), "pairs_times": list(ratio_band(w[:, 0], w[:, 2]))}
    dump(out, "a3480_main.json"); R = [("主な場", M)] + [(f"作り直し{i + 1}", r) for i, r in enumerate(out["remake"])]
    write(RES / "a3480_remake.csv", [{"field": n, "habit_pairs": r["habit_pairs"][0], "shuffled_pairs": r["shuffled_pairs"][0], "pairs_times": r["pairs_times"][0], "places_times": r["places_times"][0], "same_first_pct": r["same_first_pct"], "formula_shuffled_places": r["formula_shuffled_places"]} for n, r in R])
    write(DATA / "a3480_sets.csv", [{"set": i + 1, "habit_pairs": int(v[0]), "habit_places": int(v[1]), "shuffled_pairs": int(v[2]), "shuffled_places": int(v[3])} for i, v in enumerate(a)])

    # 図1：作り直すと動く
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.3)); y = np.arange(6)[::-1]
    for ax, key, col, tt, nd in zip(axs, ("habit_pairs", "shuffled_pairs", "pairs_times"), (ORANGE, GREEN, INK), ("続き方のある文章\n（偶然の組）", "字をばらばらの順に並べた文章\n（偶然の組）", "何倍か"), (0, 0, 0)):
        v = [r[key] for _, r in R]; top = max(t[2] for t in v) * 1.3
        if key == "pairs_times": ax.hlines(y, [t[1] for t in v], [t[2] for t in v], color=INK, lw=1.4); ax.plot([t[0] for t in v], y, "o", color=INK, ms=8)
        else: ax.barh(y, [t[0] for t in v], .58, color=col); ax.hlines(y, [t[1] for t in v], [t[2] for t in v], color=INK, lw=1.4)
        for b, t in zip(y, v): ax.text(t[2] + top * .02, b, num(t[0], nd) + ("倍" if key == "pairs_times" else "組"), va="center", fontsize=10)
        ax.set_xlim(0, top); ax.set_ylim(-.6, 5.6); ax.set_yticks(y, [n for n, _ in R] if ax is axs[0] else [""] * 6); ax.set_title(tt, fontsize=11.5)
    axs[0].set_xticks((0, 200000, 400000), ["0", "20万", "40万"]); axs[2].set_xticks((0, 500, 1000, 1500), ["0", "500", "1,000", "1,500"]); fig.suptitle("続き方の決まりを作り直すと、ばらばらの側の組が動き、倍率は半分ほどまで下がる", fontsize=13); fig.tight_layout(); save(fig, "a3480_remake.png", "出典：作成者が置いた架空の文章（乱数の種 3477、作り直しは 347701〜347705）。線5字、1,000本、40の集まりの平均。細い線は95%の幅")

    # 図2：線の字数
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); ks = (3, 4, 5, 6, 7); D = out["line"]
    for key, col, nm, mk, up in (("habit_pairs_pct", ORANGE, "続き方のある文章", "o", 9), ("shuffled_pairs_pct", GREEN, "字をばらばらの順に並べた文章", "s", -13)):
        v = [D[str(k)][key] for k in ks]; ax.plot(ks, v, mk + "-", color=col, ms=8, label=nm)
        for k, t in zip(ks, v): ax.annotate(f"{num(t, 5 if t < .01 else 3 if t < 1 else 1)}%", (k, t), xytext=(6 if up > 0 else -7, up), textcoords="offset points", fontsize=9.5, color=INK, ha="left" if up > 0 else "right")
    for k in ks[:4]: ax.text(k, 600, f"{num(D[str(k)]['pairs_times'][0], 1 if k < 5 else 0)}倍", ha="center", fontsize=11)
    ax.text(7, 600, "出さない", ha="center", fontsize=10); ax.set_yscale("log"); ax.set_ylim(.000006, 1500); ax.set_yticks((.00001, .0001, .001, .01, .1, 1, 10, 100), ["0.00001", "0.0001", "0.001", "0.01", "0.1", "1", "10", "100"]); ax.minorticks_off(); ax.set_xlim(2.6, 7.6); ax.set_xticks(ks, [f"{k}字" for k in ks])
    ax.set(xlabel="線（続いて同じになる字の数）", ylabel="全部の組のうち、偶然の組（%。1目盛りで10倍）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0, .02)); ax.set_title("何倍かは、線の字数で桁が変わる（上の数字が倍率）"); save(fig, "a3480_by_line.png", SRC + "。3字・4字は300本、ほかは1,000本。7字はばらばらの側が平均1組に届かないので倍率を出さない")

    # 図3：続き方の置き方と、組か位置か
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); G = [("0乗（どの字も同じ割合）\n500本", out["steep"]["0.0"]), ("1.1乗\n500本", out["steep"]["1.1"]), ("1.3乗（主な場）\n1,000本", M), ("1.5乗\n500本", out["steep"]["1.5"])]; y = np.arange(4)[::-1]
    for key, mk, nm, d, fc in (("pairs_times", "o", "組の数で比べる", .13, INK), ("places_times", "s", "同じになる位置の数で比べる", -.13, "white")):
        t = [g[key] for _, g in G]; ax.hlines(y + d, [q[1] for q in t], [q[2] for q in t], color=INK, lw=1.4); ax.plot([q[0] for q in t], y + d, mk, color=INK, mfc=fc, ms=8, label=nm)
        for b, q in zip(y + d, t): ax.text(q[2] * 1.13, b, f"{num(q[0], 2 if q[0] < 10 else 0)}倍", va="center", fontsize=10)
    ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xscale("log"); ax.set_xticks((1, 10, 100, 1000, 10000), ["1", "10", "100", "1,000", "10,000"]); ax.minorticks_off(); ax.set_xlim(.6, 40000); ax.set_yticks(y, [n for n, _ in G]); ax.set_ylim(-.6, 3.6); ax.set_xlabel("ばらばらの順の文章の何倍か（1目盛りで10倍）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(.12, .03))
    ax.set_title("どの字も同じ割合で続くなら約1倍、決まりやすいほど位置の倍率は大きい", fontsize=12.5); save(fig, "a3480_by_habit.png", SRC + "。線5字。細い線は95%の幅、縦の点線は1倍")


if __name__ == "__main__":
    main()
