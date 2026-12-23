"""3513 同じとみなす線を違い8個から12個に広げると、直した写真を拾える割合は何ポイント増え、まちがってまとめる別の写真の組は何倍になるのか？（同じ写真探し）

共通の場（場の種3513）を使う。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の写真の集まり（乱数の種 3513）"
REMAKES = (351301, 351302, 351303, 351304, 351305)      # 場を作り直すときの種
ALL = PHOTOS * (PHOTOS - 1) // 2                         # 別の写真の組の総数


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


def t(v, nd=1): return f"{round_half_up(v, nd):,.{nd}f}"


def pct(b): return [100 * v for v in b]


def span(v): return [float(np.min(v)), float(np.max(v))]


def band3(name, b): return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def arms(b): return [[b[0] - b[1]], [b[2] - b[0]]]


def pairs_by_line(seed=FIELD_SEED, **kw):
    """違いが L 個以内の別の写真の組の数［回×L］"""
    return np.cumsum([pair_counts(pack(make_photos(r, seed, **kw)[0])) for r in range(RUNS)], axis=1)


def found_by_line(seed=FIELD_SEED, tops=17, **kw):
    """直した写真のうち、もとの1枚との違いが L 個以内の割合［回×L］"""
    out = []
    for r in range(RUNS):
        X, _ = make_photos(r, seed); Y, src, _, _ = make_edits(X, r, seed, **kw); d = differ(pack(Y), pack(X)[src])
        out.append([(d <= L).mean() for L in range(tops)])
    return np.array(out)


def main():
    out = checked(); C, F = pairs_by_line(), found_by_line()
    out["by_line"] = {str(L): {"found_pct": pct(mean_band(F[:, L])), "pairs": mean_band(C[:, L]), "pairs_min_max": span(C[:, L]), "per_million_pairs": float(C[:, L].mean() / ALL * 1e6), "rule_no_scenes": chance(L) * ALL} for L in range(4, 17)}
    out["main"] = {"found_gain_points": pct(gap_band(F[:, 12], F[:, 8])), "pairs_times": ratio_band(C[:, 12], C[:, 8]), "pairs_gain": gap_band(C[:, 12], C[:, 8])}
    out["steps"] = {f"{a}_{a + 2}": {"found_gain_points": pct(gap_band(F[:, a + 2], F[:, a])), "pairs_gain": gap_band(C[:, a + 2], C[:, a]), "pairs_times": ratio_band(C[:, a + 2], C[:, a])} for a in (8, 10, 12, 14)}
    for r in out["steps"].values(): r["pairs_per_point"] = r["pairs_gain"][0] / r["found_gain_points"][0]
    out["by_place"] = {"no_scenes_rule": {"pairs_8": chance(8) * ALL, "pairs_12": chance(12) * ALL, "times": chance(12) / chance(8)}}
    for k, kw in (("near_02_05", dict(near=(.2, .5))), ("near_02_07", dict(near=(.2, .7))), ("share_30", dict(share=.3)), ("share_90", dict(share=.9)), ("per_group_30", dict(per_group=30))):
        K = pairs_by_line(**kw); out["by_place"][k] = {"pairs_8": mean_band(K[:, 8]), "pairs_12": mean_band(K[:, 12]), "times": ratio_band(K[:, 12], K[:, 8]), "pairs_gain": gap_band(K[:, 12], K[:, 8])}
    out["by_edit"] = {}
    for k, kw in (("weak_only", dict(powers=(.2,) * 3)), ("strong_only", dict(powers=(.5,) * 3)), ("same_effect", dict(power_sd=0)), ("effect_spread_08", dict(power_sd=.8))):
        G = found_by_line(**kw); out["by_edit"][k] = {"found_8_pct": pct(mean_band(G[:, 8])), "found_12_pct": pct(mean_band(G[:, 12])), "gain_points": pct(gap_band(G[:, 12], G[:, 8]))}
    out["remake"] = {}
    for s in REMAKES:
        c, f = pairs_by_line(s), found_by_line(s)
        out["remake"][str(s)] = {"found_8_pct": 100 * float(f[:, 8].mean()), "found_12_pct": 100 * float(f[:, 12].mean()), "gain_points": 100 * float((f[:, 12] - f[:, 8]).mean()), "pairs_8": float(c[:, 8].mean()), "pairs_12": float(c[:, 12].mean()), "times": float(c[:, 12].mean() / c[:, 8].mean())}
    out["remake_range"] = {k: span([v[k] for v in out["remake"].values()]) for k in next(iter(out["remake"].values()))}
    dump(out, "a3513_main.json")
    B = out["by_line"]
    write(RES / "by_line.csv", [{"line": int(L), **band3("found_pct", r["found_pct"]), **band3("pairs", r["pairs"]), "pairs_min": r["pairs_min_max"][0], "pairs_max": r["pairs_min_max"][1], "per_million_pairs": r["per_million_pairs"], "rule_no_scenes": r["rule_no_scenes"]} for L, r in B.items()])
    write(RES / "by_place.csv", [{"place": k, **band3("pairs_8", r["pairs_8"]), **band3("pairs_12", r["pairs_12"]), **band3("times", r["times"])} for k, r in [("main", {"pairs_8": B["8"]["pairs"], "pairs_12": B["12"]["pairs"], "times": out["main"]["pairs_times"]})] + [(k, r) for k, r in out["by_place"].items() if k != "no_scenes_rule"]])
    write(DATA / "runs_by_line.csv", [{"run": r + 1, **{f"found_pct_{L}": 100 * float(F[r, L]) for L in (8, 10, 12, 14, 16)}, **{f"pairs_{L}": int(C[r, L]) for L in (8, 10, 12, 14, 16)}} for r in range(RUNS)])

    # 図1：線ごとの2つの数
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.8)); Ls = list(range(4, 17)); y = [B[str(L)]["found_pct"][0] for L in Ls]
    a.plot(Ls, y, "-o", color=BLUE, lw=2, ms=6, label="拾えた割合"); a.set(ylim=(0, 105), xlabel="同じとみなす線（違いが何個以内か）", ylabel="直した写真を拾えた割合（%）"); a.set_title("拾えた割合は、だんだん伸びなくなる")
    Lp = [L for L in Ls if L >= 6]; z = [B[str(L)]["pairs"][0] for L in Lp]
    b.plot(Lp, z, "-o", color=ORANGE, lw=2, ms=6, label="別の写真の組"); b.set_yscale("log"); b.set(ylim=(.03, 6000), xlabel="同じとみなす線（違いが何個以内か）", ylabel="組の数（1回あたり。目盛りは10倍ごと）"); b.set_title("別の写真の組は、伸びが止まらない")
    b.set_yticks([.1, 1, 10, 100, 1000]); b.set_yticklabels(["0.1", "1", "10", "100", "1,000"]); b.minorticks_off()
    for L in (8, 12):
        for ax in (a, b): ax.axvline(L, color=INK, lw=1, ls=":")
        a.text(L + .25, B[str(L)]["found_pct"][0] - 8, t(B[str(L)]["found_pct"][0]) + "%", fontsize=11); b.text(L + .25, B[str(L)]["pairs"][0] * .5, t(B[str(L)]["pairs"][0], 2 if L == 8 else 1) + "組", fontsize=11)
    a.set_xticks(range(4, 17, 2)); b.set_xticks(range(6, 17, 2)); a.legend(frameon=False, loc="lower right"); b.legend(frameon=False, loc="lower right"); fig.tight_layout()
    save(fig, "a3513_by_line.png", SRC + "。4,000枚・20回の平均。点線は線8個と12個")

    # 図2：2個広げるごとの増え
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.8)); nm = ["8→10", "10→12", "12→14", "14→16"]; S = list(out["steps"].values())
    for ax, k, c, nd, lab, u in ((a, "found_gain_points", BLUE, 1, "拾えた割合の増え", "増えた分（ポイント）"), (b, "pairs_gain", ORANGE, 1, "別の写真の組の増え", "増えた組の数（1回あたり）")):
        v = [s[k][0] for s in S]; e = np.hstack([arms(s[k]) for s in S]); ax.bar(nm, v, color=c, width=.6, yerr=e, error_kw=dict(ecolor=INK, lw=1.2, capsize=4), label=lab); top = max(s[k][2] for s in S)
        for i, s in enumerate(S): ax.text(i, s[k][2] + top * .02, t(v[i], nd), ha="center", fontsize=11)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"); ax.set(ylim=(0, top * 1.12), xlabel="線をどこからどこへ広げたか（個）", ylabel=u); ax.legend(frameon=False, loc="upper right" if ax is a else "upper left")
    a.set_title("拾えた割合の増えは、だんだん小さくなる"); b.set_title("別の写真の組の増えは、だんだん大きくなる"); fig.tight_layout()
    save(fig, "a3513_steps.png", SRC + "。20回の平均。細い線は95%の幅")

    # 図3：置き方ごとの倍率
    P = out["by_place"]; rows = [("似た構図なし（式）", [P["no_scenes_rule"]["times"]] * 3, GRAY, P["no_scenes_rule"]), ("組の中の近さ 0.2〜0.5", P["near_02_05"]["times"], ORANGE, P["near_02_05"]), ("組に入る写真 3割", P["share_30"]["times"], ORANGE, P["share_30"]), ("主な場（近さ0.2〜0.6・6割・平均12枚）", out["main"]["pairs_times"], ORANGE, {"pairs_8": B["8"]["pairs"], "pairs_12": B["12"]["pairs"]}), ("1組 平均30枚", P["per_group_30"]["times"], ORANGE, P["per_group_30"]), ("組に入る写真 9割", P["share_90"]["times"], ORANGE, P["share_90"]), ("組の中の近さ 0.2〜0.7", P["near_02_07"]["times"], ORANGE, P["near_02_07"])]
    fig, ax = plt.subplots(figsize=(10, 4.8)); one = lambda v: v[0] if isinstance(v, (list, tuple)) else v
    for i, (n, v, c, r) in enumerate(rows[::-1]):
        ax.plot([v[1], v[2]], [i, i], color=INK, lw=1.2); ax.plot(v[0], i, "D" if c == GRAY else "o", color=c, ms=10, label={0: "数えた値", 6: "式の値"}.get(i))
        ax.text(v[2] * 1.12, i, f"{t(v[0])}倍（{t(one(r['pairs_8']), 4 if c == GRAY else 2)}→{t(one(r['pairs_12']), 2)}組）", va="center", fontsize=10.5)
    ax.set_xscale("log"); ax.set(xlim=(10, 5000), ylim=(-.6, 6.6), xlabel="線を8個から12個に広げたときの、別の写真の組の倍率（目盛りは10倍ごと）"); ax.set_xticks([10, 100, 1000]); ax.set_xticklabels(["10倍", "100倍", "1,000倍"]); ax.minorticks_off()
    ax.set_yticks(range(7)); ax.set_yticklabels([r[0] for r in rows[::-1]]); ax.legend(frameon=False, loc="lower right"); ax.set_title("同じ8個→12個でも、似た構図の置き方で倍率は大きく動く")
    save(fig, "a3513_times_by_place.png", SRC + "。細い線は95%の幅（式の値には付けない）")


if __name__ == "__main__":
    main()
