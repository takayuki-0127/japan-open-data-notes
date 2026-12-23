"""3514 似た構図の写真がまざる4,000枚では、64個の印が互いに関わりのない4,000枚より、違い12個以内の別の写真の組は何倍多いのか？（同じ写真探し）

共通の場（場の種3513）を使う。場面の乱数は使わない。割る数は、互いに関わりのない写真の組の数の式の値。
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


LS = (8, 10, 12, 14, 16, 18, 20)


def rule(L): return chance(L) * ALL


def main():
    out = checked(); C, N = pairs_by_line(), pairs_by_line(share=0)
    out["by_line"] = {str(L): {"pairs": mean_band(C[:, L]), "pairs_min_max": span(C[:, L]), "rule_no_scenes": rule(L), "times_of_rule": [v / rule(L) for v in mean_band(C[:, L])], "counted_no_scenes": mean_band(N[:, L]), "more_pairs": float(C[:, L].mean() - rule(L))} for L in LS}
    out["main"] = out["by_line"]["12"]
    # 線以内の組のうち、同じ構図の組どうしの割合と、多い方から20の構図が占める割合
    same, top = [], []
    for r in range(RUNS):
        X, g = make_photos(r); i, j, d = near_pairs(pack(X), max(LS)); k = (g[i] == g[j]) & (g[i] >= 0)
        same.append([[(k & (d <= L)).sum(), (d <= L).sum()] for L in LS]); c = np.sort(np.bincount(g[i][k & (d <= 12)], minlength=200))[::-1]; top.append(c[:20].sum() / c.sum())
    same = np.array(same, float)
    out["same_scene"] = {str(L): {"same_scene_pairs": mean_band(same[:, q, 0]), "other_pairs": mean_band(same[:, q, 1] - same[:, q, 0]), "same_scene_pct": pct(mean_band(same[:, q, 0] / np.maximum(same[:, q, 1], 1)))} for q, L in enumerate(LS) if L >= 10}
    out["top20_scenes_pct_line12"] = pct(mean_band(top))
    out["by_place_line12"] = {}
    for k, kw in (("share_10", dict(share=.1)), ("share_30", dict(share=.3)), ("share_90", dict(share=.9)), ("near_02_04", dict(near=(.2, .4))), ("near_02_05", dict(near=(.2, .5))), ("near_02_07", dict(near=(.2, .7))), ("near_all_04", dict(near=(.4, .4))), ("per_group_6", dict(per_group=6)), ("per_group_30", dict(per_group=30)), ("same_size", dict(size_sd=0))):
        b = mean_band(pairs_by_line(**kw)[:, 12]); out["by_place_line12"][k] = {"pairs": b, "times_of_rule": [v / rule(12) for v in b]}
    out["remake"] = {}; more = [N[:, [12, 14, 16]]]
    for s in REMAKES:
        c = pairs_by_line(s); more.append(pairs_by_line(s, share=0)[:, [12, 14, 16]])
        out["remake"][str(s)] = {**{f"pairs_{L}": float(c[:, L].mean()) for L in (12, 16)}, **{f"times_{L}": float(c[:, L].mean() / rule(L)) for L in (12, 16)}}
    out["remake_range"] = {k: span([v[k] for v in out["remake"].values()]) for k in next(iter(out["remake"].values()))}
    more = np.concatenate(more); out["no_scenes_120_runs"] = {str(L): {"counted": mean_band(more[:, q]), "rule": rule(L)} for q, L in enumerate((12, 14, 16))}
    dump(out, "a3514_main.json"); B = out["by_line"]
    write(RES / "by_line.csv", [{"line": int(L), **band3("pairs", r["pairs"]), "rule_no_scenes": r["rule_no_scenes"], **band3("times_of_rule", r["times_of_rule"]), **band3("counted_no_scenes", r["counted_no_scenes"])} for L, r in B.items()])
    write(RES / "by_place.csv", [{"place": k, **band3("pairs_12", r["pairs"]), **band3("times_of_rule", r["times_of_rule"])} for k, r in [("main", out["main"])] + list(out["by_place_line12"].items())])
    write(DATA / "runs_pairs.csv", [{"run": r + 1, **{f"scenes_{L}": int(C[r, L]) for L in LS}, **{f"no_scenes_{L}": int(N[r, L]) for L in LS}} for r in range(RUNS)])

    # 図1：線ごとの組の数
    fig, ax = plt.subplots(figsize=(9.5, 5.2)); y, z = [B[str(L)]["pairs"][0] for L in LS], [B[str(L)]["rule_no_scenes"] for L in LS]
    ax.plot(LS, y, "-o", color=ORANGE, lw=2, ms=8, label="似た構図の写真がまざる4,000枚（数えた値）"); ax.plot(LS, z, "--D", color=GRAY, lw=2, ms=7, label="互いに関わりのない4,000枚（式の値）")
    ax.plot([12, 12], [z[2] * 1.35, y[2] / 1.35], color=INK, lw=1.2); ax.text(12.2, 13, t(B["12"]["times_of_rule"][0], 1) + "倍", fontsize=12); ax.text(12.15, y[2] * .62, t(y[2]) + "組", fontsize=10.5, va="top"); ax.text(12.25, z[2] * .62, t(z[2], 2) + "組", fontsize=10.5, va="top")
    ax.set_yscale("log"); ax.set_yticks([.01, 1, 100, 10000]); ax.set_yticklabels(["0.01", "1", "100", "1万"]); ax.minorticks_off(); ax.set_xticks(LS); ax.set(ylim=(.001, 60000), xlabel="同じとみなす線（違いが何個以内か）", ylabel="別の写真の組（1回あたり。目盛りは100倍ごと）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("似た構図がまざると、狭い線ほど式の見込みから大きく離れる")
    save(fig, "a3514_by_line.png", SRC + "。20回の平均")

    # 図2：組の中身
    fig, ax = plt.subplots(figsize=(9.5, 5)); S = out["same_scene"]; k = list(S); v = np.array([S[L]["same_scene_pct"][0] for L in k])
    ax.bar(k, v, color=ORANGE, width=.62, label="同じ構図の組に入る写真どうし"); ax.bar(k, 100 - v, bottom=v, color="white", edgecolor=ORANGE, hatch="///", width=.62, label="そのほかの写真どうし")
    for i, p in enumerate(v): ax.text(i, p / 2, t(p) + "%", ha="center", va="center", fontsize=11, color=INK)
    for i, L in enumerate(k): ax.text(i, 102, t(B[L]["pairs"][0], 1) + "組", ha="center", fontsize=10)
    ax.set(ylim=(0, 122), xlabel="同じとみなす線（違いが何個以内か）", ylabel="別の写真の組の中身（%）"); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, loc="upper center", ncol=2); ax.set_title("線12個までは、組のほとんどが同じ構図の写真どうし")
    save(fig, "a3514_inside.png", SRC + "。20回の平均。棒の上は1回あたりの組の数")

    # 図3：置き方ごとの倍率
    P = out["by_place_line12"]; rows = [("近さ 0.2〜0.4", "near_02_04"), ("組に入る写真 1割", "share_10"), ("近さ 0.2〜0.5", "near_02_05"), ("組に入る写真 3割", "share_30"), ("1組 平均6枚", "per_group_6"), ("組の大きさが全部同じ", "same_size"), ("主な場", None), ("組に入る写真 9割", "share_90"), ("1組 平均30枚", "per_group_30"), ("近さ 0.2〜0.7", "near_02_07")]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, (n, key) in enumerate(rows[::-1]):
        b = (P[key] if key else out["main"])["times_of_rule"]; ax.plot([b[1], b[2]], [i, i], color=INK, lw=1.2); ax.plot(b[0], i, "o" if key else "s", color=ORANGE, ms=9 if key else 12, label="似た構図の置き方を変えた場" if i == 0 else None if key else "主な場（近さ0.2〜0.6・6割・1組平均12枚）"); ax.text(b[2] * 1.12, i, t(b[0]) + "倍", va="center", fontsize=10.5)
    ax.axvline(1, color=GRAY, lw=1.6, ls="--", label="関わりのない写真の見込み（式＝1倍）"); ax.set_xscale("log"); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1倍", "10倍", "100倍"]); ax.minorticks_off(); ax.set(xlim=(.8, 1000), ylim=(-.6, len(rows) + 1.4), xlabel="線12個での別の写真の組が、式の見込みの何倍か（目盛りは10倍ごと）"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]]); ax.legend(frameon=False, loc="upper right", fontsize=9.5); ax.set_title("同じ線12個でも、似た構図の置き方で倍率は大きく動く")
    save(fig, "a3514_by_place.png", SRC + "。20回の平均。細い線は95%の幅")


if __name__ == "__main__":
    main()
