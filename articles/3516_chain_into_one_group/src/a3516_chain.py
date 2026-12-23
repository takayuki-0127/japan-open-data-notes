"""3516 近い写真を順につないで1つのまとまりにすると、線を12個から16個に広げたとき、いちばん大きいまとまりは何枚から何枚になるのか？（同じ写真探し）

共通の場（場の種3513）のもとの写真だけを使う。主な値は、場の種とほかの5つの種を合わせた120回。場面の乱数は使わない（図の点の左右のずらしだけに 3516 を使う）。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の写真の集まり（乱数の種 3513）"
SRC6 = "出典：作成者が置いた架空の写真の集まり（乱数の種 3513 と 351301〜351305）"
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


LS = (12, 13, 14, 15, 16, 17, 18)


def tops(n, i, j):
    """つながった写真に同じ番号（まとまりの中のいちばん小さい番号）を付ける"""
    top = np.arange(n)
    while True:
        new = top.copy(); np.minimum.at(new, i, top[j]); np.minimum.at(new, j, top[i]); new = new[new]
        if np.array_equal(new, top): return top
        top = new


def biggest(seed=FIELD_SEED, lines=(12, 14, 16, 17, 18), runs=RUNS, copies=False, **kw):
    """返り値［回×線×5］：いちばん大きいまとまりの枚数・2枚以上のまとまりの数・線以内の組の数・
    いちばん大きいまとまりに入る似た構図の組の数・どの組にも入らない写真の枚数"""
    out = []
    for r in range(runs):
        X, g = make_photos(r, seed, **kw); A = pack(X)
        if copies: Y, src, _, _ = make_edits(X, r, seed); A = np.concatenate([A, pack(Y)]); g = np.concatenate([g, g[src]])
        i, j, d = near_pairs(A, max(lines)); row = []
        for L in lines:
            lab = tops(len(A), i[d <= L], j[d <= L]); c = np.bincount(lab, minlength=len(A)); m = lab == c.argmax()
            row.append((c.max(), (c >= 2).sum(), (d <= L).sum(), len(np.unique(g[m & (g >= 0)])), (m & (g < 0)).sum()))
        out.append(row)
    return np.array(out, float)


def spread(v): return {"mean": mean_band(v), "middle": float(q_inv(v, .5)), "tenth": float(q_inv(v, .1)), "ninetieth": float(q_inv(v, .9)), "min_max": span(v)}


def main():
    out = checked(); S = [biggest(s, LS) for s in (FIELD_SEED,) + REMAKES]; B = np.concatenate(S); K = {L: k for k, L in enumerate(LS)}
    out["runs"] = len(B)
    out["by_line"] = {str(L): {**spread(B[:, k, 0]), "mean_by_seed": [float(b[:, k, 0].mean()) for b in S], "groups_of_two_or_more": mean_band(B[:, k, 1]), "pairs": mean_band(B[:, k, 2]), "scenes_in_biggest": mean_band(B[:, k, 3]), "photos_without_scene_in_biggest": mean_band(B[:, k, 4])} for L, k in K.items()}
    out["main"] = {"line_12": out["by_line"]["12"]["mean"], "line_16": out["by_line"]["16"]["mean"], "times_12_16": ratio_band(B[:, K[16], 0], B[:, K[12], 0])}
    out["one_step"] = {f"{a}_{a + 1}": {"biggest_times": ratio_band(B[:, K[a + 1], 0], B[:, K[a], 0]), "pairs_times": ratio_band(B[:, K[a + 1], 2], B[:, K[a], 2])} for a in LS[:-1]}
    out["first_20_runs"] = {str(L): {"biggest": mean_band(S[0][:, k, 0]), "pairs": mean_band(S[0][:, k, 2])} for L, k in K.items()}
    out["remake_range"] = {str(L): span([b[:, k, 0].mean() for b in S[1:]]) for L, k in K.items()}
    H = np.zeros(65); far = []                               # 線16個のいちばん大きいまとまりの中の、全部の組の違い（主の場の20回）
    for r in range(RUNS):
        A = pack(make_photos(r)[0]); i, j, d = near_pairs(A, 16); lab = tops(PHOTOS, i, j); h = pair_counts(A[lab == np.bincount(lab).argmax()]); H += h / h.sum() / RUNS; far.append((h[:17].sum() / h.sum(), h[29:].sum() / h.sum()))
    out["inside_biggest_line16"] = {"within_16_pct": pct(mean_band(np.array(far)[:, 0])), "over_28_pct": pct(mean_band(np.array(far)[:, 1]))}
    out["by_place"] = {}
    for k, kw in (("photos_1000", dict(photos=1000)), ("photos_2000", dict(photos=2000)), ("photos_4000", dict()), ("photos_8000", dict(photos=8000, runs=10)), ("no_scenes", dict(share=0)), ("near_02_05", dict(near=(.2, .5))), ("near_02_07", dict(near=(.2, .7))), ("same_size", dict(size_sd=0)), ("with_edited_photos", dict(copies=True, runs=5))):
        V = biggest(**kw); out["by_place"][k] = {"runs": len(V), **{str(L): {"mean": mean_band(V[:, q, 0]), "min_max": span(V[:, q, 0])} for q, L in enumerate((12, 14, 16, 17, 18))}}
    out["biggest_pct_of_all"] = {str(n): {str(L): 100 * out["by_place"][f"photos_{n}"][str(L)]["mean"][0] / n for L in (12, 14, 16, 17, 18)} for n in (1000, 2000, 4000, 8000)}
    dump(out, "a3516_main.json"); L_ = out["by_line"]
    write(RES / "by_line.csv", [{"line": int(L), **band3("mean", r["mean"]), **{k: r[k] for k in ("middle", "tenth", "ninetieth")}, "min": r["min_max"][0], "max": r["min_max"][1], "seed_low": min(r["mean_by_seed"]), "seed_high": max(r["mean_by_seed"]), "pairs": r["pairs"][0], "scenes_in_biggest": r["scenes_in_biggest"][0]} for L, r in L_.items()])
    write(RES / "by_place.csv", [{"place": k, "runs": r["runs"], "line": int(L), **band3("mean", r[L]["mean"]), "min": r[L]["min_max"][0], "max": r[L]["min_max"][1]} for k, r in out["by_place"].items() for L in ("12", "14", "16", "17", "18")])
    write(DATA / "runs_biggest.csv", [{"seed": s, "run": r + 1, **{f"line_{L}": int(b[r, k, 0]) for L, k in K.items()}} for s, b in zip((FIELD_SEED,) + REMAKES, S) for r in range(RUNS)])
    write(DATA / "differ_inside_biggest_line16.csv", [{"differ": q, "pct": 100 * float(H[q])} for q in range(65)])

    # 図1：線ごとの大きさ
    fig, ax = plt.subplots(figsize=(9.5, 5.4)); m = [L_[str(L)]["mean"][0] for L in LS]
    for L in LS: a, b = L_[str(L)]["min_max"]; ax.plot([L, L], [a, b], color=INK, lw=1.2, label="120回の最小〜最大" if L == 12 else None)
    ax.plot(LS, m, "-o", color=PURPLE, lw=2.4, ms=9, label="平均"); ax.plot(LS, [L_[str(L)]["middle"] for L in LS], "D", mfc="white", mec=PURPLE, ms=7, mew=1.6, label="真ん中の値")
    for L in LS: ax.text(L - .1, L_[str(L)]["mean"][0] + 90, t(L_[str(L)]["mean"][0], 0) + "枚", ha="right" if L > 14 else "center", fontsize=11)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"); ax.set(xlim=(11.4, 18.5), ylim=(0, 4000), xlabel="同じとみなす線（違いが何個以内か）", ylabel="いちばん大きいまとまり（枚。全部で4,000枚）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("線16個まではゆっくり、17個で急に大きくなる")
    save(fig, "a3516_by_line.png", SRC6 + "。4,000枚・120回")

    # 図2：120回それぞれ
    fig, ax = plt.subplots(figsize=(9.5, 5)); R = np.random.default_rng(3516)
    for q, L in enumerate((12, 14, 16, 17)):
        v = B[:, K[L], 0]; ax.plot(q + (R.random(len(v)) - .5) * .5, v, "o", color=PURPLE, alpha=.4, ms=5, mew=0, label="1回の値" if q == 0 else None); md = q_inv(v, .5); ax.plot([q - .33, q + .33], [md, md], color=INK, lw=2, label="真ん中の値" if q == 0 else None); ax.text(q + .36, md, t(md, 0) + "枚", va="center", fontsize=11)
    ax.set_yscale("log"); ax.set_yticks([10, 100, 1000]); ax.set_yticklabels(["10", "100", "1,000"]); ax.minorticks_off(); ax.set_xticks(range(4)); ax.set_xticklabels(["12個", "14個", "16個", "17個"]); ax.set(xlim=(-.5, 3.75), ylim=(3, 3000), xlabel="同じとみなす線", ylabel="いちばん大きいまとまり（枚。目盛りは10倍ごと）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("回ごとの振れが大きく、飛びぬけて大きいまとまりもできる")
    save(fig, "a3516_each_run.png", SRC6 + "。4,000枚・120回")

    # 図3：枚数と線
    fig, ax = plt.subplots(figsize=(9.5, 5.2)); P = out["by_place"]; x = (12, 14, 16, 17, 18)
    for n, ls, mk in ((8000, "--", "s"), (4000, "-", "o"), (2000, "-.", "D"), (1000, ":", "^")):
        v = [out["biggest_pct_of_all"][str(n)][str(L)] for L in x]; ax.plot(x, v, ls=ls, marker=mk, color=PURPLE, lw=2.6 if n == 4000 else 1.8, ms=8, label=f"{n:,}枚", clip_on=False); ax.text(18.1, v[-1], t(v[-1]) + "%", va="center", fontsize=11)
    ax.set_xticks(range(12, 19)); ax.set(xlim=(11.6, 18.8), ylim=(0, 100), xlabel="同じとみなす線（違いが何個以内か）", ylabel="いちばん大きいまとまりに入る写真（全体の%）"); ax.legend(frameon=False, loc="upper left", title="写真の枚数"); ax.set_title("写真が多いほど、狭い線のうちに急に大きくなる")
    save(fig, "a3516_by_photos.png", SRC + "。20回の平均（8,000枚は10回）。線13・15個は数えていない")

    # 図4：まとまりの中の違い
    fig, ax = plt.subplots(figsize=(9.5, 4.6)); q = np.arange(65); ax.bar(q[:17], 100 * H[:17], color=ORANGE, width=.85, label="違い16個以内の組"); ax.bar(q[17:], 100 * H[17:], color="white", edgecolor=ORANGE, hatch="///", width=.85, label="違い17個以上の組"); ax.axvline(16.5, color=INK, lw=1.4, ls=":")
    ax.text(16, 100 * H.max() * .9, "線16個", ha="right", fontsize=11); ax.set(xlim=(4, 44), xlabel="2枚の違い（個）", ylabel="まとまりの中の組の割合（%）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("つないでできたまとまりの中では、ほとんどの組が線の外にある")
    save(fig, "a3516_inside.png", SRC + "。線16個のいちばん大きいまとまり、20回の平均")


if __name__ == "__main__":
    main()
