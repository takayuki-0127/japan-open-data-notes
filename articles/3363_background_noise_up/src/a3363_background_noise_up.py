"""3363 線を−45に決めたまま、録音の背景の雑音が−55から−50に上がると、切れる無音は何%から何%に落ちるのか？（無音の切り取り）

共通の場（場の種3357）を使う。線−45・最短0.2秒・残す長さ0秒。雑音の平均だけを変え、同じ録音で対にして比べる。場面の乱数は使わない。
"""
import csv, json
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

SRC = "出典：作成者が置いた架空の録音（乱数の種 3357）"
REMAKES = (335701, 335702, 335703, 335704, 335705)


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


def pc(band):
    """割合を%にする。0より下と100より上は止める"""
    return [min(max(100 * v, 0.0), 100.0) for v in band]


def pt(band): return [100 * v for v in band]


def share(F, C, key="rest"):
    """切れた無音の割合（rest）・話を切る割合（talk）と幅。%"""
    T = tally(F, C); return pc(ratio_band(T[key + "_cut"], T[key]))


def differ(F, C, D, key="rest"):
    """C の割合 − D の割合と幅。ポイント"""
    a, b = tally(F, C), tally(F, D); return pt(gap_band(a[key + "_cut"], a[key], b[key + "_cut"], b[key]))


def both(F, C): return {"rest": share(F, C), "talk": share(F, C, "talk"), "times": int(C["times"].sum())}


def span(rows, key):
    v = [r[key] for r in rows]; return [min(v), max(v)]


def band_lines(ax, x, B, across=False):
    B = np.array(B); (ax.hlines if across else ax.vlines)(x, B[:, 1], B[:, 2], color=INK, lw=1.1, zorder=5)


def talk_ground(ax, F, r, lo, hi):
    """見本図の背景：話の区間をうすい青で塗る"""
    for g in range(0, F["size"].shape[1], 2):
        a, b = max(F["begin"][r, g], lo), min(F["stop"][r, g], hi)
        if a < b: ax.axvspan(a / 100, b / 100, color=LIGHT, alpha=.45, lw=0)


def cut_ribbon(ax, F, C, r, lo, hi, y, h):
    """切る所の帯：無音は青、話は橙"""
    m, k = C["mask"][r, lo:hi], F["kind"][r, lo:hi]
    for on, col in ((m & (k == 2), BLUE), (m & (k == 1), ORANGE)):
        d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)): ax.add_patch(plt.Rectangle(((lo + a) / 100, y), (b - a) / 100, h, color=col, lw=0))


SAMPLE = [Line2D([], [], color=INK, lw=.9, label="音量"), Line2D([], [], color=INK, ls=":", label="線"), Patch(fc=LIGHT, alpha=.45, label="話の区間"), Patch(fc=BLUE, label="切れた無音"), Patch(fc=ORANGE, label="切られた話")]

STEPS = (-60, -57, -55, -54, -53, -52, -51, -50, -49, -48, -47, -46, -45)


def by_rest(F, C):
    """無音の区間5,000を、まるごと切れた・一部だけ切れた・まったく切れないに分けた数。%"""
    M = np.cumsum(np.pad(C["mask"], ((0, 0), (1, 0))), 1); i = np.arange(len(F["kind"]))[:, None]; n = M[i, F["stop"][:, 1::2]] - M[i, F["begin"][:, 1::2]]; L = F["size"][:, 1::2]
    return {"whole": float(100 * (n == L).mean()), "part": float(100 * ((n > 0) & (n < L)).mean()), "none": float(100 * (n == 0).mean())}


def compare(F, kw=None, **k):
    """雑音−55と−50の、切れた無音の割合と、落ちる大きさ"""
    A, B = (cut(F, level(F, noise=n, **(kw or {})), **k) for n in (-55, -50))
    return {"at55": share(F, A), "at50": share(F, B), "drop": [0.0 - v for v in np.array(differ(F, B, A))[[0, 2, 1]].tolist()]}


def main():
    out = checked(); F = make_field(); A, B = (cut(F, level(F, noise=n)) for n in (-55, -50))
    out["main"] = {**compare(F), "talk55": share(F, A, "talk"), "talk50": share(F, B, "talk"), "talk_diff": differ(F, B, A, "talk"), "times55": int(A["times"].sum()), "times50": int(B["times"].sum())}
    out["by_noise"] = []
    for n in STEPS:
        x = level(F, noise=n); C = cut(F, x); r = F["kind"] == 2; out["by_noise"].append({"noise": n, **both(F, C), "over_line_pct": float(100 * (x[r] >= LINE).mean()), **by_rest(F, C)})
    Z = {r["noise"]: r["rest"][0] for r in out["by_noise"]}; out["five_up"] = {f"−{-a}→−{-b}": Z[a] - Z[b] for a, b in ((-60, -55), (-55, -50), (-50, -45))}
    out["same_gap"] = {"雑音−50・線−45": share(F, B), "雑音−55・線−50": share(F, cut(F, level(F), -50)), "差": differ(F, B, cut(F, level(F), -50))}
    P = {"主": compare(F)}
    for sd in (1, 2, 5): P[f"ばらつき{sd}"] = compare(F, dict(noise_sd=sd))
    for t in (.5, .9): P[f"雑音がつながる{t}"] = compare(make_field(noise_tie=t))
    for ln in (-50, -40, -35): P[f"線−{-ln}"] = compare(F, line=ln)
    for m in (10, 50): P[f"最短{m / 100:g}秒"] = compare(F, shortest=m)
    for nm, kw in (("無音が短い（0.3秒）", dict(rest_mid=.3)), ("無音が長い（1秒）", dict(rest_mid=1.))): P[nm] = compare(make_field(**kw))
    out["by_place"] = P; out["remake"] = [{"seed": s, **{k: v[0] for k, v in compare(make_field(s)).items()}} for s in REMAKES]
    out["remake_span"] = {k: span(out["remake"], k) for k in ("at55", "at50", "drop")}
    dump(out, "a3363_main.json")
    write(RES / "by_place.csv", [{"place": nm, **{f"{k}_{t}": v[i] for k, v in r.items() for i, t in enumerate(("value", "low", "high"))}} for nm, r in P.items()])
    write(DATA / "by_noise.csv", [{"noise": r["noise"], "rest_cut_pct": r["rest"][0], "rest_low": r["rest"][1], "rest_high": r["rest"][2], "talk_cut_pct": r["talk"][0], "times": r["times"], "over_line_pct": r["over_line_pct"], "whole_pct": r["whole"], "part_pct": r["part"], "none_pct": r["none"]} for r in out["by_noise"]])

    # 図1：雑音の平均ごと
    S = out["by_noise"]; X = [r["noise"] for r in S]; fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for ax, V, col, t, top in ((axs[0], [r["rest"] for r in S], BLUE, "切れた無音（時間の割合、%）", 112), (axs[1], [r["talk"] for r in S], ORANGE, "話を切る割合（%）", 3.8), (axs[2], [[r["times"]] * 3 for r in S], GREEN, "切る回数（200本の合計）", 7800)):
        ax.plot(X, [v[0] for v in V], "o-", color=col, ms=5, label="線−45で数えた値")
        if col != GREEN: band_lines(ax, X, V)
        for n, dx, ha in ((-55, 0, "center"), (-50, .35, "left")):
            v = V[X.index(n)][0]; ax.text(n + dx, v + top * .03, f"{v:,.0f}" if col == GREEN else f"{v:.2f}", ha=ha, fontsize=9.5)
        ax.axvline(LINE, color=INK, ls=":", lw=1); ax.set(xlabel="背景の雑音の平均（デシベル）", ylabel=t, ylim=(0, top), xlim=(-61, -44.4)); ax.set_xticks([-60, -55, -50, -45], ["−60", "−55", "−50", "−45"])
    axs[0].legend(frameon=False, fontsize=9, loc="lower left"); axs[1].legend(frameon=False, fontsize=9, loc="lower left"); axs[2].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("雑音が線に近づくと、無音はある所から急に切れなくなる。回数は先に増える", fontsize=13); save(fig, "a3363_by_noise.png", SRC + "。録音200本、最短0.2秒、残さない、雑音のばらつき3。縦の点線は線の高さ−45")

    # 図2：見本
    r = 0; lo, hi = int(F["stop"][r, 0]) - 30, int(F["begin"][r, 2]) + 30; t = np.arange(lo, hi); fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, n, C in ((axs[0], -55, A), (axs[1], -50, B)):
        talk_ground(ax, F, r, lo, hi); ax.plot(t / 100, level(F, noise=n)[r, lo:hi], color=INK, lw=.9); ax.axhline(LINE, color=INK, ls=":"); cut_ribbon(ax, F, C, r, lo, hi, -74, 5)
        ax.set(xlim=(lo / 100, (hi - 1) / 100), ylim=(-76, 0), xlabel="録音の頭からの時間（秒）", title=f"背景の雑音の平均−{-n}")
    axs[0].set_ylabel("音量（デシベル）"); fig.legend(handles=SAMPLE, frameon=False, fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(.5, .96)); fig.suptitle("雑音が上がると、線を越える点で無音が短く分かれる", fontsize=13, y=1.02); fig.subplots_adjust(top=.82); save(fig, "a3363_sample.png", SRC + "。1本目の、はじめの無音のまわり。線−45、最短0.2秒")

    # 図3：置き方ごと
    ks = ["主", "ばらつき1", "ばらつき2", "ばらつき5", "雑音がつながる0.9", "線−40", "線−50", "最短0.1秒", "最短0.5秒"]; Y = np.arange(len(ks))[::-1]; fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.barh(Y + .2, [P[k]["at55"][0] for k in ks], height=.38, color=BLUE, label="雑音−55"); ax.barh(Y - .2, [P[k]["at50"][0] for k in ks], height=.38, color="white", edgecolor=BLUE, hatch="///", label="雑音−50"); band_lines(ax, Y + .2, [P[k]["at55"] for k in ks], True); band_lines(ax, Y - .2, [P[k]["at50"] for k in ks], True)
    for y, k in zip(Y, ks):
        for d, q in ((.2, "at55"), (-.2, "at50")): ax.text(P[k][q][2] + 1, y + d, f"{round_half_up(P[k][q][0], 2):g}", va="center", fontsize=8.5)
    ax.set_yticks(Y, ks); ax.set(xlabel="切れた無音（時間の割合、%）", xlim=(0, 112)); ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1)); ax.set_title("同じ5上がっても、落ち方は置き方で大きく違う", pad=28); save(fig, "a3363_by_place.png", SRC + "。録音200本。書いていないものは線−45、最短0.2秒、雑音のばらつき3")


if __name__ == "__main__":
    main()
