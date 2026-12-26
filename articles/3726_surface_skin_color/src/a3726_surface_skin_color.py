"""3726 表の薄い皮（断面の上の端から厚さ1%）の色の割合は、本当の割合と何ポイント違うか（粘土のこね混ぜ）

共通の場（場の種3717）の粘土200個。この場面だけの乱数は引かない。"""
import csv
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の粘土の断面（乱数の種 3717）"
BASE = dict(seed=FIELD_SEED, runs=RUNS, grains=GRAINS, low=LOW, high=HIGH, style="fold", side=SIDE, sides=False)
SETTINGS = {"切って重ねる": dict(style="cut"), "折る場所3〜7割": dict(low=.3, high=.7), "折る場所4.5〜5.5割": dict(low=.45, high=.55),
            "折る側でたらめ": dict(sides=True), "64区画": dict(side=8), "144区画": dict(side=12)}
REMAKE = [371701, 371702, 371703, 371704, 371705]
OTHER, MANY = 371706, 2000      # 別の種で、くり返しを10倍にした確かめ


class Clay:
    """決まりを1つ変えた場。C は折る場所［粘土×回目］、S は左右逆に置くか"""
    def __init__(self, **change):
        self.o = o = dict(BASE, **change)
        self.C = draw_places(o["seed"], o["runs"], o["low"], o["high"])
        self.S = draw_sides(o["seed"], o["runs"]) if o["sides"] else None
        self.R = range(o["runs"])

    def grains(self, r):
        return draw_grains(r, self.o["seed"], self.o["grains"])

    def fold(self, x, y, r, k, c=None):
        """r 番目の粘土の k+1 回目"""
        if self.S is not None and self.S[r, k]:
            x = 1 - x
        return fold(x, y, self.C[r, k] if c is None else c, self.o["style"])

    def mura(self, x, y):
        return unevenness(counts(x, y, self.o["side"]))


# ---- 粒を使わない数え方：色の付いた長方形（左・右・下・上）を、折る所で切り分けて動かす ----
def box_fold(b, c):
    d = 1 - c
    p, q = b[b[:, 0] < c], b[b[:, 1] > c]
    lo = np.maximum(q[:, 0], c)
    return np.concatenate([np.column_stack([p[:, 0] / c, np.minimum(p[:, 1], c) / c, c * p[:, 2], c * p[:, 3]]),
                           np.column_stack([(1 - q[:, 1]) / d, (1 - lo) / d, c + d * (1 - q[:, 3]), c + d * (1 - q[:, 2])])])


def overlap(lo, hi, cuts):
    return np.clip(np.minimum(hi[:, None], cuts[1:]) - np.maximum(lo[:, None], cuts[:-1]), 0, None)


def box_shares(b, side=SIDE):
    """区画ごとの色の割合［縦×横］"""
    e = np.arange(side + 1) / side
    return np.einsum("ni,nj->ij", overlap(b[:, 2], b[:, 3], e), overlap(b[:, 0], b[:, 1], e)) * side * side


def box_mura(b, side=SIDE):
    p = box_shares(b, side)
    return float(p.std() / p.mean())


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r.values()])


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def span(v):
    return [float(min(v)), float(max(v))]


def say(*a):
    print(*a, f"({time.process_time():.0f}秒)", flush=True)


FOLDS = range(1, 11)
SKINS = (.01, .005, .02, .05)


def skin(w, folds=FOLDS, thick=(.01,)):
    """表の皮（上の端から厚さ thick）の色の割合［厚さ×粘土×回目］"""
    A = np.zeros((len(thick), len(w.R), len(folds)))
    for r in w.R:
        x, y = w.grains(r)
        for k in range(max(folds)):
            x, y = w.fold(x, y, r, k)
            if k + 1 in folds:
                for j, t in enumerate(thick):
                    A[j, r, list(folds).index(k + 1)] = (y >= 1 - t).sum() * .5 / len(x) / t
    return A


def far(a):
    return abs(a - .5) > .1


def info(a):
    return {"mean": mean_band(a), "p10": float(q_inv(a, .1)), "p90": float(q_inv(a, .9)), "far_share": float(far(a).mean()), "far_count": int(far(a).sum()), "min": float(a.min()), "max": float(a.max())}


def by_boxes(seed, runs, thick=.01):
    C = draw_places(seed, runs); A = np.zeros((runs, 10)); cut = np.array([1 - thick, 1])
    for r in range(runs):
        b = np.array([[0, .5, 0, 1.]])
        for k in range(10):
            b = box_fold(b, C[r, k])
            A[r, k] = ((b[:, 1] - b[:, 0]) * overlap(b[:, 2], b[:, 3], cut)[:, 0]).sum() / thick
    return A


def main():
    out = start(); say("場の確かめ", out["field_check"]["all_equal"])
    w = Clay(); T = skin(w, thick=SKINS); A = T[0]
    out["main"] = {str(k): info(A[:, k - 1]) for k in FOLDS}
    out["skin_thickness"] = {str(t): {str(k): mean_band(T[j, :, k - 1]) for k in FOLDS} for j, t in enumerate(SKINS)}
    say("主な値")
    rows = []
    def add(name, kind, a6, a8, a10):
        i6, i8, i10 = info(a6), info(a8), info(a10)
        rows.append({"case": name, "kind": kind, "mean_6": i6["mean"][0], "p10_6": i6["p10"], "p90_6": i6["p90"], "far_6": i6["far_share"], "mean_8": i8["mean"][0], "low_8": i8["mean"][1], "high_8": i8["mean"][2],
                     "p10_8": i8["p10"], "p90_8": i8["p90"], "far_8": i8["far_share"], "mean_10": i10["mean"][0], "far_10": i10["far_share"]})
    add("主な置き方", "主", A[:, 5], A[:, 7], A[:, 9])
    cutted = None
    for name, ch in SETTINGS.items():
        if "side" in ch: continue            # 区画を使わないので、区画の数では変わらない
        a = skin(Clay(**ch))[0]; add(name, "場の決まり", a[:, 5], a[:, 7], a[:, 9]); say(name)
        if name == "切って重ねる": cutted = a
    out["cut"] = {str(k): info(cutted[:, k - 1]) for k in FOLDS}
    R = []
    for s in REMAKE:
        a = skin(Clay(seed=s), (6, 8, 10))[0]; R.append(a); add(f"作り直し（種 {s}）", "作り直し", *a.T); say(s)
    out["remake_range"] = {"mean_6": span([a[:, 0].mean() for a in R]), "mean_8": span([a[:, 1].mean() for a in R]), "far_8": span([far(a[:, 1]).mean() for a in R]), "far_10": span([far(a[:, 2]).mean() for a in R]),
                           "far_count_6_of_1000": int(sum(far(a[:, 0]).sum() for a in R))}
    for g in (50_000, 200_000):
        add(f"粒{g // 10_000}万個", "粒の数", *skin(Clay(grains=g), (6, 8, 10))[0].T); say(g)
    N = by_boxes(FIELD_SEED, RUNS); add("粒を使わない数え方（同じ200個）", "粒なし", N[:, 5], N[:, 7], N[:, 9])
    out["no_grains_200"] = {str(k): info(N[:, k - 1]) for k in FOLDS}
    M = by_boxes(OTHER, MANY); add("粒を使わない数え方（別の種・2,000個）", "粒なし", M[:, 5], M[:, 7], M[:, 9])
    out["no_grains_other_seed_2000"] = {str(k): info(M[:, k - 1]) for k in FOLDS}
    e = 1.96 * np.sqrt(np.mean(far(M[:, 7])) * (1 - np.mean(far(M[:, 7]))) / MANY)
    out["far_8_of_2000"] = [float(far(M[:, 7]).mean()), float(far(M[:, 7]).mean() - e), float(far(M[:, 7]).mean() + e)]
    p = far(A[:, 7]).mean(); e = 1.96 * np.sqrt(p * (1 - p) / RUNS); out["far_8_main_band"] = [float(p), float(p - e), float(p + e)]
    out["grains_vs_none_max_gap_mean"] = float(abs(A.mean(0) - N.mean(0)).max())
    x, y = w.grains(0)                       # 1粒ずつ動かす別の作り（1個目・8回）
    hit = 0
    for a, b in zip(x.tolist(), y.tolist()):
        for c in w.C[0, :8].tolist():
            a, b = (a / c, c * b) if a < c else ((1 - a) / (1 - c), c + (1 - c) * (1 - b))
        hit += b >= .99
    out["one_by_one_clay1_fold8"] = {"grains_in_skin": hit, "same": hit * .5 / GRAINS / .01 == A[0, 7]}
    out["cases"] = rows
    write_csv(RES / "cases.csv", rows)
    write_csv(RES / "by_fold.csv", [{"folds": k, "mean": A[:, k - 1].mean(), "p10": out["main"][str(k)]["p10"], "p90": out["main"][str(k)]["p90"], "far_share": out["main"][str(k)]["far_share"], "mean_cut": cutted[:, k - 1].mean(),
                                       **{f"mean_skin_{t * 100:g}pct": T[j, :, k - 1].mean() for j, t in enumerate(SKINS) if j}} for k in FOLDS])
    write_csv(DATA / "clays.csv", [{"clay": r + 1} | {f"skin_{k}": A[r, k - 1] for k in FOLDS} for r in w.R])

    # 図1
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); X = np.array(FOLDS)
    for k in FOLDS:
        ax.plot(k + np.linspace(-.22, .22, RUNS), 100 * A[:, k - 1], ".", color=LIGHT, ms=4, label="粘土1個ずつ（200個）" if k == 1 else None)
    ax.plot(X, 100 * A.mean(0), "o-", color=BLUE, lw=2, label="平均（折って重ねる）"); ax.plot(X, 100 * cutted.mean(0), "s-", color=BROWN, lw=2, label="平均（切って重ねる）")
    ax.axhline(50, color=INK, ls=":", lw=1.4, label="中まで入れた本当の割合 50%")
    ax.set_xticks(X); ax.set_xlabel("折った回数"); ax.set_ylabel("表の皮（厚さ1%）の色の割合（%）"); ax.set_ylim(-3, 140); ax.set_yticks(range(0, 101, 20))
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper left"); ax.set_title("この場の表の皮は6回目でもほぼ色だけ。切って重ねると白に寄る")
    save(fig, "a3726_skin_by_fold.png", SRC + "。皮に入る粒の数のばらつきで、100%を少し超える点がある")

    # 図2
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True); edges = np.arange(0, 101, 5)
    for a, k in zip(axes, (8, 10)):
        v = 100 * A[:, k - 1]; a.hist(v, bins=edges, color=LIGHT, ec="white")
        a.axvline(50, color=INK, ls=":", lw=1.5, label="本当の割合 50%")
        a.axvline(v.mean(), color=BLUE, lw=2, label="200個の平均"); a.axvline(40, color=INK, lw=.9); a.axvline(60, color=INK, lw=.9, label="10ポイント違う所")
        a.set_title(f"{k}回目：10ポイントより大きく違う粘土は{round_half_up(100 * far(A[:, k - 1]).mean(), 1)}%", fontsize=11); a.set_xlabel("表の皮の色の割合（%）"); a.set_xlim(0, 100)
    axes[0].set_ylabel("粘土の数（200個のうち）"); axes[0].set_ylim(0, 60); fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.04))
    fig.suptitle("平均は50%に近くても、1個ずつは外れている（この場）", y=1.09)
    save(fig, "a3726_each_clay.png", SRC)

    # 図3
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for (j, t), ls, mk in zip(((3, .05), (2, .02), (0, .01), (1, .005)), ("--", "-.", "-", ":"), "^Dos"):
        ax.plot(X, 100 * T[j].mean(0), mk + ls, color=BLUE, lw=2.4 if j == 0 else 1.5, ms=6, mfc=BLUE if j == 0 else "white", label=f"皮の厚さ{t * 100:g}%" + ("（主な置き方）" if j == 0 else ""))
    ax.axhline(50, color=INK, ls=":", lw=1.2); ax.text(2.3, 52, "本当の割合 50%", fontsize=9.5)
    ax.set_xticks(X); ax.set_xlabel("折った回数"); ax.set_ylabel("表の皮の色の割合の平均（%）"); ax.set_ylim(0, 108); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("皮を半分に薄く見ると、色が落ちるのが1回ほど遅れる")
    save(fig, "a3726_skin_thickness.png", SRC)
    with open(RES / "a3726_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda v: v.item())
    say("終わり")


if __name__ == "__main__":
    main()
