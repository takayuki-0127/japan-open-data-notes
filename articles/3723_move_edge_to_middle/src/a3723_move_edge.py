"""3723 のばされずに残る端を、1回ごと・3回ごと・6回ごとに真ん中へ移したときのむら（粘土のこね混ぜ）

移す＝断面を真ん中で切り、左右を入れかえて付ける。数えるのは、その回を折り終えて、次に移す前。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (fold_stuck, shift_half, ratio_band, draw_grains, draw_places, draw_sides, counts, unevenness, mean_band, field_check, rounded,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, GRAINS, SIDE, LOW, HIGH, LEFT_HALF, RES, DATA, save,
                    ORANGE, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3723）。架空の粘土の断面200個、乱数の種 3717"
SETTINGS = {"切って重ねる": dict(style="cut"), "折る場所3〜7割": dict(low=.3, high=.7), "折る場所4.5〜5.5割": dict(low=.45, high=.55),
            "折る側でたらめ": dict(sides=True), "64区画": dict(side=8), "144区画": dict(side=12)}
SIZES = {"5万個": dict(grains=50_000), "20万個": dict(grains=200_000)}


class Clay:
    """置き方を1つ決めた場。何も渡さなければ共通の場のまま"""
    def __init__(self, seed=FIELD_SEED, grains=GRAINS, low=LOW, high=HIGH, style="fold", side=SIDE, sides=False):
        self.seed, self.n, self.style, self.side = seed, grains, style, side
        self.places = draw_places(seed, RUNS, low, high)
        self.flip = draw_sides(seed, RUNS) if sides else None

    def grains(self, r, area=LEFT_HALF):
        return draw_grains(r, self.seed, self.n, area)

    def pct(self, x, y, side=None):
        """むら（%）"""
        return 100 * unevenness(counts(x, y, side or self.side))


def checked():
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, [100 * v for v in raw["mean_unevenness_after_1_to_10"]]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


def every_place(f):
    """作り直し5通り・置き方6通り・粒の数2通りを、同じ数え方 f で流す"""
    return ({str(i): f(Clay(seed=FIELD_SEED * 100 + i)) for i in range(1, 6)},
            {n: f(Clay(**kw)) for n, kw in SETTINGS.items()}, {n: f(Clay(**kw)) for n, kw in SIZES.items()})

EDGE = .05
NAMES = {1: "1回ごと", 2: "2回ごと", 3: "3回ごと", 4: "4回ごと", 6: "6回ごと", 0: "移さない"}


def move_edge(w, every=(1, 3, 6, 0), at=(9, 12), edge=EDGE):
    """端 edge が残る粘土を、every 回ごとに真ん中へ移しながら折る。at の回数で、次に移す前に数える［間隔→回数→粘土200個］"""
    out = {e: {t: [] for t in at} for e in every}
    for r in range(RUNS):
        start = w.grains(r)
        for e in every:
            x, y = start
            for k in range(max(at)):
                if w.flip is not None and w.flip[r, k]: x = np.where(x < edge, x, 1 + edge - x)     # 端は左のまま、残りだけ左右逆に置く
                x, y = fold_stuck(x, y, w.places[r, k], edge, w.style)
                if k + 1 in out[e]: out[e][k + 1].append(w.pct(x, y))
                if e and (k + 1) % e == 0: x = shift_half(x)
    return {e: {t: np.array(v) for t, v in d.items()} for e, d in out.items()}


def summary(A):
    """回数ごとに、むら（%）と、移さないときの何倍か"""
    return {str(t): {NAMES[e]: {"pct": mean_band(d[t]), **({"ratio": ratio_band(d[t], A[0][t]), "diff": mean_band(d[t] - A[0][t]), "more_clays": int((d[t] > A[0][t]).sum())} if e else {})} for e, d in A.items()} for t in A[0]}


def main():
    chk, _ = checked(); out = {"field_check": chk}; w = Clay(); folds = tuple(range(1, 13))
    A = move_edge(w, (1, 2, 3, 4, 6, 0), folds); out["by_fold"] = summary(A); out["main"] = out["by_fold"]["9"]
    out["every1_minus_every2_at9"] = mean_band(A[1][9] - A[2][9])
    out["by_edge"] = {f"{100 * e:g}%": summary(move_edge(w, edge=e)) for e in (.02, .1)}
    out["remake"], out["places"], out["grain_numbers"] = every_place(lambda c: summary(move_edge(c)))
    (RES / "a3723_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [("主な場", out["by_fold"])] + [("端" + a, b) for a, b in out["by_edge"].items()] + [("作り直し" + a, b) for a, b in out["remake"].items()] + list(out["places"].items()) + [("粒" + a, b) for a, b in out["grain_numbers"].items()]
    wcsv(RES / "settings.csv", [{"setting": n, "folds": t, "not_moved_pct": v[t]["移さない"]["pct"][0], **{f"every{e}_ratio": v[t][NAMES[e]]["ratio"][0] for e in (1, 3, 6)}, "every6_more_clays": v[t]["6回ごと"]["more_clays"]} for n, v in rows for t in ("9", "12")])
    wcsv(RES / "by_fold.csv", [{"folds": t, **{("not_moved" if not e else f"every{e}") + "_pct": float(A[e][t].mean()) for e in A}} for t in folds])
    wcsv(DATA / "per_clay.csv", [{"clay": r + 1, **{("not_moved" if not e else f"every{e}") + f"_{t}": float(A[e][t][r]) for t in (9, 12) for e in A}} for r in range(RUNS)])
    # ---- 図1：9回と12回 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True); order = (0, 6, 3, 1)
    for ax, t in zip(axes, (9, 12)):
        for i, e in enumerate(order):
            b = mean_band(A[e][t]); ax.bar(i, b[0], width=.6, color=GREEN if e else ORANGE, label={0: "端を移さない", 1: "端を真ん中へ移す"}.get(e))
            ax.errorbar(i, b[0], yerr=err(b), color=INK, lw=1.2, capsize=4); ax.text(i, b[2] + .4, f"{b[0]:.1f}%" + (f"\n（{b[0] / A[0][t].mean():.2f}倍）" if e else ""), ha="center", fontsize=10.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([NAMES[e] for e in order]); ax.set_title(f"{t}回折ったあと", fontsize=12); ax.set_ylim(0, 25)
    axes[0].set_ylabel("むら（%）"); axes[1].legend(frameon=False, loc="upper right"); fig.suptitle("6回ごとに移すほうは、9回では移さないより多く、12回では少ない（この場、端5%）", fontsize=12.5, y=1.0); fig.tight_layout(); save(fig, "a3723_nine_and_twelve.png", SRC + "。細い縦線は平均の幅")
    # ---- 図2：回数ごと ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); ts = range(4, 13)
    ax.plot(ts, [A[0][t].mean() for t in ts], "o-", color=ORANGE, lw=2.2, label="端を移さない")
    for e, m, ls in ((6, "s", "--"), (3, "^", "-."), (1, "D", "-")): ax.plot(ts, [A[e][t].mean() for t in ts], ls=ls, marker=m, color=GREEN, lw=1.8, label=f"{NAMES[e]}に真ん中へ移す")
    ax.axvline(9, color=INK, ls=":", lw=1); ax.text(9.08, 66, "9回", fontsize=10); ax.set_xticks(list(ts)); ax.set_ylim(0, 72); ax.set_xlabel("折った回数"); ax.set_ylabel("むら（%）"); ax.legend(frameon=False)
    ax.set_title("何回目で測るかで、端を移すほうと移さないほうの大小が動く（この場）", fontsize=12); save(fig, "a3723_by_fold.png", SRC + "。端5%、200個の平均")
    # ---- 図3：置き方 ----
    rows = [("共通の場のまま", out["by_fold"], GREEN)] + [(f"残る端を{a}に", b, GRAY) for a, b in out["by_edge"].items()] + [(a, b, GRAY) for a, b in out["places"].items()] + [(f"作り直し{a}", b, GRAY) for a, b in out["remake"].items()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, t in zip(axes, ("9", "12")):
        for e, m in ((1, "D"), (3, "^"), (6, "s")): ax.plot([v[t][NAMES[e]]["ratio"][0] for _, v, _ in rows], range(len(rows)), ls="none", marker=m, color=GRAY, ms=7, label=NAMES[e]); ax.plot(rows[0][1][t][NAMES[e]]["ratio"][0], 0, marker=m, color=GREEN, ms=8)
        ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xlim(0, 1.8); ax.set_xlabel("移さないときの何倍か"); ax.set_title(f"{t}回折ったあと", fontsize=12)
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([n for n, *_ in rows]); axes[0].set_ylim(len(rows) - .5, -.7); axes[1].legend(frameon=False, loc="lower right", title="移す間隔")
    fig.suptitle("置き方を変えたとき（緑は共通の場、灰色は変えた確かめ。1より右は移すほうが多い）", fontsize=12.5, y=1.0); fig.tight_layout(); save(fig, "a3723_places.png", SRC + "（作り直しは 371701〜371705）")


if __name__ == "__main__":
    main()
