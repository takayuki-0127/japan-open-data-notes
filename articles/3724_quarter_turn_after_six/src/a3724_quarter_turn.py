"""3724 6回折ったあとに粘土の向きを直角に変えて3回折るのと、変えずに3回折るのとの、むらの比べ（粘土のこね混ぜ）

折る場所は、変えるほうも変えないほうも同じ乱数。平らな断面を4分の1回す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (fold, quarter_turn, first_below, main_field, ratio_band, draw_grains, draw_places, draw_sides, counts, unevenness, mean_band, field_check, rounded,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, GRAINS, SIDE, LOW, HIGH, LEFT_HALF, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3724）。架空の粘土の断面200個、乱数の種 3717"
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


def turn(w, first=6, then=(3,), other_way=False):
    """first 回折ったあと、向きを変えるほうと変えないほうを、同じ折る場所で折り続ける。返り値：変える前・変えない・変える（%）"""
    before, keep, turned = [], {t: [] for t in then}, {t: [] for t in then}

    def one(x, y, r, k):
        if w.flip is not None and w.flip[r, k]: x = 1 - x
        return fold(x, y, w.places[r, k], w.style)
    for r in range(RUNS):
        x, y = w.grains(r)
        for k in range(first): x, y = one(x, y, r, k)
        before.append(w.pct(x, y)); p, q = (1 - y, x) if other_way else quarter_turn(x, y)
        for k in range(first, first + max(then)):
            x, y = one(x, y, r, k); p, q = one(p, q, r, k)
            if k + 1 - first in keep: keep[k + 1 - first].append(w.pct(x, y)); turned[k + 1 - first].append(w.pct(p, q))
    return np.array(before), {t: np.array(v) for t, v in keep.items()}, {t: np.array(v) for t, v in turned.items()}


def summary(z, t=3):
    c, a, b = z[0], z[1][t], z[2][t]
    return {"before": mean_band(c), "keep": mean_band(a), "turned": mean_band(b), "turned_minus_keep": mean_band(b - a), "turned_over_keep": ratio_band(b, a), "turned_over_before": ratio_band(b, c),
            "turned_not_more_than_keep": int((b <= a).sum()), "turned_not_more_than_before": int((b <= c).sum())}


def main():
    chk, field = checked(); out = {"field_check": chk}; w = Clay(); ts = tuple(range(1, 15)); Z = turn(w, 6, ts); before, keep, turned = Z
    out["main"] = summary(Z); out["after_turn"] = {str(t): {k: v for k, v in summary(Z, t).items() if k != "before"} for t in ts}
    n = first_below(np.column_stack([np.full(RUNS, 100.)] + [turned[t] for t in ts]), 5); out["folds_after_turn_to_5pct"] = {"mean": mean_band(n), "min": int(n.min()), "max": int(n.max()), "never_within_14": int((n < 0).sum())}
    allu = main_field(folds=12); m = first_below(allu); out["folds_to_5pct_without_turn"] = mean_band(m); out["field_by_fold"] = {str(k): float(100 * allu[:, k].mean()) for k in range(13)}
    out["turn_at"] = {str(f): summary(turn(w, f)) for f in (1, 2, 3, 4, 5, 7, 8)}; out["turn_at"]["6"] = out["main"]; out["turn_other_way"] = summary(turn(w, other_way=True))
    out["remake"], out["places"], out["grain_numbers"] = every_place(lambda c: summary(turn(c)))
    show = int(np.flatnonzero(m == 9)[0]); out["clay_in_picture"] = show + 1; out["clay_in_picture_pct"] = [float(before[show]), float(keep[3][show]), float(turned[3][show])]
    (RES / "a3724_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [("主な場", out["main"]), ("反対向きに回す", out["turn_other_way"])] + [(f"{a}回目のあとに変える", out["turn_at"][a]) for a in ("1", "2", "3", "4", "5", "7", "8")] + [("作り直し" + a, b) for a, b in out["remake"].items()] + list(out["places"].items()) + [("粒" + a, b) for a, b in out["grain_numbers"].items()]
    wcsv(RES / "settings.csv", [{"setting": a, **{f"{k}_pct": b[k][0] for k in ("before", "keep", "turned", "turned_minus_keep")}, "turned_over_keep": b["turned_over_keep"][0], "turned_not_more_than_keep": b["turned_not_more_than_keep"]} for a, b in rows])
    wcsv(RES / "after_turn.csv", [{"folds_after": t, "keep_pct": float(keep[t].mean()), "turned_pct": float(turned[t].mean())} for t in ts])
    wcsv(DATA / "per_clay.csv", [{"clay": r + 1, "before_pct": float(before[r]), "keep3_pct": float(keep[3][r]), "turned3_pct": float(turned[3][r]), "folds_after_turn_to_5pct": int(n[r])} for r in range(RUNS)])
    # ---- 図1：回数ごと ----
    fig, ax = plt.subplots(figsize=(9.2, 4.9)); xs = list(range(0, 7)) + [6 + t for t in ts]; ys = [out["field_by_fold"][str(k)] for k in range(7)] + [keep[t].mean() for t in ts]
    ax.plot(xs, ys, "o-", color=BLUE, lw=2.2, ms=5, label="向きを変えずに折り続ける"); ax.plot([6] + [6 + t for t in ts], [before.mean()] + [turned[t].mean() for t in ts], "s-", color=ORANGE, lw=2.2, ms=5.5, label="6回目のあと、直角に向きを変えて折り続ける")
    ax.axvline(6, color=INK, ls=":", lw=1); ax.text(5.9, 3, "ここで向きを\n変える", ha="right", fontsize=10); ax.annotate(f"3回あと {turned[3].mean():.1f}%", (9, turned[3].mean()), xytext=(8, 6), textcoords="offset points", fontsize=10.5); ax.annotate(f"3回あと {keep[3].mean():.1f}%", (9, keep[3].mean()), xytext=(4, 9), textcoords="offset points", fontsize=10.5)
    ax.set_xticks(range(0, 21, 2)); ax.set_xlim(0, 20.3); ax.set_ylim(0, 104); ax.set_xlabel("折った回数の合計"); ax.set_ylabel("むら（%）"); ax.legend(frameon=False); ax.set_title("向きを変えると、むらはいったん戻って大きくなり、3回あとを山に減る（平らな断面のこの場）", fontsize=11.8); save(fig, "a3724_after_turn.png", SRC + "。200個の平均")
    # ---- 図2：断面 ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2)); x, y = w.grains(show); x, y = x[:20000], y[:20000]
    for k in range(6): x, y = fold(x, y, w.places[show, k])
    pics = [(x, y)]; p, q = quarter_turn(x, y)
    for k in range(6, 9): x, y = fold(x, y, w.places[show, k]); p, q = fold(p, q, w.places[show, k])
    pics += [(x, y), (p, q)]
    for ax, (x, y), t, s, v in zip(axes, pics, ("6回折ったところ", "そのまま3回折る", "直角に変えて3回折る"), (BLUE, BLUE, ORANGE), out["clay_in_picture_pct"]):
        ax.plot(x, y, ",", color=INK); ax.set_title(f"{t}　むら{v:.1f}%", fontsize=11.5); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks(np.arange(0, 1.01, .1)); ax.set_yticks(np.arange(0, 1.01, .1)); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(length=2)
        for z in ax.spines.values(): z.set_visible(True); z.set_color(s); z.set_linewidth(1.5)
    fig.suptitle("粘土の断面（黒い点は色の粒、初めの2万粒）：向きを変えて折ると、層が太く戻る", fontsize=12.5, y=1.0); fig.tight_layout(); save(fig, "a3724_section.png", SRC + f"。変えないと9回目に5%を切る粘土のうち番号のいちばん若い{show + 1}個目。外の目盛りは区画の境")
    # ---- 図3：変える時と置き方 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5), gridspec_kw=dict(width_ratios=[1, 1.25])); ax = axes[0]; fs = range(1, 9)
    for k, c, mk, lb in (("turned", ORANGE, "s", "変えて3回折る"), ("keep", BLUE, "o", "変えずに3回折る")): ax.plot(fs, [out["turn_at"][str(f)][k][0] for f in fs], ls="-", marker=mk, color=c, lw=2, label=lb)
    ax.plot(fs, [out["turn_at"][str(f)]["before"][0] for f in fs], color=INK, ls=":", lw=1.4, label="変える直前"); ax.set_ylim(0, 136); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("何回目のあとに向きを変えるか"); ax.set_ylabel("むら（%）"); ax.legend(frameon=False, loc="upper right", fontsize=10); ax.set_title("変える時を替える（どれもそのあと3回）", fontsize=11.5)
    ax = axes[1]; rows = [("共通の場のまま", out["main"], None), ("反対向きに回す", out["turn_other_way"], GRAY)] + [(a, b, GRAY) for a, b in out["places"].items()] + [(f"作り直し{a}", b, GRAY) for a, b in out["remake"].items()]
    for i, (a, b, c) in enumerate(rows): ax.plot(b["keep"][0], i, "o", color=c or BLUE, ms=7); ax.plot(b["turned"][0], i, "s", color=c or ORANGE, ms=7); ax.text(b["turned"][0] + 2, i, f"{b['turned'][0]:.1f}", va="center", fontsize=9.5); ax.text(b["keep"][0] + 2, i, f"{b['keep'][0]:.1f}", va="center", fontsize=9.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([a for a, *_ in rows]); ax.set_ylim(len(rows) - .5, -.7); ax.set_xlim(0, 100); ax.set_xlabel("むら（%）。●は変えない、■は変える"); ax.set_title("置き方を変える（灰色は確かめ）", fontsize=11.5); fig.tight_layout(); save(fig, "a3724_places.png", SRC + "（作り直しは 371701〜371705）")


if __name__ == "__main__":
    main()
