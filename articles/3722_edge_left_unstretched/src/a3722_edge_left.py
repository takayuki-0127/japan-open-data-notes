"""3722 左の端の5%だけがのばされずに残るとき、むらの下げ止まる値と、そこに近づく回数（粘土のこね混ぜ）

下げ止まる値は式で出し、200個の粘土を40回まで折って照らす。近づく回数は、式の値＋1ポイントを初めて下回った回。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (fold, fold_stuck, first_below, q_inv, draw_grains, draw_places, draw_sides, counts, unevenness, mean_band, field_check, rounded,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, GRAINS, SIDE, LOW, HIGH, LEFT_HALF, RES, DATA, save,
                    BLUE, ORANGE, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3722）。架空の粘土の断面200個、乱数の種 3717"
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


def formula(edge, side=SIDE):
    """端の色はそのまま、残りは色の割合が一様になったと置いたときの、むら（%）"""
    rest = (.5 - edge) / (1 - edge); left = np.arange(side) / side
    w = np.clip(edge - left, 0, 1 / side) * side; p = w + (1 - w) * rest
    return float(100 * p.std() / p.mean())


def left_edge(w, edge=.05, folds=20, also=()):
    """端 edge がのばされずに残る粘土の、回数ごとのむら［粘土×（始め・1回・…）］。edge=0 なら共通の場の折り方"""
    U, more = [], {s: [] for s in also}
    for r in range(RUNS):
        x, y = w.grains(r); u = [w.pct(x, y)]
        for k in range(folds):
            if w.flip is not None and w.flip[r, k]: x = np.where(x < edge, x, 1 + edge - x)     # 端は左のまま、残りだけ左右逆に置く
            x, y = fold_stuck(x, y, w.places[r, k], edge, w.style) if edge else fold(x, y, w.places[r, k], w.style)
            u.append(w.pct(x, y))
        U.append(u)
        for s in also: more[s].append(w.pct(x, y, s))
    return np.array(U), more


def summary(U, limit):
    n = first_below(U, limit + 1); last = U.shape[1] - 1
    return {"formula": limit, "at20": mean_band(U[:, 20]), "at_last": mean_band(U[:, last]), "last_fold": last, "near": mean_band(n), "near_min": int(n.min()), "near_max": int(n.max()),
            "near_p10": int(q_inv(n, .1)), "near_p90": int(q_inv(n, .9)), "never_near": int((n < 0).sum()), "lowest_one_clay": float(U[:, 1:].min()), "lowest_mean": float(U.mean(0).min())}


def main():
    chk, _ = checked(); out = {"field_check": chk}; w = Clay()
    U, more = left_edge(w, folds=40, also=(5, 8, 12, 20)); E = {.05: U}; lim = {e: formula(e) for e in (.02, .05, .1)}
    for e in (.02, .1): E[e] = left_edge(w, e, 40)[0]
    none = left_edge(w, 0, 20)[0]
    out["edge5"] = summary(U, lim[.05]); out["by_edge"] = {f"{100 * e:g}%": summary(E[e], lim[e]) for e in (.02, .05, .1)}
    out["edge5_by_fold"] = {str(k): mean_band(U[:, k]) for k in range(41)}; out["no_edge_by_fold"] = {str(k): mean_band(none[:, k]) for k in range(21)}
    out["how_near"] = {f"{t:g}ポイント以内": mean_band(first_below(U, lim[.05] + t)) for t in (.5, 1, 2, 5)}
    n = first_below(U, lim[.05] + 1); out["back_over_after_near"] = int(sum((U[i, n[i]:] >= lim[.05] + 1).any() for i in range(RUNS)))
    out["near_count"] = {str(a): int((n == a).sum()) for a in range(n.min(), n.max() + 1)}
    out["by_cells_at40"] = {f"{s * s}区画": {"formula": formula(.05, s), "counted": mean_band(U[:, 40]) if s == SIDE else mean_band(more[s])} for s in (5, 8, 10, 12, 20)}
    f = lambda c: summary(left_edge(c)[0], formula(.05, c.side)); out["remake"], out["places"], out["grain_numbers"] = every_place(f)
    show = int(np.flatnonzero(n == 8)[0]); out["clay_in_picture"] = show + 1
    (RES / "a3722_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "settings.csv", [{"setting": k, "formula_pct": v["formula"], "at20_pct": v["at20"][0], "near_folds": v["near"][0], "near_min": v["near_min"], "near_max": v["near_max"], "never_near": v["never_near"]} for k, v in
                               [("主な場", out["edge5"])] + [("端" + a, b) for a, b in out["by_edge"].items() if a != "5%"] + [("作り直し" + a, b) for a, b in out["remake"].items()] + list(out["places"].items()) + [("粒" + a, b) for a, b in out["grain_numbers"].items()]])
    wcsv(DATA / "by_fold.csv", [{"folds": k, "edge5_pct": float(U[:, k].mean()), "edge5_p10": float(q_inv(U[:, k], .1)), "edge5_p90": float(q_inv(U[:, k], .9)), "edge2_pct": float(E[.02][:, k].mean()), "edge10_pct": float(E[.1][:, k].mean())} for k in range(41)])
    wcsv(DATA / "per_clay.csv", [{"clay": r + 1, "near_folds": int(n[r]), "at20_pct": float(U[r, 20]), "at40_pct": float(U[r, 40])} for r in range(RUNS)])
    # ---- 図1：下げ止まり ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); ks = np.arange(21)
    ax.fill_between(ks, [q_inv(U[:, k], .1) for k in ks], [q_inv(U[:, k], .9) for k in ks], color=LIGHT, alpha=.6, lw=0, label="左の端5%が残る粘土200個の、10%点〜90%点")
    ax.plot(ks, none.mean(0), color=BLUE, lw=1.6, label="端が残らない（200個の平均）"); ax.plot(ks, U.mean(0)[:21], "o-", color=ORANGE, lw=2.2, ms=4.5, label="左の端5%が残る（200個の平均）")
    ax.axhline(lim[.05], color=INK, ls=":", lw=1.3); ax.text(20.2, lim[.05] + 1.5, f"式の値 {lim[.05]:.2f}%", ha="right", fontsize=10)
    ax.set_xlim(0, 20.3); ax.set_ylim(0, 104); ax.set_xticks(range(0, 21, 2)); ax.set_xlabel("折った回数"); ax.set_ylabel("むら（%）"); ax.legend(frameon=False)
    ax.set_title("端の5%が残ると、平均のむらは16%の近くで下げ止まる（この場、100区画）", fontsize=12.5); save(fig, "a3722_stops.png", SRC)
    # ---- 図2：端の幅と区画の数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5)); ax = axes[0]
    for e, ls in ((.1, "-"), (.05, "--"), (.02, "-.")):
        ax.plot(ks, E[e].mean(0)[:21], color=ORANGE, lw=2, ls=ls, label=f"端{100 * e:g}%が残る"); ax.axhline(lim[e], color=INK, ls=":", lw=1); ax.text(20.2, lim[e] + 1.5, f"{lim[e]:.2f}%", ha="right", fontsize=10)
    ax.set_xlim(0, 20.3); ax.set_ylim(0, 104); ax.set_xticks(range(0, 21, 4)); ax.set_xlabel("折った回数"); ax.set_ylabel("むら（%）"); ax.legend(frameon=False); ax.set_title("端の幅を変える（100区画。点線は式の値）", fontsize=11.5)
    ax = axes[1]; c = out["by_cells_at40"]
    for i, (k, v) in enumerate(c.items()):
        ax.bar(i, v["counted"][0], width=.6, color=ORANGE, label="40回折ったあと（200個の平均）" if not i else None); ax.plot([i - .38, i + .38], [v["formula"]] * 2, color=INK, ls=":", lw=1.8, label="式の値" if not i else None); ax.text(i, v["formula"] + .5, f"{v['counted'][0]:.1f}%", ha="center")
    ax.set_xticks(range(len(c))); ax.set_xticklabels(list(c)); ax.set_ylim(0, 30); ax.set_ylabel("むら（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("区画の数を変える（端5%）", fontsize=11.5)
    fig.suptitle("止まる値は、端の幅だけでなく、区画の細かさでも動く（この場）", fontsize=12.5, y=1.0); fig.tight_layout(); save(fig, "a3722_edge_and_cells.png", SRC)
    # ---- 図3：断面 ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    x, y = w.grains(show); a, b = x[:20000], y[:20000]; axes[0].plot(a, b, ",", color=INK); axes[0].set_title("始め（左半分に色）", fontsize=11.5); p, q = a, b
    for k in range(8): p, q = fold(p, q, w.places[show, k]); a, b = fold_stuck(a, b, w.places[show, k], .05)
    axes[1].plot(p, q, ",", color=INK); axes[1].set_title(f"端が残らない：8回　むら{none[show, 8]:.1f}%", fontsize=11.5); axes[2].plot(a, b, ",", color=INK); axes[2].set_title(f"左の端5%が残る：8回　むら{U[show, 8]:.1f}%", fontsize=11.5)
    for ax, s in zip(axes, (BLUE, BLUE, ORANGE)):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks(np.arange(0, 1.01, .1)); ax.set_yticks(np.arange(0, 1.01, .1)); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(length=2)
        for v in ax.spines.values(): v.set_visible(True); v.set_color(s); v.set_linewidth(1.5)
    fig.suptitle(f"粘土の断面（黒い点は色の粒、初めの2万粒）：左の端に色だけの帯が残る", fontsize=12.5, y=1.0); fig.tight_layout(); save(fig, "a3722_section.png", SRC + f"。1ポイント以内に入るのが8回目の粘土のうち番号のいちばん若い{show + 1}個目。外の目盛りは区画の境")


if __name__ == "__main__":
    main()
