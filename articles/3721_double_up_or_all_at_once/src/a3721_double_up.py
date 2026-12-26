"""3721 16分の1の色を、同じ量の粘土と混ぜては倍に増やしていくのと、一度に入れて折るのとの比べ（粘土のこね混ぜ）

こねた量＝粘土の量×回数（全部の粘土を1）。倍に増やすほうは、量 8分の1・4分の1・2分の1・1 の4段を同じ回数ずつ折るので、合計は1.875×回数。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (fold, ratio_band, draw_grains, draw_places, draw_sides, counts, unevenness, mean_band, field_check, rounded,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, GRAINS, SIDE, LOW, HIGH, LEFT_HALF, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3721）。架空の粘土の断面200個、乱数の種 3717"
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


def knead(w, x, y, r, a, b):
    """折る場所の a＋1〜b 番目を使って、b−a 回こねる"""
    for k in range(a, b):
        if w.flip is not None and w.flip[r, k]: x = 1 - x
        x, y = fold(x, y, w.places[r, k], w.style)
    return x, y


def two_ways(w, each=(3, 4, 5, 6), at=tuple(range(5, 13)), white_right=True):
    """同じ粘土で、一度に入れて折ったむら（at の回数ごと）と、4段で倍に増やしたむら（1段の回数ごと）"""
    once = {k: [] for k in at}; part = {m: [] for m in each}
    for r in range(RUNS):
        x, y = w.grains(r, (0, 1 / 16, 0, 1)); k = 0
        for t in at:
            x, y = knead(w, x, y, r, k, t); k = t; once[t].append(w.pct(x, y))
        for m in each:
            x, y = w.grains(r)          # 色16分の1と、同じ量の白を横に並べたところ
            for s in range(4):
                if s: x = x / 2 if white_right else .5 + x / 2    # 同じ量の白を横に付け、もとの幅で描き直す
                x, y = knead(w, x, y, r, s * m, s * m + m)
            part[m].append(w.pct(x, y))
    return {k: np.array(v) for k, v in once.items()}, {m: np.array(v) for m, v in part.items()}


def compare(once, part):
    """1段の回数ごとに、こねた量のすぐ下とすぐ上の回数と比べる"""
    out = {}
    for m, p in part.items():
        a = 1.875 * m; d = {"amount": a, "part": mean_band(p)}
        for tag, k in (("below", int(np.floor(a))), ("above", int(np.ceil(a)))):
            q = once[k]
            d[tag] = {"folds": k, "once": mean_band(q), "part_minus_once": mean_band(p - q), "ratio": ratio_band(p, q), "part_smaller_clays": int((p < q).sum())}
        out[str(m)] = d
    return out


def main():
    chk, half = checked(); out = {"field_check": chk}
    once, part = two_ways(Clay(), each=tuple(range(1, 9)), at=tuple(range(1, 16)))
    out["main"] = compare(once, part); out["once_by_fold"] = {str(k): mean_band(v) for k, v in once.items()}
    out["left_half_same_folds"] = {str(k + 1): half[k] for k in range(8)}   # 左半分に色を置いた共通の場を、同じ回数だけ折ったむら
    out["white_left"] = compare(*two_ways(Clay(), white_right=False))
    pool = []
    def f(w):
        q = two_ways(w)
        if w.seed != FIELD_SEED: pool.append(q)
        return compare(*q)
    out["remake"], out["places"], out["grain_numbers"] = every_place(f)
    joined = [{k: np.concatenate([t[i][k] for t in [(once, part)] + pool]) for k in pool[0][i]} for i in (0, 1)]
    out["pooled_1200"] = compare(*joined)      # 主な200個と作り直し1,000個をまとめたもの
    (RES / "a3721_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = []
    for n, z in [("主な場", out["main"]), ("白を左に付ける", out["white_left"])] + [("作り直し" + k, v) for k, v in out["remake"].items()] + list(out["places"].items()) + [("粒" + k, v) for k, v in out["grain_numbers"].items()] + [("1200個まとめて", out["pooled_1200"])]:
        for m, d in z.items():
            rows.append({"setting": n, "folds_each_stage": m, "amount": d["amount"], "part_pct": d["part"][0], "folds_below": d["below"]["folds"], "once_below_pct": d["below"]["once"][0],
                         "folds_above": d["above"]["folds"], "once_above_pct": d["above"]["once"][0]})
    wcsv(RES / "settings.csv", rows)
    wcsv(DATA / "per_clay.csv", [{"clay": r + 1, **{f"part_{m}each": float(part[m][r]) for m in (3, 4, 5, 6)}, **{f"once_{k}": float(once[k][r]) for k in range(5, 13)}} for r in range(RUNS)])
    wcsv(DATA / "by_amount.csv", [{"way": "一度に入れる", "amount": float(k), "unevenness_pct": float(v.mean())} for k, v in once.items()] + [{"way": "倍に増やす", "amount": 1.875 * m, "unevenness_pct": float(v.mean())} for m, v in part.items()])
    # ---- 図1：こねた量とむら ----
    fig, ax = plt.subplots(figsize=(9, 5)); ks = list(once)
    ax.plot(ks, [once[k].mean() for k in ks], "o-", color=BLUE, lw=2, ms=5, label="一度に入れて折る（1〜15回）")
    ms = list(part); ax.plot([1.875 * m for m in ms], [part[m].mean() for m in ms], "s-", color=ORANGE, lw=2, ms=7, label="倍に増やしていく（1段に1〜8回ずつ）")
    for m in ms:
        up = m >= 5
        ax.annotate(f"{m}回ずつ", (1.875 * m, part[m].mean()), xytext=(6, 7) if up else (-6, -16), textcoords="offset points", ha="left" if up else "right", fontsize=9.5)
    ax.set_yscale("log"); ax.set_yticks([.5, 1, 2, 5, 10, 20, 50, 100, 200, 400]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100", "200", "400"]); ax.minorticks_off()
    ax.set_ylim(.4, 600); ax.set_xticks(range(0, 16)); ax.set_xlim(0, 15.9); ax.set_xlabel("こねた量の合計（粘土の量×回数。全部の粘土を1とする）"); ax.set_ylabel("むら（%。同じ倍率が同じ高さの目盛り）"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("少なくこねるときは倍に増やすほう、多くこねるときは一度に入れるほうが、むらが小さい（この場）", fontsize=11.5); save(fig, "a3721_by_amount.png", SRC)
    # ---- 図2：3回ずつと6回ずつ ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, m, top in ((axes[0], "3", 240), (axes[1], "6", 24)):
        d = out["main"][m]
        bars = [(f"倍に増やす\n{m}回ずつ\n（量{d['amount']:g}）".replace("5.625", "5.6").replace("11.25", "11.3"), d["part"], ORANGE)] + [(f"一度に入れる\n{d[t]['folds']}回\n（量{d[t]['folds']}）", d[t]["once"], BLUE) for t in ("below", "above")]
        for i, (n, b, c) in enumerate(bars):
            ax.bar(i, b[0], width=.6, color=c); ax.errorbar(i, b[0], yerr=err(b), color=INK, lw=1.2, capsize=4); ax.text(i, b[2] + top * .015, f"{b[0]:.1f}%", ha="center")
        ax.set_xticks(range(3)); ax.set_xticklabels([b[0] for b in bars], fontsize=10); ax.set_ylim(0, top); ax.set_ylabel("むら（%）"); ax.set_title(f"1段に{m}回ずつのとき", fontsize=12)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=ORANGE, label="倍に増やしていく"), Patch(color=BLUE, label="一度に入れて折る")], frameon=False, loc="upper right", fontsize=10)
    fig.suptitle("こねた量をほぼそろえた比べ：3回ずつと6回ずつで大小が逆（この場。縦の目盛りは左右で違う）", fontsize=12, y=1.0); fig.tight_layout(); save(fig, "a3721_three_and_six.png", SRC + "。細い縦線は平均の幅")
    # ---- 図3：置き方を変える ----
    rows = [("共通の場のまま", out["main"], ORANGE), ("白を左に付ける", out["white_left"], GRAY)] + [(n, v, GRAY) for n, v in out["places"].items()] + [(f"作り直し{k}", v, GRAY) for k, v in out["remake"].items()]
    fig, axes = plt.subplots(1, 4, figsize=(12, 5.2), sharey=True)
    for ax, m in zip(axes, ("3", "4", "5", "6")):
        for i, (n, v, c) in enumerate(rows):
            a, b = v[m]["below"]["ratio"][0], v[m]["above"]["ratio"][0]
            ax.plot([a, b], [i, i], color=c, lw=1.5); ax.plot(a, i, "o", color=c, ms=7); ax.plot(b, i, "D", color=c, ms=6, mfc="white")
        d = out["main"][m]; ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xscale("log"); ax.set_xlim(.3, 8); ax.set_xticks([.5, 1, 2, 5]); ax.set_xticklabels(["0.5", "1", "2", "5"]); ax.minorticks_off()
        ax.set_title(f"{m}回ずつ\n（●{d['below']['folds']}回・◇{d['above']['folds']}回と比べる）", fontsize=10.5); ax.set_xlabel("倍に増やす÷一度に（倍）", fontsize=10)
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([n for n, *_ in rows]); axes[0].set_ylim(len(rows) - .5, -.7)
    fig.suptitle("1より左は倍に増やすほう、右は一度に入れるほうが、むらが小さい", fontsize=12.5, y=1.0); fig.tight_layout(); save(fig, "a3721_places.png", SRC + "（作り直しは 371701〜371705）")


if __name__ == "__main__":
    main()
