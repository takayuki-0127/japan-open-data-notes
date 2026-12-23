"""3488 8字の切れ端を4つに1つ、16に1つだけ残して比べる手間を減らすと、使い回しの見つかる割合は何ポイント下がり、偶然の組は何割残るのか？（似た文章探し）

8字の切れ端の中身から番号を作り、番号が4（16）で割り切れる切れ端だけを残して、同じ切れ端を持つ組を探す。
使い回し50組のうち見つかる割合と、使い回しでないのに挙がる組の数を、全部の切れ端で比べたときと並べる。
言いかえ・字数・位置で残すやり方・番号の作り方・作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_habit, one_set, same_places, pieces, pair_no, mean_band, ratio_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED,
                    FIELD_SEED, SETS, CHANGE, PAIRS, RES, DATA, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の文章（記事3488。乱数の種 3477、切れ端の番号の作り方は 3488）"
KEEP = (1, 4, 16)
REMAKE = (347701, 347702, 347703, 347704, 347705)


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def low_high(rows, key):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return [min(r[key] for r in rows), max(r[key] for r in rows)]


def bar(ax, p, b, width, nd=1, unit="", **kw):
    """棒と95%の幅と値（b は 値・幅の下・幅の上）"""
    ax.bar(p, b[0], width, **{"linewidth": 1.2, **kw})
    ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
    ax.text(p, b[2] + ax.get_ylim()[1] * .015, f"{round_half_up(round(float(b[0]), 9), nd):,.{nd}f}" + unit, ha="center", va="bottom", fontsize=9)


FILL, OPEN, HATCH = {"color": BLUE, "edgecolor": BLUE}, {"color": "white", "edgecolor": BLUE}, {"color": "white", "edgecolor": BLUE, "hatch": "////"}


def odd_number(*seed):
    """切れ端の番号を作るときに掛ける奇数"""
    return np.uint64(int(np.random.default_rng([3488, *seed]).integers(1, 2**62)) * 2 + 1)


def go(seed, sets, change=CHANGE, how="number", odd=None, share=0, **kw):
    """集まり×（残し方ごとの 見つかる割合%・偶然の組の数・残した切れ端の割合%）と、始めの share 個の集まりの分け合う切れ端の種類の数"""
    h = make_habit(seed); o = []; odd = odd_number(seed) if odd is None else odd; kinds = {"chance": [], "made": []}
    for r in range(sets):
        s = one_set(r, seed, h, change=change, **kw); T = s["texts"]; n = len(T); t = pair_no(s["src"], s["dst"], n); c = pieces(T); v = []
        x = (c.astype(np.uint64) * odd) >> np.uint64(40); place = np.tile(np.arange(c.shape[1]), (n, 1))
        for m in KEEP:
            keep = (x % np.uint64(m) == 0) if how == "number" else place % m == 0
            a, b, i, _ = same_places(T, 8, keep); q = a * n + b; p = np.unique(q); hit = np.isin(t, p).sum(); v += [100 * hit / PAIRS, p.size - hit, 100 * keep.mean()]
            if m == 1 and r < share:                          # 組ごとに、分け合う切れ端の種類を数える
                code = np.unique(c[a, i], return_inverse=True)[1]; w = code.max() + 1; u, k = np.unique(np.unique(q * w + code) // w, return_counts=True)
                y = np.isin(u, t); kinds["chance"].append(k[~y]); kinds["made"].append(np.r_[k[y], np.zeros(PAIRS - y.sum(), int)])
        o.append(v)
    return np.array(o, float), {k: np.concatenate(v) for k, v in kinds.items() if v}


def summary(a):
    f = [mean_band(a[:, i]) for i in (0, 3, 6)]; c = [mean_band(a[:, i]) for i in (1, 4, 7)]
    return {"found_pct": f, "chance_pairs": c, "kept_pct": [a[:, i].mean() for i in (2, 5, 8)], "down_pt": [mean_band(a[:, 0] - a[:, i]) for i in (3, 6)],
            "chance_left_pct": [[100 * v for v in ratio_band(a[:, i], a[:, 1])] for i in (4, 7)]}


def flat(q):
    return {"found_1": q["found_pct"][0][0], "found_4": q["found_pct"][1][0], "found_16": q["found_pct"][2][0], "down_4": q["down_pt"][0][0], "down_16": q["down_pt"][1][0],
            "chance_1": q["chance_pairs"][0][0], "chance_4": q["chance_pairs"][1][0], "chance_16": q["chance_pairs"][2][0], "left_4": q["chance_left_pct"][0][0], "left_16": q["chance_left_pct"][1][0]}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; a, kinds = go(FIELD_SEED, SETS, share=60); m = summary(a); out["main"] = m
    out["shared_kinds"] = {"sets": 60, "chance_only_one_pct": 100 * (kinds["chance"] == 1).mean(), "chance_mean": kinds["chance"].mean(),
                           "made_only_one_pct": 100 * (kinds["made"] == 1).mean(), "made_mean": kinds["made"].mean(), "made_median": np.median(kinds["made"])}
    out["pieces_per_set"] = {"all": 1000 * 393, "kept": [1000 * 393 * k / 100 for k in m["kept_pct"]]}
    cases = [{"name": "main", **m}]
    for name, kw in (("change0", {"change": 0.}), ("change5", {"change": .05}), ("change20", {"change": .2}), ("change30", {"change": .3}), ("size30_60", {"short": 30, "long": 60}), ("by_place", {"how": "place"})):
        cases.append({"name": name, **summary(go(FIELD_SEED, 60, **kw)[0])})
    out["cases"] = cases
    # 同じ文章のまま、番号の作り方だけを5通り変える
    other = [{"number": k, **flat(summary(go(FIELD_SEED, 60, odd=odd_number(FIELD_SEED, k))[0]))} for k in range(1, 6)]
    out["other_numbers"] = {k: low_high(other, k) for k in other[0] if k != "number"}
    again = [{"seed": sd, **flat(summary(go(sd, 100)[0]))} for sd in REMAKE]
    out["remake"] = {k: low_high(again, k) for k in again[0] if k != "seed"}

    with open(RES / "a3488_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "remake.csv", again); write_csv(RES / "other_numbers.csv", other)
    write_csv(RES / "cases.csv", [{"name": c["name"], **flat(c)} for c in cases])
    write_csv(DATA / "per_set.csv", [{"set": r + 1, **{f"{k}_{x}": v[3 * j + i] for j, x in enumerate(KEEP) for i, k in enumerate(("found_pct", "chance_pairs"))}} for r, v in enumerate(a)])

    band = Line2D([], [], color=INK, lw=1, label="95%の幅"); ticks = ["全部", "4つに1つ", "16に1つ"]
    # 図1：見つかる割合と偶然の組
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6)); axes[0].set_ylim(0, 112); axes[1].set_ylim(0, 1750)
    for i in range(3):
        bar(axes[0], i, m["found_pct"][i], .55, 1, "%", **FILL); bar(axes[1], i, m["chance_pairs"][i], .55, 1, "組", color=ORANGE, edgecolor=ORANGE)
    axes[0].set_title("見つかる使い回しの割合（%）", fontsize=11.5); axes[1].set_title("偶然の組の数（1つの集まりあたり）", fontsize=11.5)
    for ax in axes:
        ax.set_xticks(range(3), ticks); ax.set_xlabel("残した8字の切れ端")
    fig.suptitle("切れ端を減らすと、偶然の組は大きく減り、使い回しの多くは残る（この場。中身で残したとき）", y=1.0, fontsize=12); fig.tight_layout()
    save(fig, "a3488_found_chance.png", SRC + "。言いかえ1割、200の集まり。細い線は95%の幅")

    by = {c["name"]: c for c in cases}
    # 図2：中身で残すか、位置で残すか
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); ax.set_ylim(0, 112)
    for i in range(3):
        bar(ax, i - .2, m["found_pct"][i], .36, 1, "%", **FILL); bar(ax, i + .2, by["by_place"]["found_pct"][i], .36, 1, "%", **HATCH)
    ax.set_xticks(range(3), ticks); ax.set_xlabel("残した8字の切れ端"); ax.set_ylabel("見つかる使い回しの割合（%）"); ax.set_title("文章の中の位置で残すと、使い回しがほとんど見つからなくなる（この場）", fontsize=12, pad=28)
    ax.legend(handles=[Patch(color=BLUE, label="切れ端の中身で残す"), Patch(facecolor="white", edgecolor=BLUE, hatch="////", label="文章の中の位置で残す"), band], frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(.5, .99))
    save(fig, "a3488_by_place.png", SRC + "。言いかえ1割", y=-.04)

    # 図3：言いかえと字数で、下がりがどう変わるか
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True); axes[0].set_ylim(0, 65); names = ("change0", "change5", "main", "change20", "change30", "size30_60")
    for ax, j, t in ((axes[0], 0, "4つに1つを残す"), (axes[1], 1, "16に1つを残す")):
        for i, k in enumerate(names):
            bar(ax, i, by[k]["down_pt"][j], .6, 1, "", **(HATCH if k == "size30_60" else FILL))
        ax.set_xticks(range(6), ["なし", "5%", "1割\n（主）", "2割", "3割", "1割\n30〜60字"], fontsize=9.5); ax.set_title(t, fontsize=11.5); ax.set_xlabel("言いかえの割合（右端は短い使い回しだけ）")
    axes[0].set_ylabel("見つかる割合の下がり（ポイント）")
    fig.suptitle("言いかえが多いほど、使い回しが短いほど、切れ端を減らしたときの下がりは大きい（この場）", y=1.0, fontsize=12); fig.tight_layout()
    save(fig, "a3488_cases.png", SRC + "。細い線は95%の幅。下がりは全部の切れ端で比べたときとの差")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
