"""3485 線20字で見つかった使い回しだけで1か所の長さの平均を出すと、置いた全部の使い回しの平均より何字長く出るのか？（似た文章探し）

共通の場の1,000本の文章を200回作り、50組の使い回しを、続いて同じ字が20字以上あるかで見つける。
見つかった組だけの長さの平均と、置いた50組の長さの平均を比べる。線・言いかえ・長さの置き方・作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_habit, one_set, split_pairs, no_run, mean_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED,
                    FIELD_SEED, SETS, SHORT, LONG, CHANGE, RES, DATA, BLUE, BROWN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の文章（記事3485。乱数の種 3477）"
LINES = (12, 16, 20, 30)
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
ALL = {"color": LIGHT, "edgecolor": INK}


def plain_longest(x, y):
    """別の作り：2本の文章の全部の位置を順に見て、いちばん長い続きを出す"""
    best = 0; old = np.zeros(len(y) + 1, int)
    for a in x:
        new = np.zeros(len(y) + 1, int); new[1:] = np.where(y == a, old[:-1] + 1, 0); best = max(best, int(new.max())); old = new
    return best


def block(u, q):
    """使い回しの中の続いた1か所だけ（ちょうど q の割合の字数、四捨五入）を言いかえる"""
    k = int(np.floor(q * u.size + .5 + 1e-9)); at = int(u[0] * (u.size - k + 1)); i = np.arange(u.size)
    return (i >= at) & (i < at + k)


def go(seed, sets, **kw):
    """集まりごとの、使い回し50組の長さ（置いた字数）と、いちばん長い続き"""
    h = make_habit(seed); size, run = [], []
    for r in range(sets):
        s = one_set(r, seed, h, **kw); size.append(s["size"]); run.append(split_pairs(s)[1])
    return np.array(size), np.array(run)


def summary(size, run, line):
    """集まり1つごとに平均を出してから、集まりの平均と幅を出す"""
    hit = run >= line; every = size.mean(1); found = np.array([z[k].mean() for z, k in zip(size, hit)])
    miss = np.array([z[~k].mean() for z, k in zip(size, hit) if not k.all()])
    return {"all": mean_band(every), "found": mean_band(found), "longer": mean_band(found - every), "found_pct": mean_band(100 * hit.mean(1)),
            "missed": mean_band(miss) if len(miss) > 1 else None, "sets_longer_pct": 100 * (found > every).mean()}


def formula(line, change=CHANGE, short=SHORT, long=LONG):
    """1字ずつ残る割合だけから出す、見つかる割合を重みにした長さの平均"""
    z = np.arange(short, long + 1); w = np.array([1 - no_run(int(x), line, 1 - change) for x in z])
    return {"all": z.mean(), "found": (z * w).sum() / w.sum(), "longer": (z * w).sum() / w.sum() - z.mean(),
            "missed": (z * (1 - w)).sum() / (1 - w).sum(), "found_pct": 100 * w.mean()}


def formula_block(line, change=CHANGE):
    """1か所に固まる言いかえで、残った前と後ろのどちらかが線に届く割合を重みにした長さの平均"""
    z = np.arange(SHORT, LONG + 1); w = []
    for m in z:
        left = int(m) - int(np.floor(change * m + .5 + 1e-9)); a = np.arange(left + 1); w.append(((a >= line) | (left - a >= line)).mean())
    w = np.array(w); return {"longer": (z * w).sum() / w.sum() - z.mean(), "found_pct": 100 * w.mean()}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; size, run = go(FIELD_SEED, SETS)
    out["main"] = {str(x): summary(size, run, x) for x in LINES}; out["formula"] = {str(x): formula(x) for x in LINES}
    m, fm = out["main"]["20"], out["formula"]["20"]

    # 別の作りとの照らし合わせ：始めの3つの集まりの使い回し150組
    h = make_habit(); bad = 0
    for r in range(3):
        s = one_set(r, habit=h); v = [plain_longest(s["texts"][a], s["texts"][b]) for a, b in zip(s["src"], s["dst"])]
        bad += sum((x if x >= 8 else 0) != y for x, y in zip(v, run[r]))
    out["plain_check"] = {"pairs": 150, "mismatch": int(bad)}

    # 長さの区切りごと
    bins = []
    for a in range(30, 201, 10):
        b = min(a + 9, 200); k = (size >= a) & (size <= b); f = [100 * (1 - no_run(z, 20, .9)) for z in range(a, b + 1)]
        bins.append({"from": a, "to": b, "placed_per_set": k.sum() / SETS, "found_per_set": (k & (run >= 20)).sum() / SETS,
                     "found_pct": 100 * (run[k] >= 20).mean(), "formula_pct": np.mean(f)})
    # 置き方を変える
    cases = [{"name": "main", **m, "formula": fm["longer"]}]
    for name, kw, f in (("change5", {"change": .05}, formula(20, .05)), ("change20", {"change": .2}, formula(20, .2)),
                        ("size30_80", {"short": 30, "long": 80}, formula(20, short=30, long=80)),
                        ("size100_130", {"short": 100, "long": 130}, formula(20, short=100, long=130)), ("one_block", {"mark": block}, formula_block(20))):
        cases.append({"name": name, **summary(*go(FIELD_SEED, 100, **kw), 20), "formula": f["longer"] if f else None})
    out["cases"] = cases
    again = []
    for sd in REMAKE:
        q = summary(*go(sd, 100), 20); again.append({"seed": sd, "all": q["all"][0], "found": q["found"][0], "longer": q["longer"][0], "found_pct": q["found_pct"][0]})
    out["remake"] = {k: low_high(again, k) for k in again[0] if k != "seed"}

    with open(RES / "a3485_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "remake.csv", again); write_csv(RES / "by_length.csv", bins)
    write_csv(RES / "cases.csv", [{"name": c["name"], "all": c["all"][0], "found": c["found"][0], "longer": c["longer"][0], "longer_low": c["longer"][1],
                                   "longer_high": c["longer"][2], "found_pct": c["found_pct"][0], "formula_longer": "" if c["formula"] is None else c["formula"]} for c in cases])
    write_csv(DATA / "per_set.csv", [{"set": r + 1, "all_mean": z.mean(), "found_mean": z[k >= 20].mean(), "found": int((k >= 20).sum())} for r, (z, k) in enumerate(zip(size, run))])

    # 図1：置いた全部・見つかった・見逃した
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.set_ylim(0, 150)
    for i, (k, kw) in enumerate((("all", ALL), ("found", FILL), ("missed", OPEN))):
        bar(ax, i, m[k], .55, 1, "字", **kw); ax.plot([i - .36, i + .36], [fm[k]] * 2, color=GRAY, lw=2.2, ls="--")
    ax.set_xticks(range(3), ["置いた全部の使い回し", "線20字で見つかった\n使い回しだけ", "見逃した使い回し"]); ax.set_ylabel("1か所の長さの平均（字）")
    ax.set_title("見つかった分だけの平均は、この場では約12字長い", pad=28)
    ax.legend(handles=[Line2D([], [], color=GRAY, lw=2.2, ls="--", label="式の値"), Line2D([], [], color=INK, lw=1, label="95%の幅")], loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(.5, .99))
    save(fig, "a3485_means.png", SRC + "。言いかえ1割、200の集まり", y=-.04)

    # 図2：長さの区切りごとの、置いた数と見つかった数
    fig, ax = plt.subplots(figsize=(9.5, 4.5)); x = np.arange(len(bins) - 1); q = bins[:-1]
    ax.bar(x, [b["placed_per_set"] for b in q], .78, color=LIGHT, edgecolor=INK, linewidth=.8, label="置いた使い回し")
    ax.bar(x, [b["found_per_set"] for b in q], .5, color=BLUE, label="線20字で見つかった使い回し")
    ax.plot(x, [b["placed_per_set"] * b["formula_pct"] / 100 for b in q], "o--", color=GRAY, ms=4, lw=1.3, label="式の見つかる割合を掛けた数")
    ax.set_xticks(x, [f"{b['from']}〜\n{b['to']}" for b in q], fontsize=8.5); ax.set_xlabel("使い回し1か所の長さ（字）"); ax.set_ylabel("1つの集まりあたりの組の数（50組のうち）")
    ax.set_ylim(0, 4.2); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center"); ax.set_title("短い使い回しほど、見つかった中から抜け落ちる（この場）")
    save(fig, "a3485_by_length.png", SRC + "。言いかえ1割。ちょうど200字の分は図に入れていない", y=-.04)

    # 図3：置き方ごとの、長く出る字数
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"width_ratios": [4, 6]})
    axes[0].set_ylim(0, 25)
    for i, k in enumerate(LINES):
        bar(axes[0], i, out["main"][str(k)]["longer"], .6, 1, "字", **FILL); axes[0].plot([i - .38, i + .38], [out["formula"][str(k)]["longer"]] * 2, color=GRAY, lw=2.2, ls="--")
    axes[0].set_xticks(range(4), [f"{k}字" for k in LINES]); axes[0].set_xlabel("線の字数（言いかえ1割、30〜200字）"); axes[0].set_ylabel("置いた全部の平均より長く出る字数")
    names = ("主な場", "言いかえ\n5%", "言いかえ\n2割", "長さ\n30〜80字", "長さ\n100〜130字", "1割が1か所\nに固まる")
    for i, c in enumerate(cases):
        bar(axes[1], i, c["longer"], .6, 1, "字", **({"color": BROWN, "edgecolor": BROWN} if c["name"] == "one_block" else FILL))
        if c["formula"] is not None:
            axes[1].plot([i - .38, i + .38], [c["formula"]] * 2, color=GRAY, lw=2.2, ls="--")
    axes[1].set_xticks(range(6), names, fontsize=9.5); axes[1].set_xlabel("置き方（線20字）")
    fig.legend(handles=[Patch(color=BLUE, label="1字ずつ別々に言いかえ"), Patch(color=BROWN, label="1か所に固まる言いかえ"), Line2D([], [], color=GRAY, lw=2.2, ls="--", label="式の値"), Line2D([], [], color=INK, lw=1, label="95%の幅")],
               loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, .945))
    fig.suptitle("長さがそろっている場や、言いかえが固まる場では、ほとんど長く出ない", y=1.0, fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .92))
    save(fig, "a3485_cases.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
