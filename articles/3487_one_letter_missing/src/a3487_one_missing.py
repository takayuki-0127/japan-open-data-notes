"""3487 字の1割を言いかえた100字の使い回しで、さらに1字だけ抜けると、同じ位置の字どうしを比べた一致の割合は平均何%まで落ち、続いて16字の線で見逃す割合は何ポイント増えるのか？（似た文章探し）

1つの集まりは、もとの文章100本と写した先100本。100字を写して1割を言いかえ、そのままの場合と、途中の1字が抜けて後ろが前へ詰まる場合を比べる。
同じ位置の字の一致の割合と、続いて同じ字が線に届かない割合の2つを数える。字数・抜ける数・言いかえ・線・抜けた所・作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_habit, write_texts, reword, longest, no_run, mean_band, q_inv, field_check, rounded, round_half_up, save, FIELD_EXPECTED,
                    FIELD_SEED, SETS, CHANGE, LENGTH, KINDS, RES, DATA, BLUE, GRAY, INK)

SRC = "出典：作成者が置いた架空の文章（記事3487。乱数の種 3477、写す所と抜ける字は 3487）"
LINES, COPIES, SIZE = (12, 16, 20), 100, 100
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
SAME = {"color": "white", "edgecolor": INK}


def plain_longest(x, y):
    """別の作り：2本の文章の全部の位置を順に見て、いちばん長い続きを出す"""
    best = 0; old = np.zeros(len(y) + 1, int)
    for a in x:
        new = np.zeros(len(y) + 1, int); new[1:] = np.where(y == a, old[:-1] + 1, 0); best = max(best, int(new.max())); old = new
    return best


def go(seed, sets, size=SIZE, change=CHANGE, drops=1, where=None, check=0):
    """戻り値：same・run（集まり×抜けなし/抜けあり×100組）と place（1つ目に選んだ抜ける字の位置、1から）。where を渡すと抜ける位置を決める"""
    h = make_habit(seed); same = np.zeros((sets, 2, COPIES)); run = np.zeros((sets, 2, COPIES), int); place = np.zeros((sets, COPIES), int); bad = 0
    for r in range(sets):
        T = write_texts(np.random.default_rng([seed, 1, r]), h, 2 * COPIES); g = np.random.default_rng([3487, seed, r])
        a, b = g.integers(0, LENGTH - size + 1, (2, COPIES)); hit, swap, key = g.random((COPIES, size)) < change, g.integers(1, KINDS, (COPIES, size)), g.random((COPIES, size))
        w = np.array([T[i, a[i]:a[i] + size] for i in range(COPIES)]); x = reword(w, hit, swap)
        for q, k in enumerate((0, drops)):
            U = T.copy()
            for i in range(COPIES):
                out = np.argsort(key[i])[:k] if where is None else np.array([where])[:k]
                y = np.delete(x[i], out); U[COPIES + i, b[i]:b[i] + y.size] = y
                same[r, q, i] = 100 * (w[i] == U[COPIES + i, b[i]:b[i] + size]).mean()
                if k:
                    place[r, i] = out[0] + 1
            p, m = longest(U); d = dict(zip(p.tolist(), m.tolist())); run[r, q] = [d.get(i * 2 * COPIES + COPIES + i, 0) for i in range(COPIES)]
            if r < check:
                v = [plain_longest(U[i], U[COPIES + i]) for i in range(COPIES)]; bad += sum((z if z >= 8 else 0) != y for z, y in zip(v, run[r, q]))
    return {"same": same, "run": run, "place": place, "bad": int(bad)}


def summary(g, line=16):
    s, m = g["same"].mean(2), 100 * (g["run"] < line).mean(2)
    return {"same_before": mean_band(s[:, 0]), "same_after": mean_band(s[:, 1]), "same_down": mean_band(s[:, 0] - s[:, 1]),
            "missed_before": mean_band(m[:, 0]), "missed_after": mean_band(m[:, 1]), "missed_up": mean_band(m[:, 1] - m[:, 0])}


def formula(line=16, size=SIZE, change=CHANGE):
    """1字ずつ残る割合だけから出す見逃し（%）。1字抜けたあとは、抜けた所の前と後ろの両方に線の長さの続きがない割合を、抜ける所の全部で平均する"""
    f = [no_run(z, line, 1 - change) for z in range(size + 1)]
    a, b = 100 * f[size], 100 * np.mean([f[j] * f[size - 1 - j] for j in range(size)]); return {"before": a, "after": b, "up": b - a}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; g = go(FIELD_SEED, SETS, check=2)
    out["main"] = {**summary(g), "formula_same_front_only": (SIZE - 1) / 2 / SIZE * 100 * (1 - CHANGE), "formula_missed": formula(),
                   "same_after_q10_50_90": [q_inv(g["same"][:, 1].ravel(), q) for q in (.1, .5, .9)]}
    out["lines"] = {str(k): {n: v for n, v in summary(g, k).items() if n.startswith("missed")} | {"formula": formula(k)} for k in LINES}
    out["plain_check"] = {"pairs": 400, "mismatch": g["bad"]}

    # 抜けた所ごと（主な場の20,000組を、抜けた所で10字ずつに分ける）
    place = []
    for a in range(1, SIZE, 10):
        k = (g["place"] >= a) & (g["place"] < a + 10); pick = lambda v, q: v[:, q][k]
        place.append({"from": a, "to": a + 9, "pairs": k.sum(), "same_after_pct": pick(g["same"], 1).mean(), "missed_before_pct": 100 * (pick(g["run"], 0) < 16).mean(),
                      "missed_after_pct": 100 * (pick(g["run"], 1) < 16).mean()})
    cases = [{"name": "main", "size": 100, "change_pct": 10, "drops": 1, **summary(g), "formula": formula()}]
    for name, size, pct, drops, where in (("size30", 30, 10, 1, None), ("size200", 200, 10, 1, None), ("drop2", 100, 10, 2, None), ("drop3", 100, 10, 3, None), ("change0", 100, 0, 1, None),
                                          ("change5", 100, 5, 1, None), ("change20", 100, 20, 1, None), ("first", 100, 10, 1, 0), ("middle", 100, 10, 1, 49), ("last", 100, 10, 1, 99)):
        cases.append({"name": name, "size": size, "change_pct": pct, "drops": drops, **summary(go(FIELD_SEED, 60, size, pct / 100, drops, where)),
                      "formula": formula(16, size, pct / 100) if drops == 1 and where is None else None})
    out["cases"] = cases; again = []
    for sd in REMAKE:
        q = summary(go(sd, 100)); again.append({"seed": sd, **{k: q[k][0] for k in q}})
    out["remake"] = {k: low_high(again, k) for k in again[0] if k != "seed"}

    with open(RES / "a3487_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "remake.csv", again); write_csv(RES / "by_place.csv", place)
    write_csv(RES / "cases.csv", [{**{k: c[k] for k in ("name", "size", "change_pct", "drops")}, "same_before_pct": c["same_before"][0], "same_after_pct": c["same_after"][0],
                                   "missed_before_pct": c["missed_before"][0], "missed_after_pct": c["missed_after"][0], "missed_up_pt": c["missed_up"][0],
                                   "missed_up_low": c["missed_up"][1], "missed_up_high": c["missed_up"][2], "formula_up_pt": c["formula"]["up"] if c["formula"] else ""} for c in cases])
    write_csv(DATA / "per_set.csv", [{"set": r + 1, "same_before_pct": s[0], "same_after_pct": s[1], "missed_before_pct": m[0], "missed_after_pct": m[1]}
                                     for r, (s, m) in enumerate(zip(g["same"].mean(2), 100 * (g["run"] < 16).mean(2)))])

    m = out["main"]; band = Line2D([], [], color=INK, lw=1, label="95%の幅"); form = Line2D([], [], color=GRAY, lw=2.2, ls="--", label="式の値")
    # 図1：2つの測り方
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, a, b, kw, lab in ((axes[0], "same_before", "same_after", SAME, "同じ位置の字が一致する割合（%）"), (axes[1], "missed_before", "missed_after", OPEN, "線16字で見逃す使い回しの割合（%）")):
        ax.set_ylim(0, 105); bar(ax, 0, m[a], .5, 1, "%", **kw); bar(ax, 1, m[b], .5, 1, "%", **kw); ax.set_xticks((0, 1), ["抜けなし", "1字抜ける"]); ax.set_title(lab, fontsize=11.5); ax.set_xlim(-.6, 1.6)
    fig.suptitle("100字の使い回しで1字抜けると、同じ位置の一致は半分ほどに落ち、見逃しは2ポイントほど増える（この場）", y=1.0, fontsize=12); fig.tight_layout()
    save(fig, "a3487_two_measures.png", SRC + "。言いかえ1割、200の集まり。細い線は95%の幅")

    # 図2：抜けた所ごと
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5)); x = np.arange(10); ticks = [f"{p['from']}〜\n{p['to']}" for p in place]
    axes[0].bar(x, [p["same_after_pct"] for p in place], .65, color="white", edgecolor=INK, linewidth=1.2); axes[0].set_ylim(0, 105); axes[0].set_title("同じ位置の字が一致する割合（%）", fontsize=11.5)
    axes[1].bar(x - .2, [p["missed_before_pct"] for p in place], .36, label="抜けなし", linewidth=1.2, **OPEN); axes[1].bar(x + .2, [p["missed_after_pct"] for p in place], .36, label="1字抜ける", linewidth=1.2, **HATCH)
    axes[1].set_ylim(0, 15); axes[1].set_title("線16字で見逃す使い回しの割合（%）", fontsize=11.5); axes[1].legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    for ax in axes:
        ax.set_xticks(x, ticks, fontsize=8.5); ax.set_xlabel("抜けた字が100字の何番目か")
    fig.suptitle("一致の割合は抜けた所でほとんど決まる（この場）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3487_by_place.png", SRC + "。言いかえ1割、20,000組。2つの図は縦軸の目盛りが違う")

    # 図3：字数と、抜ける数
    by = {c["name"]: c for c in cases}; fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True); axes[0].set_ylim(0, 88)
    for ax, names, ticks, lab in ((axes[0], ("size30", "main", "size200"), ("30字", "100字", "200字"), "使い回し1か所の字数（1字抜ける）"), (axes[1], ("main", "drop2", "drop3"), ("1字", "2字", "3字"), "抜ける字の数（100字の使い回し）")):
        for i, k in enumerate(names):
            c = by[k]; bar(ax, i - .2, c["missed_before"], .36, 1, "%", **OPEN); bar(ax, i + .2, c["missed_after"], .36, 1, "%", **HATCH)
            if c["formula"]:
                for s, q in ((-.2, "before"), (.2, "after")):
                    ax.plot([i + s - .19, i + s + .19], [c["formula"][q]] * 2, color=GRAY, lw=2.2, ls="--")
        ax.set_xticks(range(3), ticks); ax.set_xlabel(lab)
    axes[0].set_ylabel("線16字で見逃す使い回しの割合（%）")
    fig.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, label="抜けなし"), Patch(facecolor="white", edgecolor=BLUE, hatch="////", label="抜けあり"), form, band], loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, .945))
    fig.suptitle("短い30字の使い回しでは、続く字数で比べても1字の抜けで見逃しが大きく増える", y=1.0, fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .92))
    save(fig, "a3487_size_drops.png", SRC + "。言いかえ1割")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
