"""3486 1つの元の文から5本が別々に1割ずつ言いかえて使い回すと、線16字で、写した文どうしの組を見逃す割合は、元と写しの組の何倍になるのか？（似た文章探し）

1つの集まりは元50本と写し250本の300本。1つの元の同じ1か所を5本へ写し、写しごとに別々に言いかえる。
元と写しの250組と、写しどうしの500組で、線に届かない割合を比べる。線・言いかえ・字数・作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_habit, write_texts, reword, longest, no_run, mean_band, ratio_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED,
                    FIELD_SEED, SETS, SHORT, LONG, CHANGE, LENGTH, KINDS, RES, DATA, BLUE, GRAY, INK)

SRC = "出典：作成者が置いた架空の文章（記事3486。乱数の種 3477、写し方は 3486）"
LINES, COPIES, ORIGINS = (12, 16, 20), 5, 50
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

def plain_longest(x, y):
    """別の作り：2本の文章の全部の位置を順に見て、いちばん長い続きを出す"""
    best = 0; old = np.zeros(len(y) + 1, int)
    for a in x:
        new = np.zeros(len(y) + 1, int); new[1:] = np.where(y == a, old[:-1] + 1, 0); best = max(best, int(new.max())); old = new
    return best


def one_group(rep, seed, habit, change=CHANGE, short=SHORT, long=LONG):
    """元50本（番号0〜49）と写し250本の文章。写し c 本目（1〜5）の番号は 50×c＋元の番号"""
    T = write_texts(np.random.default_rng([seed, 1, rep]), habit, ORIGINS * (COPIES + 1)); g = np.random.default_rng([3486, seed, rep])
    z = g.integers(short, long + 1, ORIGINS); at = (g.random(ORIGINS) * (LENGTH - z + 1)).astype(int)
    for f in range(ORIGINS):
        w = T[f, at[f]:at[f] + z[f]].copy()
        for c in range(1, COPIES + 1):
            b = int(g.random() * (LENGTH - z[f] + 1)); T[ORIGINS * c + f, b:b + z[f]] = reword(w, g.random(z[f]) < change, g.integers(1, KINDS, z[f]))
    return T


def pair_list():
    f = np.arange(ORIGINS); a = [(f, ORIGINS * c + f) for c in range(1, COPIES + 1)]
    b = [(ORIGINS * c + f, ORIGINS * e + f) for c in range(1, COPIES + 1) for e in range(c + 1, COPIES + 1)]
    return [tuple(np.concatenate(v) for v in zip(*q)) for q in (a, b)]


def go(seed, sets, **kw):
    """集まり×（元と写しの線ごと、写しどうしの線ごと）の見逃す割合（%）"""
    h = make_habit(seed); o = []
    for r in range(sets):
        T = one_group(r, seed, h, **kw); p, m = longest(T); d = dict(zip(p.tolist(), m.tolist())); v = []
        for x, y in pair_list():
            q = np.array([d.get(k, 0) for k in (x * len(T) + y).tolist()]); v += [100 * (q < k).mean() for k in LINES]
        o.append(v)
    return np.array(o)


def formula(line, change=CHANGE, short=SHORT, long=LONG):
    """1字ずつ残る割合から出す見逃し（%）。写しどうしは、2本とも変わらないか、たまたま同じ字へ変わったときに同じ字が残る"""
    f = lambda keep: 100 * np.mean([no_run(z, line, keep) for z in range(short, long + 1)])
    a, b = f(1 - change), f((1 - change) ** 2 + change ** 2 / (KINDS - 1)); return {"origin": a, "between": b, "times": b / a}


def summary(a, line):
    i = LINES.index(line); x, y = a[:, i], a[:, i + 3]
    return {"origin": mean_band(x), "between": mean_band(y), "times": ratio_band(y, x), "gap_pt": mean_band(y - x)}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; a = go(FIELD_SEED, SETS)
    out["main"] = {str(k): {**summary(a, k), "formula": formula(k)} for k in LINES}

    # 別の作りとの照らし合わせ：1つ目の集まりの、始めの10の元の150組
    T = one_group(0, FIELD_SEED, make_habit()); p, m = longest(T); d = dict(zip(p.tolist(), m.tolist())); n = bad = 0
    for x, y in pair_list():
        for i, j in zip(x, y):
            if i % ORIGINS < 10:
                v = plain_longest(T[i], T[j]); n += 1; bad += (v if v >= 8 else 0) != d.get(int(i * len(T) + j), 0)
    out["plain_check"] = {"pairs": n, "mismatch": int(bad)}

    cases = [{"name": "main", "change_pct": 10, "size": "30-200", **summary(a, 16), "formula": formula(16)}]
    for name, pct, kw in (("change5", 5, {"change": .05}), ("change20", 20, {"change": .2}), ("change30", 30, {"change": .3}), ("change50", 50, {"change": .5}),
                          ("size30", 10, {"short": 30, "long": 30}), ("size100", 10, {"short": 100, "long": 100}), ("size200", 10, {"short": 200, "long": 200})):
        cases.append({"name": name, "change_pct": pct, "size": str(kw.get("short", "30-200")), **summary(go(FIELD_SEED, 60, **kw), 16), "formula": formula(16, **kw)})
    out["cases"] = cases; again = []
    for sd in REMAKE:
        q = summary(go(sd, 100), 16); again.append({"seed": sd, **{k: q[k][0] for k in q}})
    out["remake"] = {k: low_high(again, k) for k in again[0] if k != "seed"}

    with open(RES / "a3486_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "remake.csv", again)
    write_csv(RES / "cases.csv", [{"name": c["name"], "change_pct": c["change_pct"], "size": c["size"], "origin_missed_pct": c["origin"][0], "between_missed_pct": c["between"][0],
                                   "times": c["times"][0], "times_low": c["times"][1], "times_high": c["times"][2], "formula_origin_pct": c["formula"]["origin"],
                                   "formula_between_pct": c["formula"]["between"], "formula_times": c["formula"]["times"]} for c in cases])
    write_csv(DATA / "per_set.csv", [{"set": r + 1, **{f"{k}_missed_pct_{x}": v[i + 3 * j] for j, k in enumerate(("origin", "between")) for i, x in enumerate(LINES)}} for r, v in enumerate(a)])

    key = [Patch(facecolor=BLUE, edgecolor=BLUE, label="元と写しの組"), Patch(facecolor="white", edgecolor=BLUE, hatch="////", label="写しどうしの組"),
           Line2D([], [], color=GRAY, lw=2.2, ls="--", label="式の値"), Line2D([], [], color=INK, lw=1, label="95%の幅")]

    def draw(ax, i, c, nd=1):
        bar(ax, i - .2, c["origin"], .36, nd, "%", **FILL); bar(ax, i + .2, c["between"], .36, nd, "%", **HATCH)
        for s, k in ((-.2, "origin"), (.2, "between")):
            ax.plot([i + s - .19, i + s + .19], [c["formula"][k]] * 2, color=GRAY, lw=2.2, ls="--")

    def times(c):
        return f"{round_half_up(c['times'][0], 1):.1f}倍"

    # 図1：線ごと
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); ax.set_ylim(0, 90)
    for i, k in enumerate(LINES):
        draw(ax, i, out["main"][str(k)])
    ax.set_xticks(range(3), [f"線{k}字\n（{times(out['main'][str(k)])}）" for k in LINES]); ax.set_ylabel("見逃す組の割合（%）")
    ax.legend(handles=key, frameon=False, fontsize=9, loc="upper left"); ax.set_title("写しどうしの組の方が見逃しは多いが、何倍かは線で変わる（この場）", fontsize=12)
    save(fig, "a3486_by_line.png", SRC + "。言いかえ1割、30〜200字、200の集まり", y=-.04)

    # 図2・図3：言いかえの割合、使い回しの字数
    by = {c["name"]: c for c in cases}
    for file, names, ticks, lab, title in (
            ("a3486_by_change.png", ("change5", "main", "change20", "change30", "change50"), ("5%", "1割", "2割", "3割", "5割"), "写しごとの言いかえの割合（かっこは写しどうし÷元と写し）", "言いかえが増えると、どちらの組もほとんど見逃すようになり、差が縮む（この場）"),
            ("a3486_by_size.png", ("size30", "size100", "size200"), ("30字", "100字", "200字"), "使い回し1か所の字数（かっこは写しどうし÷元と写し）", "200字では元と写しの見逃しがほぼ0なので、何倍かだけが大きくなる")):
        fig, ax = plt.subplots(figsize=(9.5 if len(names) > 3 else 8.5, 4.6)); ax.set_ylim(0, 112)
        for i, k in enumerate(names):
            draw(ax, i, by[k])
        ax.set_xticks(range(len(names)), [f"{t}\n（{times(by[k])}）" for t, k in zip(ticks, names)]); ax.set_xlabel(lab); ax.set_ylabel("見逃す組の割合（%）")
        ax.set_title(title, fontsize=12, pad=28); ax.legend(handles=key, frameon=False, fontsize=9, loc="lower center", ncol=4, bbox_to_anchor=(.5, .99))
        save(fig, file, SRC + ("。線16字、30〜200字" if len(names) > 3 else "。線16字、言いかえ1割"), y=-.04)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
