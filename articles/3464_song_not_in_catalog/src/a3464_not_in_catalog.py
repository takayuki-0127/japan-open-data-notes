"""3464 目録にない曲を口ずさんだとき、いちばん違いの少ない曲に寄せる決まりで1か所の違いまでを「見つかった」とすると、何%が別の曲に化けるのか？（旋律の探し方）

同じ作り方で作った5,001〜10,000曲目から口ずさみ、5,000曲の目録に1か所の違いまでの曲が1つでもあれば「化けた」と数える。
音の数、偏り、目録の大きさ、許す違いの数、書き方、間違い、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, sing, slip, find, find_near, chance, mean_band, q_inv, field_check, rounded, round_half_up, save,
                    THREE, FIVE, WIDTH, WEAK, MAIN, STRONG, FIELD_SEED, FIELD_EXPECTED, SONGS, RES, DATA, ORANGE, PURPLE, GRAY, INK)

SRC = "出典：作成者が置いた架空の曲の目録（記事3464。乱数の種 3453）"
REMAKE = [345301, 345302, 345303, 345304, 345305]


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


def pct(v):
    """割合（%）と95%の幅。0と100で止める"""
    return [min(max(100 * a, 0.0), 100.0) for a in mean_band(v)]


def gap(a, b):
    """同じ回どうしの差（ポイント）と95%の幅"""
    return [100 * v for v in mean_band(np.asarray(a, float) - np.asarray(b, float))]


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def bar(ax, p, b, width, face, nd=1, unit="", **kw):
    """棒と95%の幅と値"""
    ax.bar(p, b[0], width, **{"color": face, "edgecolor": face, "linewidth": 1.2, **kw})
    ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
    ax.text(p, b[2] + ax.get_ylim()[1] * .015, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def outside(field, n, wrong=0.0):
    """目録にない曲（5,001〜10,000曲目）から口ずさんだ n 音。間違いの割合も置ける"""
    S, who, at, e = field; x = sing(S, who + SONGS, at, n)
    return slip(x, e, wrong) if wrong else x


def row(name, C, x, way=WIDTH, bias=MAIN):
    a, b = find(C, x, way)[0], find_near(C, x, way)[0]
    f = 100 * float((1 - (1 - chance(x, way, bias)) ** ((C.shape[1] - x.shape[1] + 1) * len(C))).mean())
    return a, b, {"name": name, "notes": x.shape[1], "songs": len(C), "exact_pct": pct(a > 0), "near_pct": pct(b > 0), "gain_pt": gap(b > 0, a > 0), "exact_formula_pct": f,
                  "near_one_pct": pct(b == 1), "exact_left": a.mean(), "near_left": b.mean(), "near_left_median": q_inv(b, .5)}


def plain_check(C, x, a, b, times=60):
    """別の作り：目録の続きを1つずつ照らして違う所の数を数え、食い違いの数を返す"""
    w = np.lib.stride_tricks.sliding_window_view(np.diff(C.astype(int), axis=1), x.shape[1] - 1, 1); bad = 0
    for i in range(times):
        miss = (w != np.diff(x[i])).sum(2).min(1); bad += int((miss == 0).sum()) != int(a[i]); bad += int((miss < 2).sum()) != int(b[i])
    return {"values": times * 2, "mismatch": bad}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; rows = []
    for nm, bias in (("weak", WEAK), ("main", MAIN), ("strong", STRONG)):
        F = make_field(FIELD_SEED, bias); C = F[0][:SONGS]
        for n in (9, 10, 11, 12, 13):
            x = outside(F, n); a, b, r = row(nm, C, x, bias=bias); rows.append(r)
            if (nm, n) != ("main", 9):
                continue
            two = find_near(C, x, WIDTH, None, 2)[0]; out["main"] = r; out["plain_check"] = plain_check(C, x, a, b)
            out["by_allowed"] = [{"allowed": k, "pct": pct(v > 0), "left": v.mean()} for k, v in enumerate((a, b, two))]
            edges = (0, 1, 2, 6, 21, 101, 5001); out["near_left_groups_pct"] = [100 * ((b >= p) & (b < q)).mean() for p, q in zip(edges, edges[1:])]
            out["near_left_max"] = b.max()
            out["by_catalog"] = [row("catalog", C[:N], x)[2] for N in (500, 1000, 2500)] + [r]
            out["other_ways"] = [row(w, C, x, way)[2] for w, way in (("three", THREE), ("five", FIVE))]
            out["wrong10"] = row("wrong10", C, outside(F, 9, .1))[2]; del out["wrong10"]["exact_formula_pct"]
            y = slip(sing(F[0], F[1], F[2], 9), F[3], .05); t, h = find_near(C, y, WIDTH, F[1])
            out["song_in_catalog_wrong5"] = {"true_song_found_pct": pct(h), "other_only_pct": pct((t > 0) & ~h), "nothing_pct": pct(t == 0)}
            write_csv(DATA / "per_ask.csv", [{"ask": i + 1, "outside_song": F[1][i] + SONGS + 1, "exact_left": a[i], "near_left": b[i], "two_left": two[i]} for i in range(len(b))])
    out["by_notes"] = rows
    again = []
    for seed in REMAKE:
        F = make_field(seed, MAIN); C = F[0][:SONGS]; z = {"seed": seed}
        for n in (9, 13):
            x = outside(F, n); a = find(C, x, WIDTH)[0]; b = find_near(C, x, WIDTH)[0]; z[f"exact{n}"] = 100 * (a > 0).mean(); z[f"near{n}"] = 100 * (b > 0).mean(); z[f"near_one{n}"] = 100 * (b == 1).mean()
        t, h = find_near(C, slip(sing(F[0], F[1], F[2], 9), F[3], .05), WIDTH, F[1]); z["in_catalog_other_only"] = 100 * ((t > 0) & ~h).mean(); again.append(z)
    out["remake"] = {k: [min(a[k] for a in again), max(a[k] for a in again)] for k in again[0] if k != "seed"}
    with open(RES / "a3464_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_notes.csv", [{"bias": r["name"], "notes": r["notes"], "exact_pct": r["exact_pct"][0], "exact_low": r["exact_pct"][1], "exact_high": r["exact_pct"][2], "exact_formula_pct": r["exact_formula_pct"],
                                      "near_pct": r["near_pct"][0], "near_low": r["near_pct"][1], "near_high": r["near_pct"][2], "near_one_pct": r["near_one_pct"][0], "near_left": r["near_left"]} for r in rows])
    write_csv(RES / "by_catalog.csv", [{"songs": r["songs"], "exact_pct": r["exact_pct"][0], "near_pct": r["near_pct"][0], "near_low": r["near_pct"][1], "near_high": r["near_pct"][2]} for r in out["by_catalog"]])
    write_csv(RES / "remake.csv", again)

    key = [Line2D([], [], color=ORANGE, marker="o", label="違いを許さない"), Line2D([], [], color=PURPLE, marker="s", label="1か所の違いまで許す"), Line2D([], [], color=INK, lw=1, label="95%の幅（印とほぼ同じ大きさ）")]
    # 図1：音の数と偏り
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    for ax, nm, t in zip(axes, ("weak", "main", "strong"), ("弱い偏り", "主の偏り", "強い偏り")):
        a = [r for r in rows if r["name"] == nm]; n = [r["notes"] for r in a]
        for k, col, mk, up in (("exact_pct", ORANGE, "o", 7), ("near_pct", PURPLE, "s", 7)):
            v = np.array([r[k] for r in a]); ax.errorbar(n, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, marker=mk, ms=6, ecolor=INK, elinewidth=1, capsize=2)
            for i in (0, 2, 4):
                if k == "near_pct" or v[i, 0] > 6:
                    ax.annotate(show(v[i, 0]), (n[i], v[i, 0]), (6, up), textcoords="offset points", fontsize=9)
        ax.set_ylim(0, 106); ax.set_xlim(8.6, 13.8); ax.set_xticks(n); ax.set_xlabel("口ずさんだ音の数"); ax.set_title(t, fontsize=11.5); ax.grid(axis="y", color="#e6e6e3", lw=.6)
    axes[0].set_ylabel("別の曲が「見つかる」割合（%）"); fig.legend(handles=key, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, .945))
    fig.suptitle("目録にない曲が別の曲に化ける割合は、音の数と偏りで大きく変わる（音の幅の書き方）", y=1.0, fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "a3464_by_notes.png", SRC)

    # 図2：残る別の曲の数
    fig, ax = plt.subplots(figsize=(8.2, 4.3)); g = out["near_left_groups_pct"]; ax.set_ylim(0, 36)
    ax.bar(range(6), g, .64, color=["white"] + [PURPLE] * 5, edgecolor=PURPLE, linewidth=1.4)
    for i, v in enumerate(g):
        ax.text(i, v + .7, show(v, 2) + "%", ha="center", fontsize=9.5)
    ax.set_xticks(range(6), ["0曲\n（化けない）", "1曲だけ", "2〜5曲", "6〜20曲", "21〜100曲", "101曲以上"]); ax.set_xlabel("1か所の違いまで許して残る別の曲の数"); ax.set_ylabel("4,000回のうちの割合（%）")
    ax.legend(handles=[Patch(color=PURPLE, label="別の曲が残る（化ける）"), Patch(facecolor="white", edgecolor=PURPLE, label="1曲も残らない")], frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1曲だけ残っても、目録にない曲なので当たりではない（9音、主の偏り）", fontsize=12); save(fig, "a3464_left.png", SRC, y=-0.07)

    # 図3：許す数と目録の大きさ
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"width_ratios": [3, 4]}); ax = axes[0]; ax.set_ylim(0, 112)
    for r, kw in zip(out["by_allowed"], ({"face": ORANGE}, {"face": PURPLE}, {"face": "white", "edgecolor": PURPLE, "hatch": "//"})):
        bar(ax, r["allowed"], r["pct"], .6, **kw)
    ax.set_xticks(range(3), ["許さない", "1か所まで", "2か所まで"]); ax.set_xlabel("許す違いの数（目録5,000曲）"); ax.set_ylabel("別の曲が「見つかる」割合（%）"); ax = axes[1]
    for i, r in enumerate(out["by_catalog"]):
        bar(ax, i - .2, r["exact_pct"], .36, ORANGE); bar(ax, i + .2, r["near_pct"], .36, PURPLE)
    ax.set_xticks(range(4), ["500曲", "1,000曲", "2,500曲", "5,000曲"]); ax.set_xlabel("目録の曲の数")
    fig.legend(handles=[Patch(color=ORANGE, label="違いを許さない"), Patch(color=PURPLE, label="1か所の違いまで許す"), Patch(facecolor="white", edgecolor=PURPLE, hatch="//", label="2か所の違いまで許す"), Line2D([], [], color=INK, lw=1, label="95%の幅")],
               loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, .945))
    fig.suptitle("許す違いが多いほど、目録が大きいほど、別の曲に化ける（9音、主の偏り）", y=1.0, fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "a3464_allowed_and_catalog.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
