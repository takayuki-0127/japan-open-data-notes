"""3618：芝生に入らない人が増えるときの踏み跡の広さ。使い方：python a3618_stay_out.py のあと python a3618_stay_out.py check"""
import copy, csv, json, sys
from common import *

VAR = {"別の6か所の出入り口": dict(gates=GATES_B), "感じ方のぶれを5%に": dict(feel=0.05), "踏まれていない草の歩きにくさを1.6に": dict(hard=1.6), "16方向に進める": dict(ways=16)}
SEEDS = (360901, 360902, 360903, 360904, 360905)
R4 = lambda v: round_half_up(v, 4)
band = lambda v: [R4(x) for x in mean_band(v)]                      # 平均・幅の下・幅の上
pct = lambda a, b: [R4(100 * x) for x in ratio_band(a, b)]          # 平均どうしの割り算（%）と幅
area = lambda s, line=LINE: cells(trail(s["trod"], line)).astype(float)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def write_json(name, d):
    (RES / name).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def checked(s):
    got = rounded(field_check(s)); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def lawn_map(ax, layers, title, gates=GATES):
    """芝生の地図。layers は（マス, 色, 名前）の並びで、後のものを上に塗る"""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    im = np.ones((SIDE, SIDE, 3)) * np.array(to_rgb("#f3f5ee")); im[~GRASS] = to_rgb("#d6d5cf")
    for m, c, _ in layers:
        im[m] = to_rgb(c)
    ax.imshow(im, origin="lower", interpolation="nearest"); ax.set_title(title, fontsize=11, pad=15)
    for (x, y), n in zip(gates, "ABCDEF"):
        dx, dy = (0, -1.7) if y == 0 else (0, 1.7) if y == SIDE - 1 else (-1.7, 0) if x == 0 else (1.7, 0)
        ax.plot(x, y, "o", color=INK, ms=4, clip_on=False); ax.text(x + dx, y + dy, n, ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    for v in ax.spines.values():
        v.set_visible(False)
    return [Patch(color=c, label=n) for _, c, n in layers]


SOURCE = "作成者が置いた架空の芝生（乱数の種 3609）"


SHARES = (0, .1, .2, .3, .4, .5, .6, .7)
key = lambda p: f"{int(round(p * 10))}割"


def crossing(ps, v):
    """割合どおり（1−p）との上下が入れかわる区間"""
    up = [x > 100 * (1 - p) for p, x in zip(ps, v)]
    return [[key(ps[i]), key(ps[i + 1])] for i in range(1, len(ps) - 1) if up[i] != up[i + 1]]


def run(runs, seed, ps, **kw):
    o = {}; base = None; res = {}
    for p in ps:
        s = simulate(runs, seed=seed, stay_out=p, **kw); res[p] = s; base = s if p == 0 else base
        o[key(p)] = {"cells": band(area(s)), "percent": pct(area(s), area(base)), "percent_line30": pct(area(s, .3), area(base, .3)), "percent_line70": pct(area(s, .7), area(base, .7)), "proportional": R4(100 * (1 - p))}
    return o, res


def main():
    fc = checked(simulate(keep_at=(30, 100))); o, res = run(RUNS, FIELD_SEED, SHARES); g = res[0]["passes"][:, GRASS] / 3000; n0 = (g >= .03).sum(1)
    for p in SHARES:
        a = area(res[p]); q = o[key(p)]; q["guide_line_percent_of_people"] = R4(3 / (1 - p)); q["cells_over_guide_in_base"] = band((g >= .03 / (1 - p)).sum(1)); q["guide_percent"] = pct((g >= .03 / (1 - p)).sum(1), n0)
        q["lawns_over_proportional"] = int((a > (1 - p) * area(res[0])).sum()); q["lawns_zero"] = int((a == 0).sum()); print(p, q, flush=True)
    write_json("a3618_main.json", {"field_check": fc, "by_share": o, "crossing": crossing(SHARES, [o[key(p)]["percent"][0] for p in SHARES])})
    write_csv(RES / "by_share.csv", ["入らない人", "踏み跡のマス", "幅の下", "幅の上", "0割のときの何%", "%の幅の下", "%の幅の上", "割合どおりなら_%", "線3割_%", "線7割_%", "踏み跡が続く目安の線_人の%", "0割の芝生で目安の線を超えるマスの割合_%", "割合どおりより残った芝生", "踏み跡が0の芝生"],
              [[k, *q["cells"], *q["percent"], q["proportional"], q["percent_line30"][0], q["percent_line70"][0], q["guide_line_percent_of_people"], q["guide_percent"][0], q["lawns_over_proportional"], q["lawns_zero"]] for k, q in o.items()])
    write_csv(DATA / "lawns.csv", ["芝生"] + [f"入らない人{key(p)}" for p in SHARES], [[i + 1] + [int(area(res[p])[i]) for p in SHARES] for i in range(RUNS)])
    fig_share()
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.9))
    for ax, p in zip(axs, (0, .3, .5, .7)):
        m = trail(res[p]["trod"])[0]; lawn_map(ax, [(m, ORANGE if p else BLUE, "")], (f"入らない人が{key(p)}" if p else "全員が入る") + f"（{int(m.sum())}マス）")
    fig.suptitle("1つ目の芝生の、3,000人のあとの踏み跡", y=1.06); save(fig, "a3618_maps.png", f"60通りのうち番号がいちばん始めの芝生。灰色はふちの舗装路。{SOURCE}")


def fig_share():
    o = json.loads((RES / "a3618_main.json").read_text(encoding="utf-8"))["by_share"]
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.array(SHARES) * 10; v = np.array([o[key(p)]["percent"] for p in SHARES])
    ax.plot(x, 100 * (1 - np.array(SHARES)), ":", color=INK, lw=1.8, label="入る人の割合どおりなら"); ax.plot(x[1:], v[1:, 0], "o-", color=ORANGE, lw=2, label="踏み跡の広さ"); ax.vlines(x[1:], v[1:, 1], v[1:, 2], color=INK, lw=1.2)
    ax.plot([0], [100], "o", color=BLUE, ms=9, label="全員が入るとき（100%）", zorder=4); ax.plot([0, 1], v[:2, 0], color=ORANGE, lw=2, zorder=1)
    for i in (3, 5, 7):
        ax.annotate(f"{v[i, 0]:.1f}%", (x[i], v[i, 0]), xytext=(8, 7) if i != 5 else (-46, -14), textcoords="offset points", fontsize=10)
    ax.set_xlabel("芝生に入らない人（割）"); ax.set_ylabel("踏み跡の広さ（%）"); ax.set_ylim(0, 110); ax.legend(frameon=False, loc="upper right"); ax.set_title("この場では、3割なら割合より残り、5割なら割合より減る")
    save(fig, "a3618_by_share.png", f"縦線は芝生60通りの幅。{SOURCE}")


def check():
    ps = (0, .3, .4, .5, .7); o = {"same_entrants": {}, "remake": {}, "cases": {}}; base = simulate(30)
    for p in (.3, .5, .7):
        n = int(round(300 / (1 - p))); s = simulate(30, groups=n, stay_out=p); o["same_entrants"][key(p)] = {"people": n * 10, "cells": band(area(s)), "percent": pct(area(s), area(base))}
    print(o, flush=True)
    for sd in SEEDS[:3]:
        o["remake"][str(sd)] = run(30, sd, ps)[0]
    o["remake_range"] = {key(p): [f(o["remake"][str(s)][key(p)]["percent"][0] for s in SEEDS[:3]) for f in (min, max)] for p in ps[1:]}; print(o["remake_range"], flush=True)
    for k, v in VAR.items():
        o["cases"][k] = run(20, FIELD_SEED, ps, **v)[0]; print(k, [o["cases"][k][key(p)]["percent"] for p in ps], flush=True)
    for t in ("remake", "cases"):
        for k in o[t]:
            o.setdefault("crossing", {})[k] = crossing(ps, [o[t][k][key(p)]["percent"][0] for p in ps])
    write_json("a3618_check.json", o)
    write_csv(RES / "check.csv", ["確かめ", "中身", "入らない人", "踏み跡のマス", "0割のときの何%", "%の幅の下", "%の幅の上", "線3割_%", "線7割_%"],
              [[g, k, q, x["cells"][0], *x["percent"], x["percent_line30"][0], x["percent_line70"][0]] for g, t in (("作り直し", "remake"), ("置き方", "cases")) for k, c in o[t].items() for q, x in c.items()])
    m = json.loads((RES / "a3618_main.json").read_text(encoding="utf-8"))["by_share"]; fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.array(ps) * 10
    for (k, c), mk in zip(o["cases"].items(), "os^D"):
        ax.plot(x, [c[key(p)]["percent"][0] for p in ps], mk + "-", color=GRAY, lw=1.2, ms=6, mfc="white", label=k)
    ax.plot(x, [m[key(p)]["percent"][0] for p in ps], "o-", color=ORANGE, lw=2.2, label="主な置き方"); ax.plot(x, 100 - 10 * x, ":", color=INK, lw=1.8, label="入る人の割合どおりなら")
    ax.set_xlabel("芝生に入らない人（割）"); ax.set_ylabel("踏み跡の広さ（全員が入るときを100%）"); ax.set_ylim(0, 110); ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("置き方を変えたとき")
    save(fig, "a3618_cases.png", f"灰色は芝生20通り、だいだい色は60通り。{SOURCE}")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
