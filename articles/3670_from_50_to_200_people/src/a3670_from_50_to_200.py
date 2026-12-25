"""3670 ほしい品を3つ書く会の人数が50人から200人に増えると、2人どうしの取りかえと輪の取りかえとで、取りかえられる人の割合はそれぞれどう動くのか？（ほしい物の交換会）

共通の場（場の種3669）の人数だけを変える。この場面だけの乱数は引かない。
25・50・100人は1,000回、200人は300回。逆の例として、会場の品の6%を書く会も数える。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (draw_wants, hot_items, best_any, best_short, rings_of, short_rings, people_in, field_check, rounded, FIELD_EXPECTED,
                    mean_band, ratio_band, q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3670）。50人が1品ずつ持ち寄る架空の会（乱数の種 3669）"
REDO = range(366901, 366904)


def r4(v): return round_half_up(v, 4)
def band(v): return [r4(t) for t in mean_band(v)]
def rband(a, b): return [r4(t) for t in ratio_band(a, b)]
def two(w): return people_in(best_short(w, 2))
def any_ring(w): return people_in(rings_of(best_any(w)))
def spread(rows, key): return [min(r[key] for r in rows), max(r[key] for r in rows)]


def wcsv(path, rows):
    """値・幅の下・幅の上の3つが並んだ所は、_low・_high の列に分けて書く"""
    flat = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list): o[k], o[k + "_low"], o[k + "_high"] = v
            else: o[k] = v
        flat.append(o)
    with open(path, "w", encoding="utf-8") as f:
        ks = list(flat[0]); f.write(",".join(ks) + "\n")
        for x in flat:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def bar_line(ax, x, b):
    """幅の線"""
    ax.plot([x, x], b[1:], color=INK, lw=1.3)


def check_field(out):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    assert out["field_check"]["all_equal"]


SIZES = (25, 50, 100, 200)


def fairs_of(n): return 300 if n == 200 else 1000


def count(n, seed=3669, top=3, share=None, fairs=None):
    W = draw_wants(seed, fairs or fairs_of(n), n, top, share)
    a = np.array([two(w) for w in W]); b = np.array([any_ring(w) for w in W]); pairs = np.array([len(short_rings(w, 2)) for w in W])
    return {"people": n, "fairs": len(W), "wants": top, "two_pct": band(a / n * 100), "any_pct": band(b / n * 100), "two_people": band(a), "any_people": band(b),
            "wanted_pct": band([len(np.unique(w)) / n * 100 for w in W]), "pairs": band(pairs)}


def main():
    out = {}; check_field(out)
    rows = [count(n) for n in SIZES]
    for r in rows:
        n = r["people"]; r["pairs_formula"] = r4(n * (n - 1) / 2 * (3 / (n - 1)) ** 2); r["wanted_formula_pct"] = r4(100 * (1 - (1 - 3 / (n - 1)) ** (n - 1)))
    def moved(k):                 # 50人と200人は別々に引いた会なので、2つの幅を合わせる
        p, q = rows[1][k], rows[3][k]; d = q[0] - p[0]; h = float(np.hypot(p[2] - p[0], q[2] - q[0])); return [r4(d), r4(d - h), r4(d + h)]
    out["from_50_to_200_point"] = {k: moved(k) for k in ("two_pct", "any_pct")}
    out["main"] = rows; wcsv(RES / "by_people.csv", rows)
    redo = [{"seed": s, **{f"{k}_{n}": v[k][0] for n, v in ((n, count(n, s)) for n in SIZES) for k in ("two_pct", "any_pct", "two_people")}} for s in REDO]
    out["remake"] = {"runs": redo, "range": {k: spread(redo, k) for k in redo[0] if k != "seed"}}
    six = [rows[1]] + [count(n, top=n * 6 // 100) for n in (100, 200)]
    keys = [k for k in rows[0] if not k.endswith("formula") and k != "wanted_formula_pct"]
    six = [{k: r[k] for k in keys} for r in six]
    out["six_percent"] = six
    hot = [{"hot_share_pct": h, **count(n, share=h / 100, fairs=300)} for h in (40, 60) for n in (50, 100, 200)]
    out["hot"] = hot
    wcsv(RES / "variants.csv", [{"case": "会場の品の6%を書く", **r} for r in six] + [{"case": f"人気の2割に票の{r['hot_share_pct']}%", **{k: r[k] for k in keys}} for r in hot])
    wcsv(DATA / "remake.csv", redo)

    lab = [f"{n}人" for n in SIZES]; x = np.arange(4)
    # ---- 図1：割合と人数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5)); ax = axes[0]
    for k, col, nm in (("any_pct", ORANGE, "どんな長さの輪でも"), ("two_pct", BLUE, "2人の組だけ")):
        ax.plot(x, [r[k][0] for r in rows], "o-", color=col, lw=2.2, label=nm, zorder=3)
        for xi, r in zip(x, rows):
            bar_line(ax, xi, r[k]); ax.text(xi, r[k][0] + 3.5, f"{round_half_up(r[k][0], 1)}%", ha="center", fontsize=9.5)
    ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("取りかえられた人の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="center right"); ax.set_title("割合：2人の組だけは下がり、輪はほぼ同じ", fontsize=12)
    ax = axes[1]; ax.bar(x, [r["two_people"][0] for r in rows], width=.55, color=BLUE, label="2人の組だけ")
    for xi, r in zip(x, rows):
        bar_line(ax, xi, r["two_people"]); ax.text(xi, r["two_people"][2] + .15, f"{round_half_up(r['two_people'][0], 1)}人", ha="center", fontsize=9.5)
        ax.plot([xi + .18] * 3, [d[f"two_people_{r['people']}"] for d in redo], "o", ms=3.5, color=GRAY, label="作り直し3通り" if xi == 0 else None)
    ax.set_ylim(0, 11.5); ax.set_ylabel("取りかえられた人（人）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2); ax.set_title("人数：2人の組だけは、平均7〜9人にとどまる", fontsize=12)
    for ax in axes: ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("会の人数"); ax.set_xlim(-.5, 3.5)
    fig.tight_layout(); save(fig, "a3670_by_people.png", SRC.replace("50人が", "25〜200人が") + "。黒い線は平均の幅")

    # ---- 図2：逆の例 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); x3 = np.arange(3); w = .36
    for d, rr, col, nm in ((-w / 2, rows[1:], BLUE, "書く数は3つのまま"), (w / 2, six, BROWN, "会場の品の6%を書く（3つ・6つ・12）")):
        ax.bar(x3 + d, [r["two_pct"][0] for r in rr], width=w * .95, color=col, label=nm)
        for xi, r in zip(x3 + d, rr):
            bar_line(ax, xi, r["two_pct"]); ax.text(xi, r["two_pct"][2] + .7, f"{round_half_up(r['two_pct'][0], 1)}%", ha="center", fontsize=9.5)
    ax.set_xticks(x3); ax.set_xticklabels(lab[1:]); ax.set_xlabel("会の人数"); ax.set_ylabel("2人の組だけで取りかえられた人の割合（%）"); ax.set_ylim(0, 54)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("書く数も人数に合わせて増やすと、向きが逆になる")
    save(fig, "a3670_six_percent.png", SRC.replace("50人が", "50〜200人が") + "。黒い線は平均の幅")

    # ---- 図3：人気の偏り ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    for ax, k, col, top, tt in ((axes[0], "two_pct", BLUE, 20, "2人の組だけ"), (axes[1], "any_pct", ORANGE, 105, "どんな長さの輪でも")):
        for rr, ls, mk, nm in ((rows[1:], "-", "o", "偏りなし"), (hot[:3], "--", "s", "人気の2割に票の40%"), (hot[3:], ":", "^", "人気の2割に票の60%")):
            ax.plot(x3, [r[k][0] for r in rr], ls=ls, marker=mk, color=col, lw=2, label=nm)
            for xi, r in zip(x3, rr): bar_line(ax, xi, r[k])
        ax.set_xticks(x3); ax.set_xticklabels(lab[1:]); ax.set_xlabel("会の人数"); ax.set_ylim(0, top); ax.set_ylabel("取りかえられた人の割合（%）"); ax.set_title(tt, fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    fig.tight_layout(); save(fig, "a3670_popular.png", SRC.replace("50人が", "50〜200人が") + "。黒い線は平均の幅")
    (RES / "a3670_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
