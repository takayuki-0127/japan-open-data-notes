"""3638 刈った帯が種に越えられる回が半分を下回るのは、帯の幅が何mからか（種の飛び方）

共通の場（場の種3633）の真ん中から横へ10m の所に、縦にどこまでも続く帯を置く。帯の中のマスでは株が育たない。
15年の終わりに、帯の向こうに1株でもあれば「越えた」。幅は1m刻み（まれに遠くへ飛ぶ形は2m刻み）。場面で足す乱数はない。
"""
import csv
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from common import (grow, distance, edge_mean, field_check, rounded, mean_band, ratio_band, share_band, q_inv, reach, pack, far_speed, beyond, round_half_up,
                    FIELD_EXPECTED, FIELD_SEED, START, HALF, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

REDO = (363301, 363302, 363303, 363304, 363305)
KINDS = {"もとのまま": {}, "ばらつく": {"kernel": "wide"}, "まれに遠くへ飛ぶ": {"kernel": "far"}, "種2粒": {"seeds": 2.0}, "種4粒": {"seeds": 4.0},
         "種の数がみな同じ": {"equal": True}, "親が枯れずに残る": {"stay": True}, "始めが25株": {"start": [(i, j) for i in range(-2, 3) for j in range(-2, 3)]}}


def write_csv(path, head, rows):
    """小数は6桁。名前にコンマが入れば囲む。書いたあと読み直して、列の数を確かめる"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}, path


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def ru(v, nd=1):
    """図に書く数字：四捨五入して、3けたごとにコンマ"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def dots(ax, x, y, color, size=1.0, **kw):
    ax.scatter(x, y, s=size, marker="s", lw=0, color=color, **kw); ax.set_aspect("equal")


SRC = "出典：作成者が置いた架空のデータ（記事3638）。場の乱数の種 3633"
GAP, YEARS, RUNS = 10, 15, 400
JPK = {"near": "近くにそろう", "wide": "ばらつく", "far": "まれに遠くへ飛ぶ"}
COL = {"near": BLUE, "wide": GREEN, "far": PURPLE}
WIDTHS = {"near": range(2, 8), "wide": range(8, 15), "far": (20, 36, 38, 40, 42, 44)}
KEY = (("near", 4), ("near", 5), ("wide", 11), ("wide", 12))


def strip(w):
    return lambda x, y: ~((x >= GAP) & (x < GAP + w))


def crossed(kernel, w, count=RUNS, seed=FIELD_SEED, years=(YEARS,), keep=None, **kw):
    """years の各年の終わりに、帯の向こうに株があった回の数"""
    hit = np.zeros(len(years), int)
    for i in range(count):
        def watch(t, x, y):
            if t in years:
                hit[years.index(t)] += bool((x >= GAP + w).any())
        q = grow(i, kernel=kernel, seed=seed, years=max(years), land=strip(w), watch=watch, **kw)
        if keep is not None and i == 0:
            keep.append(q[2:])
    return hit


def share(c, n):
    return {"runs": int(c), "of": n, "pct": share_band(int(c), n)}


def first_below_half(d):
    """1m刻みの幅で、越えた回が初めて半分を下回る幅"""
    return next((w for w, v in d.items() if v["pct"][0] < 50), None)


def around_half(f, pair):
    """pair の2つの幅を数え、半分をまたぐ所が見つかるまで、狭い側か広い側へ1mずつ動かす"""
    d = {w: f(w) for w in pair}
    while d[min(d)]["pct"][0] < 50:
        d[min(d) - 1] = f(min(d) - 1)
    while d[max(d)]["pct"][0] >= 50:
        d[max(d) + 1] = f(max(d) + 1)
    return dict(sorted(d.items()))


def main():
    out = {"field_check": check(), "formula_beyond_5m_pct": {k: 100 * float(beyond(k, 5)) for k in ("near", "wide", "far")}}; first = {}
    by = {}
    for k, ws in WIDTHS.items():
        by[k] = {}
        for w in ws:
            keep = []; by[k][w] = share(crossed(k, w, keep=keep)[0], RUNS); first[k, w] = keep[0]
        print(k, flush=True)
    out["by_width"] = by
    out["main"] = {"answer_near_m": first_below_half(by["near"]), "answer_wide_m": first_below_half(by["wide"]),
                   "drop_near_4_to_5_points": by["near"][4]["pct"][0] - by["near"][5]["pct"][0], "drop_wide_11_to_12_points": by["wide"][11]["pct"][0] - by["wide"][12]["pct"][0]}
    # 作り直し5通り（答えが割合の境なので、ここは400回のまま）
    out["redo_400runs"] = {f"{k}_{w}": {s: 100 * int(crossed(k, w, seed=s)[0]) / RUNS for s in REDO} for k, w in KEY}
    out["redo_400runs"]["far_40"] = {s: 100 * int(crossed("far", 40, count=100, seed=s)[0]) / 100 for s in REDO}
    out["redo_range"] = {k: [min(v.values()), max(v.values())] for k, v in out["redo_400runs"].items()}
    out["redo_100runs_far_40"] = out["redo_400runs"].pop("far_40"); print("redo", flush=True)
    # 年：はじめの200回を20年まで進め、10・15・20年の終わりを見る
    out["by_year_200runs"] = {f"{k}_{w}": {t: share(c, 200) for t, c in zip((10, 15, 20), crossed(k, w, count=200, years=(10, 15, 20)))} for k, w in KEY}; print("year", flush=True)
    # 決まりを1つ変える（100回）。答えの幅が動くかを見るため、幅を1mずつ動かす
    ck = {}
    for name, kw in KINDS.items():
        if "kernel" in kw:
            continue
        ck[name] = {}
        for k, pair in (("near", (4, 5)), ("wide", (11, 12))):
            d = around_half(lambda w: share(crossed(k, w, count=100, **kw)[0], 100), pair); ck[name][k] = {"pct": {w: v["pct"][0] for w, v in d.items()}, "first_below_half_m": first_below_half(d)}
        print(name, flush=True)
    out["kinds_100runs"] = ck
    finish(out, "a3638_main.json")

    write_csv(RES / "by_width.csv", ["flight", "strip_width_m", "crossed_runs", "runs", "pct", "pct_lo", "pct_hi"], [[JPK[k], w, v["runs"], v["of"], *v["pct"]] for k in by for w, v in by[k].items()])
    write_csv(RES / "by_year.csv", ["flight", "strip_width_m", "year", "crossed_runs", "runs", "pct", "pct_lo", "pct_hi"],
              [[JPK[key.split("_")[0]], key.split("_")[1], t, v["runs"], v["of"], *v["pct"]] for key, d in out["by_year_200runs"].items() for t, v in d.items()])
    write_csv(RES / "kinds.csv", ["setting", "flight", "strip_width_m", "crossed_pct_100runs"], [[n, JPK[k], w, p] for n, d in ck.items() for k in d for w, p in d[k]["pct"].items()])
    write_csv(RES / "redo.csv", ["flight", "strip_width_m", "field_seed", "crossed_pct_400runs"], [[JPK[key.split("_")[0]], key.split("_")[1], s, p] for key, d in out["redo_400runs"].items() for s, p in d.items()])
    write_csv(DATA / "map_run1.csv", ["flight", "strip_width_m", "x_m", "y_m"], [[JPK[k], w, int(a), int(b)] for k, w in (("near", 5), ("wide", 5)) for a, b in zip(*(first[k, w] if (k, w) in first else keep_one(k, w)))])

    # ---- 図1：帯の幅と越えた割合 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    for q, ks in ((ax[0], ("near", "wide")), (ax[1], ("far",))):
        for k in ks:
            w = list(by[k]); v = np.array([by[k][i]["pct"] for i in w]); q.fill_between(w, v[:, 1], v[:, 2], color=COL[k], alpha=0.18, lw=0); q.plot(w, v[:, 0], color=COL[k], marker="o", ms=5, label=JPK[k])
        q.axhline(50, color=INK, ls=":", lw=1.2); q.set_ylim(0, 105); q.set_xlabel("帯の幅（m）"); q.legend(fontsize=9.5, frameon=False, loc="lower left")
    ax[0].set_ylabel("15年の終わりに越えられていた回（%）"); ax[0].set_xticks(range(2, 15))
    for k, w, dx, dy in (("near", 5, 0.25, 6), ("wide", 12, 0.35, 6)):
        ax[0].annotate(f"{w}mで {ru(by[k][w]['pct'][0], 2)}%", (w, by[k][w]["pct"][0]), xytext=(w + dx, by[k][w]["pct"][0] + dy), fontsize=9.5, color=INK)
    ax[0].text(2.1, 52, "半分", fontsize=9); ax[0].set_title("近くにそろう・ばらつく"); ax[1].set_title("まれに遠くへ飛ぶ（横軸の幅が違う）", fontsize=12); fig.tight_layout()
    save(fig, "a3638_by_width.png", SRC + "。400回。薄い面は幅")

    # ---- 図2：1回目の株の場所（帯の幅5m） ----
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.7), sharex=True, sharey=True); pos = {k: first[k, 5] if (k, 5) in first else keep_one(k, 5) for k in ("near", "wide")}
    r = max(reach(*p) for p in pos.values()) + 3
    for q, k in zip(ax, pos):
        x, y = pos[k]; q.axvspan(GAP - 0.5, GAP + 4.5, color=GRAY, alpha=0.45, lw=0, label="刈った帯（幅5m）"); dots(q, x, y, COL[k], 3, label=JPK[k])
        n = int((x >= GAP + 5).sum()); q.set_title(f"{JPK[k]}：帯の向こうに{n}株", fontsize=11.5); q.set_xlim(-r, r); q.set_ylim(-r, r); q.set_xlabel("横の位置（m）"); q.legend(loc="upper left", fontsize=8.5, frameon=False, markerscale=2)
    ax[0].set_ylabel("縦の位置（m）"); fig.suptitle("同じ幅5mの帯の、15年後（くり返しの1回目）", y=0.99, fontsize=12.5); fig.tight_layout()
    save(fig, "a3638_map_run1.png", SRC, y=-0.05)

    # ---- 図3：答えの幅が動く ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); names = list(ck); Y = np.arange(len(names))[::-1]
    for k, dy in (("near", 0.13), ("wide", -0.13)):
        v = [ck[n][k]["first_below_half_m"] for n in names]; main_w = out["main"][f"answer_{k}_m"]; ax.axvline(main_w, color=COL[k], ls=":", lw=1.2)
        ax.scatter(v, Y + dy, s=70, color=[COL[k] if n == names[0] else GRAY for n in names], edgecolor=COL[k], lw=1.6, zorder=3, label=f"{JPK[k]}（点線は400回の答え {main_w}m）")
        for a, b in zip(v, Y + dy):
            ax.text(a + 0.22, b, f"{a}m", va="center", fontsize=9.5)
    ax.set_yticks(Y); ax.set_yticklabels(names); ax.set_xlim(0, 18); ax.set_ylim(-0.6, len(names) - 0.4); ax.set_xlabel("越えた回が半分を下回る、いちばん狭い帯の幅（m）"); ax.set_title("決まりを1つ変えると、答えの幅も動く（100回ずつ）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, "a3638_answer_moves.png", SRC, y=-0.12)
    print("all_equal", out["field_check"]["all_equal"])


def keep_one(k, w):
    return grow(0, kernel=k, years=YEARS, land=strip(w))[2:]


if __name__ == "__main__":
    main()
