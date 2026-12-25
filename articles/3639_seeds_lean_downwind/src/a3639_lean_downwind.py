"""3639 種の7割・9割が風下の側へ飛ぶと、風下・風上の端と株の数はどうなるか（種の飛び方）

共通の場（場の種3633）で、1粒ごとに、置いた割合で風下の側（半円）、残りは風上の側へ飛ぶ。半円の中の向きは同じ割合。
風下（風上）の端は、真ん中のマスからいちばん風下（風上）の株までの、風の向きに沿った距離。場面で足す乱数はない。
"""
import math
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


SRC = "出典：作成者が置いた架空のデータ（記事3639）。場の乱数の種 3633"
SHARES, RUNS, YEARS = (.5, .6, .7, .8, .9), 400, 20


def tilt(p):
    """向きの乱数 w が p より小さければ風下（横の正の側）の半円、大きければ風上の半円"""
    return lambda w: np.where(w < p, w / p * np.pi - np.pi / 2, np.pi / 2 + (w - p) / (1 - p) * np.pi)


def ends(x, y):
    return [max(x.max(), 0), max(-x.min(), 0), (y.max() - y.min()) / 2, x.max() - x.min()] if len(x) else [0] * 4


def many(p, count=RUNS, seed=FIELD_SEED, **kw):
    """風下の端・風上の端・直角の向きの端・風下から風上までの長さ［回×4］、株の数、1回目の場所、年ごとの端の平均"""
    A, N, xy, by = [], [], None, np.zeros((YEARS + 1, 2)); by[0] = 1
    for i in range(count):
        def watch(t, x, y):
            if len(x):
                by[t] += (max(x.max(), 0) / count, max(-x.min(), 0) / count)
        if i == 0:
            by[1:] = 0
        n, _, x, y = grow(i, seed=seed, angle=tilt(p), watch=watch, **kw); A.append(ends(x, y)); N.append(n[-1])
        if i == 0:
            xy = (x, y)
    return np.array(A, float), np.array(N), xy, by


def against(a, b):
    """片寄りのない場 b に対する倍率（平均どうしの割り算。同じ番号の回を組にする）"""
    k = ("down", "up", "side", "length"); r = {f"{n}_ratio": ratio_band(a[0][:, j], b[0][:, j]) for j, n in enumerate(k)}
    return r | {"plants_ratio": ratio_band(a[1], b[1]), "down_over_up": ratio_band(a[0][:, 0], a[0][:, 1])}


def level(a):
    return {n: mean_band(a[0][:, j]) for j, n in enumerate(("down", "up", "side", "length"))} | {"plants": mean_band(a[1]), "gone_runs": int((a[1] == 0).sum())}


def line_speed(p, seeds=3.0, mean=2.0):
    """式：混み合いを無視したとき、ずっと先の年に、風下の側へ1年に進む距離（m）。p は風下の側へ飛ぶ割合"""
    s = mean * math.sqrt(2 / math.pi); g = np.linspace(1e-3, 4, 40000); up = np.array([0.5 * (1 + math.erf(s * v / math.sqrt(2))) for v in g])
    grow_rate = 2 * np.exp(s * s * g * g / 2) * (p * up + (1 - p) * (1 - up)); return float(((np.log(seeds) + np.log(grow_rate)) / g).min())


def pm(r):
    """比を、片寄りなしからの増え減り（%）の文字にする"""
    v = 100 * (r - 1); return ("＋" if v > 0 else "−") + ru(abs(v)) + "%"


def main():
    out = {"field_check": check(), "formula_beyond_5m_pct": {k: 100 * float(beyond(k, 5)) for k in ("near", "wide", "far")}}
    D = {p: many(p) for p in SHARES}; b = D[.5]; print("main", flush=True)
    out["main"] = {f"{100 * p:.0f}": level(D[p]) for p in SHARES}
    for p in SHARES[1:]:
        a = D[p]; q = out["main"][f"{100 * p:.0f}"]; q |= against(a, b)
        q["longer_m"] = float(a[0][:, 0].mean() - b[0][:, 0].mean()); q["shorter_m"] = float(b[0][:, 1].mean() - a[0][:, 1].mean())
        q["runs_down_not_longer"] = int((a[0][:, 0] <= b[0][:, 0]).sum()); q["runs_up_not_shorter"] = int((a[0][:, 1] >= b[0][:, 1]).sum()); q["runs_plants_not_fewer"] = int((a[1] >= b[1]).sum())
    v = line_speed(.5); out["formula"] = {f"{100 * p:.0f}": {"down_m_per_year": line_speed(p), "up_m_per_year": line_speed(1 - p), "down_ratio": line_speed(p) / v, "up_ratio": line_speed(1 - p) / v} for p in SHARES}
    five = {f"{100 * p:.0f}": [float((D[p][3][t] - D[p][3][t - 5])[j] / 5) for t in (20,) for j in (0, 1)] for p in SHARES}; out["last5years_m_per_year"] = five
    out["redo_100runs"], out["kinds_100runs"] = {}, {}
    for s in REDO:
        z = many(.5, 100, s); out["redo_100runs"][s] = {f"{100 * p:.0f}": against(many(p, 100, s), z) for p in (.7, .9)}
    print("redo", flush=True)
    for k, kw in KINDS.items():
        z, *a = (many(p, 100, **kw) if kw else (D[p][0][:100], D[p][1][:100]) for p in (.5, .7, .9)); out["kinds_100runs"][k] = {n: against(v, z) for n, v in zip(("70", "90"), a)}
    r = lambda p, key: [f(v[p][key][0] for v in out["redo_100runs"].values()) for f in (min, max)]
    out["redo_range"] = {f"{p}_{k}": r(p, k) for p in ("70", "90") for k in ("down_ratio", "up_ratio", "plants_ratio")}
    finish(out, "a3639_main.json")

    K = ("down_ratio", "up_ratio", "plants_ratio")
    write_csv(RES / "by_share.csv", ["downwind_share_pct", "down_m", "up_m", "side_m", "length_m", "plants", "down_ratio", "up_ratio", "plants_ratio", "formula_down_ratio", "formula_up_ratio"],
              [[k, *(q[n][0] for n in ("down", "up", "side", "length", "plants")), *((q[n][0] if n in q else 1.0) for n in K), out["formula"][k]["down_ratio"], out["formula"][k]["up_ratio"]] for k, q in out["main"].items()])
    write_csv(RES / "checks.csv", ["setting", "downwind_share_pct", "down_ratio", "up_ratio", "plants_ratio"],
              [[f"作り直し{k}" if isinstance(k, int) else k, p, *(q[n][0] for n in K)] for g in ("redo_100runs", "kinds_100runs") for k, d in out[g].items() for p, q in d.items()])
    write_csv(DATA / "runs.csv", ["run", *(f"{n}_{100 * p:.0f}" for p in (.5, .7, .9) for n in ("down_m", "up_m", "plants"))], [[i + 1, *(int(u) for p in (.5, .7, .9) for u in (*D[p][0][i, :2], D[p][1][i]))] for i in range(RUNS)])
    write_csv(DATA / "by_year.csv", ["year", *(f"{n}_{100 * p:.0f}" for p in (.5, .7, .9) for n in ("down_m", "up_m"))], [[t, *(float(u) for p in (.5, .7, .9) for u in D[p][3][t])] for t in range(YEARS + 1)])

    # ---- 図1：端と株の数 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"width_ratios": [2.1, 1]}); lab = ["片寄りなし", "7割が風下へ", "9割が風下へ"]; P = ("50", "70", "90"); Y = [2, 1, 0]
    for y, p in zip(Y, P):
        q = out["main"][p]; c = BLUE if p == "50" else ORANGE; ax[0].barh(y, q["down"][0], color=c, height=0.55); ax[0].barh(y, -q["up"][0], color=c, height=0.55, alpha=0.6)
        for sgn, n in ((1, "down"), (-1, "up")):
            e = "" if p == "50" else f"\n（{pm(q[n + '_ratio'][0])}）"; ax[0].text(sgn * (q[n][0] + 1.5), y, f"{ru(q[n][0])}m{e}", ha="left" if sgn > 0 else "right", va="center", fontsize=9.5)
        ax[1].barh(y, q["plants"][0], color=c, height=0.55); e = "" if p == "50" else f"\n（{pm(q['plants_ratio'][0])}）"; ax[1].text(q["plants"][0] + 80, y, f"{ru(q['plants'][0], 0)}株{e}", va="center", fontsize=9.5)
    for q in ax:
        q.set_yticks(Y); q.set_ylim(-0.5, 2.5)
    ax[0].set_yticklabels(lab); ax[1].set_yticklabels([]); ax[0].axvline(0, color=INK, lw=1); ax[0].set_xlim(-66, 76); ax[0].set_xticks([-60, -40, -20, 0, 20, 40, 60]); ax[0].set_xticklabels(["60", "40", "20", "0", "20", "40", "60"])
    ax[0].set_xlabel("← 風上　真ん中のマスからの距離（m）　風下 →"); ax[0].set_title("20年後の風上の端と風下の端"); ax[1].set_xlim(0, 5700); ax[1].set_xlabel("株の数"); ax[1].set_title("20年後の株の数"); fig.tight_layout()
    save(fig, "a3639_ends_and_plants.png", SRC + "。400回の平均。（　）は片寄りなしと比べた値")

    # ---- 図2：1回目の場所 ----
    fig, ax = plt.subplots(1, 3, figsize=(11.4, 4.2), sharex=True, sharey=True); r = max(np.abs(np.concatenate(D[p][2])).max() for p in (.5, .7, .9)) + 4
    for q, p, t in zip(ax, (.5, .7, .9), lab):
        x, y = D[p][2]; dots(q, x, y, BLUE if p == .5 else ORANGE, 1.4); q.plot(0, 0, "+", color=INK, ms=12, mew=1.8); q.set_xlim(-r, r); q.set_ylim(-r, r)
        q.set_title(f"{t}：{len(x):,}株", fontsize=11.5); q.set_xlabel("← 風上　横の位置（m）　風下 →"); q.legend([plt.Line2D([], [], marker="s", ls="", ms=4, color=BLUE if p == .5 else ORANGE), plt.Line2D([], [], marker="+", ls="", ms=9, mew=1.6, color=INK)], ["株", "真ん中のマス"], fontsize=8.5, frameon=False, loc="lower left")
    ax[0].set_ylabel("縦の位置（m）"); fig.suptitle("20年後の株の場所（くり返しの1回目）", y=0.99, fontsize=12.5); fig.tight_layout()
    save(fig, "a3639_map_run1.png", SRC, y=-0.05)

    # ---- 図3：割合を動かす ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4)); X = [50, 60, 70, 80, 90]; get = lambda k: [100 * (out["main"][str(x)][k][0] if x > 50 else 1.0) for x in X]
    ax.plot(X, get("down_ratio"), color=ORANGE, marker="o", label="風下の端"); ax.plot(X, get("up_ratio"), color=ORANGE, marker="o", mfc="white", ls="--", label="風上の端"); ax.plot(X, get("plants_ratio"), color=ORANGE, marker="s", ls="-.", mfc="white", label="株の数")
    for k, l in (("down_ratio", "計算の比（端）"), ("up_ratio", None)):
        ax.plot(X, [100 * out["formula"][str(x)][k] for x in X], color=INK, ls=":", lw=1.3, label=l)
    ax.plot([50], [100], "o", color=BLUE, ms=9, zorder=4, label="片寄りなし"); ax.set_ylim(0, 145); ax.set_xticks(X); ax.set_xlabel("風下の側へ飛ぶ種の割合（%）"); ax.set_ylabel("片寄りなしを100とした値（%）")
    ax.set_title("延びる側より、縮む側のほうが大きく動く"); ax.legend(fontsize=9, frameon=False, loc="lower left", ncol=2)
    save(fig, "a3639_by_share.png", SRC + "。400回の平均どうしの割り算")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
