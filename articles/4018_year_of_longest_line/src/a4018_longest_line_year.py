"""4018 原ごとに、輪の線の長さの合計がいちばん長くなる年と、90年目に残る長さの割合を数える。

20〜90年目を1年おきに見る。いちばん長い年は原ごとに1つ（同じ長さなら早い年）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, arcs, look_many, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, FIELDS, RATE, SPEED, LAST, TURN, WIDE, line_by_formula,
                    width_of_mean, round_half_up, save, DATA, RES, BLUE, GRAY, INK, LIGHT)

ART = 4018
YEARS_SEEN = np.arange(20, 91)
MAIN_FIELDS = 500
SEEDS = [ART * 100 + j for j in range(1, 6)]
SRC = "出典：作成者が置いた架空のデータ（記事4018）。架空の草の原、乱数の種 4017"


def r4(v):
    return round_half_up(v, 4)


def clean(x):
    """小数を四捨五入で4桁にそろえる"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return r4(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([clean(r) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        n = {len(r) for r in csv.reader(f)}
    assert len(n) == 1, path


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def near(born, place, wide=WIDE):
    """輪どうしの、中心の離れと向き（端は反対側につながる）。1つの原で1回だけ作り、どの年にも使う"""
    g = (place[None] - place[:, None] + wide / 2) % wide - wide / 2
    d = np.hypot(g[..., 0], g[..., 1])
    np.fill_diagonal(d, np.inf)
    return born, place, d, np.arctan2(g[..., 1], g[..., 0]), wide


def rings(f, year, speed=SPEED):
    """輪ごとの、半径・切れはしの数・残る角度（ラジアン）・丸ごとか。共通の場の作りと同じ数え方を、輪をまとめて計算する"""
    born, place, d, way, wide = f
    n = int(np.searchsorted(born, year))
    r = speed * (year - born[:n])
    if n and 4 * r.max() >= wide:                      # 輪が原の半分に届くときは、共通の場の作りで数える
        _, who, _, w = arcs(born, place, year, speed, wide)
        return r, np.bincount(who, minlength=n), np.bincount(who, w, n), np.bincount(who, w >= TURN, n) > 0
    d = d[:n, :n]
    R = r[:, None]
    buried = (r >= d + R).any(1)                       # ほかの円の内側に全部入った輪
    i, j = np.nonzero((np.abs(d - R) < r) & ~buried[:, None])
    dd, ri = d[i, j], r[i]
    h = np.arccos(np.clip((dd * dd + ri * ri - r[j] ** 2) / (2 * dd * ri), -1, 1))
    a = (way[i, j] - h) % TURN + 20.0 * i              # 輪ごとに20ずつずらし、1本の列で続けて調べる
    o = np.argsort(a)
    a, i, far = a[o], i[o], np.maximum.accumulate(a[o] + 2 * h[o])
    pieces, angle = np.zeros(n, int), np.zeros(n)
    if len(i):
        first = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
        last = np.r_[first[1:], len(i)] - 1
        size = last - first + 1
        far = np.maximum(far, np.repeat(far[last] - TURN, size))
        nxt = np.empty(len(i))
        nxt[:-1] = a[1:]
        nxt[last] = a[first] + TURN
        gap = nxt - far
        ok = gap > 0
        pieces = np.bincount(i[ok], minlength=n)
        angle = np.bincount(i[ok], gap[ok], n)
    whole = ~buried
    whole[i] = False
    pieces[whole] = 1
    angle[whole] = TURN
    return r, pieces, angle, whole


def counts(f, year, speed=SPEED):
    """生まれた輪・残る輪・切れはし・丸ごとの輪・線の長さの合計（m）"""
    r, p, a, w = rings(f, year, speed)
    return len(r), int((p > 0).sum()), int(p.sum()), int(w.sum()), float((a * r).sum())


def look_years(years, seed=FIELD_SEED, fields=FIELDS, rate=RATE, speed=SPEED, wide=WIDE, last=LAST):
    """原ごと・年ごとの counts。{年: 原×5項目の表}"""
    out = np.empty((len(years), fields, 5))
    for k in range(fields):
        f = near(*make_field(seed, k, rate, last=last, wide=wide), wide)
        for t, T in enumerate(years):
            out[t, k] = counts(f, T, speed)
    return dict(zip(years, out))


def same_as_common(years, fields):
    """まとめて計算した値が、共通の場の作りと同じか"""
    A = look_years(years, fields=fields)
    gap, same = 0.0, True
    for T in years:
        B = look_many(T, fields=fields)
        same &= bool((A[T][:, :4] == B[:, :4]).all())
        gap = max(gap, float(np.abs(A[T][:, 4] - B[:, 4]).max()))
    return {"fields": fields, "years": list(years), "counts_equal": same, "length_gap_below_1e_6_m": gap < 1e-6}


def curves(years, fields, seed=FIELD_SEED, rate=RATE, speed=SPEED, last=90):
    """原ごとの、見る年ごとの線の長さの合計（m）"""
    return np.array([X[:, 4] for X in look_years([float(T) for T in years], seed, fields, rate, speed, last=last).values()]).T


def q(x, p):
    return float(np.quantile(x, p, method="inverted_cdf"))


def peak(C, years, at=90):
    """いちばん長い年の散らばりと、at 年目の長さ÷いちばん長い時の長さ"""
    years = np.asarray(years)
    y = years[C.argmax(1)]
    left = 100 * C[:, int(np.flatnonzero(years == at)[0])] / C.max(1)
    m = C.mean(0)
    return {"year_low": int(y.min()) if years.dtype.kind == "i" else float(y.min()), "year_q10": q(y, .1), "year_q50": q(y, .5),
            "year_q90": q(y, .9), "year_high": float(y.max()), "year_mean": float(y.mean()),
            "left_pct": float(left.mean()), "left_ci": width_of_mean(left), "left_q10": q(left, .1), "left_q50": q(left, .5), "left_q90": q(left, .9),
            "left_pooled_pct": float(100 * C[:, int(np.flatnonzero(years == at)[0])].sum() / C.max(1).sum()),
            "longest_mean_m": float(C.max(1).mean()), "mean_line_peak_year": float(years[m.argmax()]), "mean_line_peak_m": float(m.max()),
            "mean_line_left_pct": float(100 * m[int(np.flatnonzero(years == at)[0])] / m.max()),
            "fields_longest_at_end": int((y == years[-1]).sum())}


def formula(rate=RATE, speed=SPEED, at=90):
    """平均の線の山の年と、at 年目の長さ÷山の長さ（式）"""
    top = (2 / (rate / WIDE ** 2 * np.pi * speed ** 2)) ** (1 / 3)
    return {"peak_year": float(top), "left_pct": float(100 * line_by_formula(at, rate, speed) / line_by_formula(top, rate, speed))}


def main():
    out = {"field_check": checked(), "same_as_common": same_as_common((30, 60, 90), 200)}
    Y = YEARS_SEEN
    C = curves(Y, MAIN_FIELDS)
    top = Y[C.argmax(1)]
    left = 100 * C[:, -1] / C.max(1)
    out["main"] = peak(C, Y)
    out["formula"] = formula()
    out["inside_48_62_pct"] = 100 * float(((top >= 48) & (top <= 62)).mean())

    # ---- 場の作り直し（300の原ずつ、5通り） ----
    out["redo"] = [{"seed": s, **peak(curves(Y, 300, s), Y)} for s in SEEDS]

    # ---- 別の種の1,500の原 ----
    out["fields1500"] = peak(curves(Y, 1500, ART * 100 + 11), Y)

    # ---- 見る年の刻み ----
    half = np.arange(20, 90.25, 0.5)
    H = np.empty((200, len(half)))
    H[:, ::2] = C[:200]
    H[:, 1::2] = curves(half[1::2], 200)
    steps = [{"step": "1年おき（500の原）", **peak(C, Y)}, {"step": "2年おき（500の原）", **peak(C[:, ::2], Y[::2])},
             {"step": "5年おき（500の原）", **peak(C[:, ::5], Y[::5])},
             {"step": "1年おき（始めの200の原）", **peak(C[:200], Y)}, {"step": "0.5年おき（同じ200の原）", **peak(H, half)}]
    out["steps"] = steps
    write_csv(RES / "step_of_years.csv", steps)

    # ---- 置き方を1つ変える（200の原）。山が90年より後になりうる2つは、120年まで引き直して見る ----
    var = [{"changed": "主な場（始めの200の原）", "seen_until": 90, **peak(C[:200], Y), "formula_peak_year": formula()["peak_year"]}]
    long = np.arange(40, 121)
    for name, kw, late in (("1年に平均0.5つ", {"rate": 0.5}, True), ("1年に平均2つ", {"rate": 2.0}, False),
                           ("1年に10cm", {"speed": 0.1}, True), ("1年に40cm", {"speed": 0.4}, False)):
        fy = formula(**kw)["peak_year"]
        var.append({"changed": name, "seen_until": 90, **peak(curves(Y, 200, **kw), Y), "formula_peak_year": fy})
        if late:
            var.append({"changed": name, "seen_until": 120, **peak(curves(long, 200, last=120, **kw), long), "formula_peak_year": fy})
    out["variants"] = var
    write_csv(RES / "variants.csv", var)

    # ---- 山の年と、90年目に残る割合のつながり ----
    groups = []
    for name, m in (("40年代まで", top < 50), ("50年代", (top >= 50) & (top < 60)), ("60年目から", top >= 60)):
        groups.append({"peak_year": name, "fields": int(m.sum()), "left_mean_pct": float(left[m].mean()), "left_q50_pct": q(left[m], .5)})
    out["by_peak_year"] = groups
    count = np.bincount(top - 20, minlength=71)
    write_csv(DATA / "peak_year_by_field.csv", [{"field": k + 1, "peak_year": int(t), "longest_m": float(C[k].max()), "length_90_m": float(C[k, -1]),
                                                 "left_pct": float(left[k])} for k, t in enumerate(top)])
    line = [{"year": int(t), "mean_m": float(C[:, i].mean()), "q10_m": q(C[:, i], .1), "q90_m": q(C[:, i], .9), "formula_m": float(line_by_formula(t))}
            for i, t in enumerate(Y)]
    write_csv(DATA / "length_by_year.csv", line)
    out["length_by_year_5"] = line[::5]

    # ---- 図1：原ごとの線と平均の線 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    for k in range(40):
        ax.plot(Y, C[k], color=LIGHT, lw=0.8, zorder=1, label="1つずつの原（始めの40）" if k == 0 else None)
        ax.plot(top[k], C[k].max(), "o", color=GRAY, ms=4, zorder=2, label="その原のいちばん長い年" if k == 0 else None)
    ax.plot(Y, C.mean(0), color=BLUE, lw=2.6, zorder=3, label="500の原の平均")
    ax.plot(Y, line_by_formula(Y), color=INK, lw=1.2, ls=":", zorder=4, label="平均の式")
    ax.set_xlabel("見る年（年目）"); ax.set_ylabel("残る線の長さの合計（m）")
    ax.set_xlim(20, 90); ax.set_ylim(0, 1500)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("いちばん長い年は、原ごとにずれる")
    save(fig, "a4018_length_by_year.png", SRC)

    # ---- 図2：いちばん長い年の散らばり ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.bar(Y, count, color=LIGHT, width=0.85, label="その年がいちばん長い原の数（500のうち）")
    f = out["main"]
    ax.plot([out["formula"]["peak_year"]] * 2, [0, count.max() * 1.18], color=INK, lw=1.4, ls=":", label=f"平均の線の山（式）{r4(out['formula']['peak_year']):.1f}年目")
    ymax = count.max() * 1.42
    ax.annotate("", xy=(f["year_q10"], count.max() * 1.08), xytext=(f["year_q90"], count.max() * 1.08), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2))
    ax.text(f["year_q90"] + 1, count.max() * 1.08, f"真ん中の8割\n{f['year_q10']:.0f}〜{f['year_q90']:.0f}年目", ha="left", va="center", color=BLUE, fontsize=10)
    ax.set_xlim(35, 85); ax.set_ylim(0, ymax)
    ax.set_xlabel("線の長さの合計がいちばん長い年（年目）"); ax.set_ylabel("原の数")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a4018_peak_year.png", SRC + "。20〜90年目を1年おきに見た")

    # ---- 図3：90年目に残る割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    n, _, _ = ax.hist(left, bins=np.arange(0, 100, 5), color=LIGHT, edgecolor="white", label="原の数（500のうち）")
    ax.axvline(f["left_pct"], color=BLUE, lw=2.2, label=f"原ごとの割合の平均 {r4(f['left_pct']):.1f}%")
    ax.axvline(out["formula"]["left_pct"], color=INK, lw=1.4, ls=":", label=f"平均の線で割った値（式）{r4(out['formula']['left_pct']):.1f}%")
    ax.set_xlabel("90年目の長さ÷その原のいちばん長い時の長さ（%）"); ax.set_ylabel("原の数")
    ax.set_xlim(0, 95); ax.set_ylim(0, n.max() * 1.12)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    save(fig, "a4018_left_at_90.png", SRC)
    out["left_highest_pct"], out["left_lowest_pct"] = float(left.max()), float(left.min())

    with open(RES / "a4018_main.json", "w", encoding="utf-8") as g:
        json.dump(clean(out), g, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
