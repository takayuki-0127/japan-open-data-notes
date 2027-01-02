"""4017 残っている切れはしを1本1つの輪と数えると、生まれた輪・まだ残っている輪の数の何倍になるかを数える。

切れはしは、残る線の続いた1本。丸ごとの輪も1本と数える。弧の両端は計算で出し、向きを刻まない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, arcs, look_many, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, FIELDS, RATE, SPEED,
                    LAST, TURN, WIDE, on_grid, look, draw_field, round_half_up, save, DATA, RES, BLUE, GRAY, INK, LIGHT)

ART = 4017
SEEDS = [ART * 100 + j for j in range(1, 6)]
SRC = "出典：作成者が置いた架空のデータ（記事4017）。架空の草の原、乱数の種 4017"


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


def ratio(a, b):
    """全部の原を合わせた割合（和÷和）、その幅（1.96×標準誤差、原を1つの単位にする）、原ごとの割合の平均"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    q = a.sum() / b.sum()
    e = a - q * b
    ok = b > 0
    return {"value": float(q), "ci": float(1.96 * e.std(ddof=1) / np.sqrt(len(a)) / b.mean()),
            "mean_by_field": float((a[ok] / b[ok]).mean())}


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


def whole_by_formula(year, rate=RATE, speed=SPEED, age_from=0.0, age_to=None):
    """丸ごとの輪が、生まれた輪に占める割合の平均（式）。生まれて s 年の輪の線にふれる相手の数の平均を出し、年で平均する。
    あとから生まれた相手（u 年）は離れが s−u と s＋u の間、先に生まれた相手は離れが s＋u までのときに線にふれる"""
    age_to = year if age_to is None else age_to
    x, w = np.polynomial.legendre.leggauss(60)
    s = age_from + (x + 1) * (age_to - age_from) / 2
    touch = 2 * s ** 3 + ((s + year) ** 3 - (2 * s) ** 3) / 3
    return float((w / 2 * np.exp(-rate / WIDE ** 2 * np.pi * speed ** 2 * touch)).sum())


def ratio_by_formula(year, rate=RATE, speed=SPEED):
    """切れはしの数の平均÷生まれた輪の数の平均（式）。丸ごとの輪を除く切れはしは、線の両端が輪どうしの交わる点なので、
    消えずに残る交わりの数の平均と同じになる。それに丸ごとの輪の割合を足す"""
    a = rate / WIDE ** 2 * np.pi * speed ** 2 * year ** 3
    return a * np.exp(-a / 3) + whole_by_formula(year, rate, speed)


def two(X):
    """生まれた輪に対する倍と、残る輪に対する倍"""
    return ratio(X[:, 2], X[:, 0]), ratio(X[:, 2], X[:, 1])


def born_inside(born, place, year):
    """year 年目までに生まれた輪のうち、生まれた時に、ほかの輪の円の内側だった輪の数"""
    n = int(np.searchsorted(born, year))
    g = (place[:n, None] - place[None, :n] + WIDE / 2) % WIDE - WIDE / 2
    return int((np.hypot(g[..., 0], g[..., 1]) < SPEED * (born[:n, None] - born[None, :n])).any(1).sum())


def grid_pieces(k, year, n_dir):
    """向きを刻む別の数え方で、切れはしを数える"""
    ok = on_grid(*make_field(FIELD_SEED, k), year, n_dir)[0]
    starts = (ok & ~np.roll(ok, 1, axis=1)).sum(1)
    return int(starts.sum() + ok.all(1).sum())


def main():
    out = {"field_check": checked(), "same_as_common": same_as_common((30, 60, 90), 200)}
    six = (15, 30, 45, 60, 75, 90)
    sweep_years = sorted(set(range(15, 91, 5)) | set(range(50, 81)))
    base = look_years(sweep_years)
    redo = [look_years(six + (72, 73, 74), seed=s) for s in SEEDS]
    big = look_years((60, 75, 90), seed=ART * 100 + 11, fields=10000)

    # ---- 主な値と、場の作り直し ----
    rows = []
    for T in six:
        X = base[T]
        a, b = two(X)
        R = np.array([[q["value"] for q in two(Z[T])] for Z in redo])
        rows.append({"year": T, "born": X[:, 0].mean(), "left": X[:, 1].mean(), "pieces": X[:, 2].mean(), "whole": X[:, 3].mean(),
                     "per_born": a["value"], "per_born_ci": a["ci"], "per_born_by_field": a["mean_by_field"], "per_born_formula": ratio_by_formula(T),
                     "per_born_redo_low": R[:, 0].min(), "per_born_redo_high": R[:, 0].max(),
                     "per_left": b["value"], "per_left_ci": b["ci"], "per_left_by_field": b["mean_by_field"],
                     "per_left_redo_low": R[:, 1].min(), "per_left_redo_high": R[:, 1].max(),
                     "fields_pieces_below_born_pct": 100 * (X[:, 2] < X[:, 0]).mean(),
                     "fields_pieces_equal_born_pct": 100 * (X[:, 2] == X[:, 0]).mean()})
    out["fields10000"] = [{"year": T, "per_born": a["value"], "per_born_ci": a["ci"], "per_left": b["value"], "per_left_ci": b["ci"]}
                          for T in big for a, b in [two(big[T])]]
    out["main"] = rows
    write_csv(RES / "pieces_per_ring.csv", rows)

    # ---- 1年おき：生まれた輪の数を下回り始める年 ----
    sweep = []
    for T in sweep_years:
        a, b = two(base[T])
        sweep.append({"year": T, "per_born": a["value"], "per_born_ci": a["ci"], "per_left": b["value"], "per_left_ci": b["ci"]})
    out["sweep"] = sweep
    out["formula_by_year"] = {T: ratio_by_formula(T) for T in range(50, 81)}
    near = [r for r in sweep if 50 <= r["year"] <= 80]
    first = next(r["year"] for r in near if r["year"] > 60 and r["per_born"] < 1)
    redo_first = [next(T for T in (72, 73, 74) if two(Z[T])[0]["value"] < 1) for Z in redo]
    out["first_year_below_1"] = {"main": first, "redo": redo_first}
    out["highest_year"] = {"per_born": max(near, key=lambda r: r["per_born"])["year"], "per_left": max(near, key=lambda r: r["per_left"])["year"]}
    write_csv(DATA / "ratio_by_year.csv", sweep)

    # ---- 輪1つの切れはしの数、円の内側に生まれた輪、短い切れはし（始めの1,000の原。短い切れはしは2,000の原） ----
    by_ring, inside, short = [], [], []
    for T in (30, 60, 90):
        h, ins, n_all, n_1000, p_1000, p_long, seen = np.zeros(5), 0, 0, 0, 0, 0, 0
        for k in range(FIELDS):
            f = make_field(FIELD_SEED, k)
            r, who, _, w = arcs(*f, T)
            long = w * r[who] >= 2
            if k < 1000:
                h += np.bincount(np.minimum(np.bincount(who, minlength=len(r)), 4), minlength=5)
                ins += born_inside(*f, T); n_1000 += len(r); p_1000 += len(who)
            n_all += len(r); p_long += int(long.sum()); seen += len(np.unique(who[long]))
        by_ring.append({"year": T, **{f"pieces{i}_pct": 100 * v for i, v in enumerate(h / h.sum())}})
        inside.append({"year": T, "born_inside_mean": ins / 1000, "per_born_outside": p_1000 / (n_1000 - ins)})
        short.append({"year": T, "long_per_born": p_long / n_all, "long_per_seen": p_long / seen})
    out["pieces_of_one_ring"], out["born_inside"], out["without_short_2m"] = by_ring, inside, short
    write_csv(DATA / "pieces_of_one_ring.csv", by_ring)

    # ---- 置き方を1つ変える（1,000の原） ----
    var = []
    for name, kw in (("主な場", {}), ("1年に平均0.5つ", {"rate": 0.5}), ("1年に平均2つ", {"rate": 2.0}),
                     ("1年に10cm", {"speed": 0.1}), ("1年に40cm", {"speed": 0.4})):
        r = {"changed": name}
        V = look_years((30, 60, 90), fields=1000, **kw)
        for T in V:
            r[f"per_born_{T}"], r[f"per_left_{T}"] = (q["value"] for q in two(V[T])) if V[T][:, 1].sum() else (0.0, "")
            r[f"left_{T}"] = V[T][:, 1].mean()
            r[f"per_born_{T}_formula"] = ratio_by_formula(T, kw.get("rate", RATE), kw.get("speed", SPEED))
        var.append(r)
    out["variants"] = var
    write_csv(RES / "variants.csv", var)

    # ---- 向きを刻む別の数え方（始めの20の原、60年目） ----
    mine = [look(*make_field(FIELD_SEED, k), 60)[2] for k in range(20)]
    out["other_count"] = {"fields": 20, "no_grid": float(np.mean(mine)),
                          **{f"dirs{n}": float(np.mean([grid_pieces(k, 60, n) for k in range(20)])) for n in (180, 720, 2880)}}

    # ---- 図1：1つの原の30・60・90年目 ----
    A = {T: base[T][:200, 2] / base[T][:200, 0] for T in (30, 60, 90)}
    goal = {T: next(r["per_born"] for r in rows if r["year"] == T) for T in A}
    k = int(np.argmin(sum(np.abs(A[T] - goal[T]) for T in A)))
    f = make_field(FIELD_SEED, k)
    out["picture_field"] = {"number": k + 1, "looks": {T: dict(zip(("born", "left", "pieces", "whole"), map(int, base[T][k, :4])), per_born=float(A[T][k])) for T in A}}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
    for ax, T in zip(axes, A):
        draw_field(ax, *f, T)
        b, l, p = map(int, base[T][k, :3])
        ax.set_title(f"{T}年目：切れはし{p}本", fontsize=13)
        ax.set_xlabel(f"横（m）\n生まれた輪{b}・残る輪{l}\n生まれた輪の{r4(p / b):.2f}倍")
        ax.set_xticks(range(0, 101, 20)); ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("縦（m）")
    axes[2].plot([], [], color=BLUE, lw=1.6, label="残る線"); axes[2].plot([], [], color=LIGHT, lw=0.8, label="消えた所")
    fig.legend(*axes[2].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=10)
    fig.tight_layout()
    save(fig, "a4017_one_field_three_years.png", SRC + "\n始めの200の原のうち、3つの年の倍が2,000の原の値にいちばん近い原。原の端は反対側につながる", y=0.0)

    # ---- 図2：年ごとの倍 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    x = [r["year"] for r in sweep]
    for ax, key, t in ((axes[0], "per_born", "生まれた輪の数に対して"), (axes[1], "per_left", "まだ残っている輪の数に対して")):
        ax.axhline(1, color=INK, lw=1, ls=":")
        ax.plot(x, [r[key] for r in sweep], color=BLUE, lw=2)
        for T in (30, 60, 90):
            v = next(r[key] for r in sweep if r["year"] == T)
            ax.plot(T, v, "o", color=BLUE)
            ax.annotate(f"{r4(v):.2f}倍", (T, v), xytext=(0, 9) if T < 90 else (-9, -9), textcoords="offset points",
                        ha="center" if T < 90 else "right", fontsize=10)
        ax.set_title(t); ax.set_xlabel("見る年（年目）"); ax.set_ylim(0, 1.8); ax.set_xlim(12, 95)
    axes[0].set_ylabel("切れはしの数が輪の数の何倍か")
    axes[0].text(14, 0.93, "点線は1倍（数が合う）", fontsize=9, va="top")
    fig.tight_layout()
    save(fig, "a4017_ratio_by_year.png", SRC + "。2,000の原を合わせた値", y=0.0)

    # ---- 図3：輪1つの切れはしの数 ----
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True)
    for ax, r in zip(axes, by_ring):
        v = [r[f"pieces{i}_pct"] for i in range(5)]
        ax.bar(range(5), v, color=BLUE, width=0.65)
        for i, y in enumerate(v):
            ax.text(i, y + 1.5, f"{round_half_up(y, 1):.1f}%" if y >= 0.05 else "0.1%未満", ha="center", fontsize=9)
        ax.set_xticks(range(5), ["0本", "1本", "2本", "3本", "4本\n以上"]); ax.set_title(f"{r['year']}年目"); ax.set_ylim(0, 105)
        ax.set_xlabel("輪1つに残る切れはし")
    axes[0].set_ylabel("生まれた輪のうちの割合（%）")
    fig.tight_layout()
    save(fig, "a4017_pieces_of_one_ring.png", SRC + "。始めの1,000の原", y=0.0)

    with open(RES / "a4017_main.json", "w", encoding="utf-8") as g:
        json.dump(clean(out), g, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
