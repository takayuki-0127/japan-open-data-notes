"""4020 どこも消えずに丸ごと残っている輪が、生まれた輪の何%かを数える。

丸ごとの輪は、線がどこも消えていない輪。生まれた輪には、円の内側に生まれて線の残らない輪も入れる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, arcs, look_many, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, FIELDS, RATE, SPEED, LAST, TURN, WIDE, keep_by_formula,
                    on_grid, draw_field, round_half_up, save, DATA, RES, BLUE, GRAY, INK, LIGHT, GREEN)

ART = 4020
SEEDS = [ART * 100 + j for j in range(1, 6)]
SRC = "出典：作成者が置いた架空のデータ（記事4020）。架空の草の原、乱数の種 4017"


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


def share(X):
    return ratio(100 * X[:, 3], X[:, 0])


def main():
    out = {"field_check": checked(), "same_as_common": same_as_common((30, 45, 60), 200)}
    three = (30, 45, 60)
    keep = look_years((15, 30, 45, 60, 75, 90))
    redo = [look_years(three, seed=s) for s in SEEDS]
    big = look_years(three, seed=ART * 100 + 11, fields=10000)

    # ---- 主な値と、場の作り直し（2,000の原）、別の種の1万の原 ----
    rows = []
    for T, X in keep.items():
        a, b = ratio(100 * X[:, 3], X[:, 0]), ratio(100 * X[:, 3], X[:, 1])
        r = {"year": T, "born": X[:, 0].mean(), "left": X[:, 1].mean(), "whole": X[:, 3].mean(),
             "whole_pct": a["value"], "ci": a["ci"], "by_field_pct": a["mean_by_field"], "whole_formula_pct": 100 * whole_by_formula(T), "of_left_pct": b["value"],
             "line_left_formula_pct": 100 * keep_by_formula(T), "fields_no_whole_pct": 100 * (X[:, 3] == 0).mean(),
             **{f"by_field_q{q}": float(np.quantile(100 * X[:, 3] / X[:, 0], q / 100)) for q in (10, 50, 90)}}
        if T in (30, 45, 60):
            R = [share(Z[T])["value"] for Z in redo]
            g = share(big[T])
            r.update(redo_low=min(R), redo_high=max(R), fields10000_pct=g["value"], fields10000_ci=g["ci"])
        else:
            r.update(redo_low="", redo_high="", fields10000_pct="", fields10000_ci="")
        rows.append(r)
    out["main"] = rows
    write_csv(RES / "whole_rings_by_year.csv", rows)

    # ---- 半分以上・9割以上残る輪、年ごとの丸ごとの割合（始めの1,000の原） ----
    first = [near(*make_field(FIELD_SEED, k)) for k in range(1000)]
    part_rows, age_rows, whole_age = [], [], {}
    for T in (30, 45, 60):
        z = [(r, np.where(w, 1.0, a / TURN), w) for r, _, a, w in (rings(f, T) for f in first)]
        r, p, w = (np.concatenate(v) for v in zip(*z))
        part_rows.append({"year": T, "whole_pct": 100 * w.mean(), "over90_pct": 100 * (p >= 0.9).mean(), "over50_pct": 100 * (p >= 0.5).mean(),
                          "any_pct": 100 * (p > 0).mean()})
        age = r / SPEED
        for a in range(0, T, 10):
            m = (age >= a) & (age < a + 10)
            age_rows.append({"year": T, "age_from": a, "age_to": min(a + 10, T), "rings": int(m.sum()), "whole": int(w[m].sum()), "whole_pct": 100 * w[m].mean(),
                             "whole_formula_pct": 100 * whole_by_formula(T, age_from=a, age_to=min(a + 10, T)),
                             "share_of_whole_pct": 100 * w[m].sum() / w.sum()})
        whole_age[T] = {"q10": float(np.quantile(age[w], .1)), "q50": float(np.quantile(age[w], .5)), "q90": float(np.quantile(age[w], .9)),
                        "oldest": float(age[w].max()), "all_q50": float(np.quantile(age, .5)), "rings": int(w.sum())}
    out["how_much_left"], out["by_age"], out["age_of_whole"] = part_rows, age_rows, whole_age
    write_csv(RES / "how_much_left.csv", part_rows)
    write_csv(DATA / "whole_by_age.csv", age_rows)

    # ---- 置き方を1つ変える ----
    var = []
    for name, kw in (("主な場（始めの1,000の原）", {"fields": 1000}), ("1年に平均0.5つ", {"rate": 0.5, "fields": 1000}), ("1年に平均2つ", {"rate": 2.0, "fields": 1000}),
                     ("1年に10cm", {"speed": 0.1, "fields": 1000}), ("1年に40cm", {"speed": 0.4, "fields": 1000}), ("縦横200mの原（300の原）", {"wide": 200.0, "fields": 300})):
        var.append({"changed": name, **{f"whole_pct_{T}": share(X)["value"] for T, X in look_years(three, **kw).items()},
                    **{f"formula_pct_{T}": 100 * whole_by_formula(T, kw.get("rate", RATE), kw.get("speed", SPEED)) for T in three}})
    out["variants"] = var
    write_csv(RES / "variants.csv", var)
    same = 60 * 2 ** (1 / 3)
    out["same_share_year"] = {"rate2_year60_pct": share(look_years((60,), rate=2.0)[60])["value"], "rate1_year": same, "rate1_pct": share(look_years((same,))[same])["value"]}

    # ---- 別の数え方：向きを刻む（始めの100の原） ----
    oth = []
    for T in (30, 45, 60):
        r = {"year": T, "no_grid": int(keep[T][:100, 3].sum())}
        for n in (180, 720):
            r[f"dirs{n}"] = int(sum(on_grid(*make_field(FIELD_SEED, k), T, n)[0].all(1).sum() for k in range(100)))
        oth.append(r)
    out["other_count"] = oth

    # ---- 図1：1つの原で、丸ごとの輪だけを緑で重ねる ----
    pct = {T: 100 * keep[T][:200, 3] / keep[T][:200, 0] for T in (30, 45, 60)}
    goal = {r["year"]: r["whole_pct"] for r in rows}
    k = int(np.argmin(sum(np.abs(pct[T] - goal[T]) for T in pct)))
    f = make_field(FIELD_SEED, k)
    out["picture_field"] = {"number": k + 1, "looks": {T: {"born": int(keep[T][k, 0]), "left": int(keep[T][k, 1]), "whole": int(keep[T][k, 3]), "whole_pct": float(pct[T][k])} for T in pct}}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
    for ax, T in zip(axes, pct):
        draw_field(ax, *f, T)
        r, _, _, w = rings(near(*f), T)
        t = np.linspace(0, TURN, 181)
        for i in np.flatnonzero(w):
            for sx in (-WIDE, 0, WIDE):
                for sy in (-WIDE, 0, WIDE):
                    x, y = f[1][i, 0] + r[i] * np.cos(t) + sx, f[1][i, 1] + r[i] * np.sin(t) + sy
                    if x.max() > 0 and x.min() < WIDE and y.max() > 0 and y.min() < WIDE:
                        ax.plot(x, y, color=GREEN, lw=2.4, zorder=3)
        a, b = int(keep[T][k, 0]), int(keep[T][k, 3])
        ax.set_title(f"{T}年目：丸ごと{b}（{round_half_up(100 * b / a, 2):.2f}%）", fontsize=13)
        ax.set_xlabel(f"横（m）\n生まれた輪{a}")
        ax.set_xticks(range(0, 101, 20)); ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("縦（m）")
    for c, lw, s in ((GREEN, 2.4, "丸ごとの輪"), (BLUE, 1.6, "一部が消えた輪の、残る線"), (LIGHT, 0.8, "消えた所")):
        axes[0].plot([], [], color=c, lw=lw, label=s)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=10)
    fig.tight_layout()
    save(fig, "a4020_whole_rings_in_one_field.png", SRC + "\n始めの200の原のうち、3つの年の割合が2,000の原の値にいちばん近い原。原の端は反対側につながる", y=0.0)

    # ---- 図2：年ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    v = [r["whole_pct"] for r in rows]
    ax.bar(range(6), v, color=GREEN, width=0.6, label="丸ごとの輪÷生まれた輪")
    ax.errorbar(range(6), v, yerr=[r["ci"] for r in rows], fmt="none", ecolor=INK, capsize=3, lw=1)
    ax.plot(range(6), [r["line_left_formula_pct"] for r in rows], "o:", color=INK, ms=5, lw=1.2, label="線のうち残る割合の平均（式）")
    for i, r in enumerate(rows):
        inside = r["whole_pct"] > 50
        side = r["year"] == 90                         # 式の点と重ならないように右へよける
        ax.text(i + 0.12 if side else i, r["whole_pct"] - 3 if inside else r["whole_pct"] + 1.5, f"{round_half_up(r['whole_pct'], 2):.2f}%", ha="left" if side else "center", va="top" if inside else "bottom",
                fontsize=10, color="white" if inside else INK)
    ax.set_xticks(range(6), [f"{r['year']}年目" for r in rows]); ax.set_ylim(0, 108); ax.set_xlim(-0.6, 5.7); ax.set_ylabel("割合（%）")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("丸ごとの輪は、残る線より早く減る")
    save(fig, "a4020_whole_share_by_year.png", SRC + "。2,000の原。縦の細い線は±1.96×標準誤差")

    # ---- 図3：60年目の、輪の年ごと ----
    g = [r for r in age_rows if r["year"] == 60]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax, key, t in ((axes[0], "whole_pct", "その年の輪のうち、丸ごとの割合（%）"), (axes[1], "share_of_whole_pct", "丸ごとの輪のうちの割合（%）")):
        y = [r[key] for r in g]
        ax.bar(range(6), y, color=GREEN, width=0.7)
        for i, u in enumerate(y):
            ax.text(i, u + max(y) * 0.02, f"{round_half_up(u, 2):.2f}%", ha="center", fontsize=9.5)
        ax.set_xticks(range(6), [f"{r['age_from']}〜\n{r['age_to']}年" for r in g]); ax.set_xlabel("生まれてからの年"); ax.set_ylabel(t); ax.set_ylim(0, max(y) * 1.13)
    axes[0].set_title("若い輪ほど丸ごと残っている", fontsize=12); axes[1].set_title("丸ごとの輪の多くは若い輪", fontsize=12)
    fig.tight_layout()
    save(fig, "a4020_whole_by_age.png", SRC + "。60年目、始めの1,000の原", y=0.0)

    with open(RES / "a4020_main.json", "w", encoding="utf-8") as h:
        json.dump(clean(out), h, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
