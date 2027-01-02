"""4065 閏日を4年ごと・400年に97回・33年に8回と入れると、太陽の1年の始まりは、400年の間に何日ずつの幅で動くのか？（暦の合わせ方）

架空の暦を年1から1日ずつ並べ、年の始まりの日の0時から見た「太陽の1年の始まり」のずれを、年ごとに数える。
幅＝いちばん大きいずれ−いちばん小さいずれ。乱数は使わない。
"""
import csv
import json
import matplotlib.pyplot as plt
import numpy as np
from common import (BLUE, DATA, FIELD_EXPECTED, GRAY, GREEN, INK, LEAP_RULES, ORANGE, PURPLE, RES, YEAR,
                    field_check, rounded, save, year_starts)

SRC = "出典：作成者が置いた架空の暦（記事4065）"
MEAN = {"4年ごと": 1 / 4, "400年に97回": 97 / 400, "33年に8回": 8 / 33, "128年に31回": 31 / 128}
PQ = {"4年ごと": (1, 4), "400年に97回": (97, 400), "33年に8回": (8, 33), "128年に31回": (31, 128)}
COLOR = {"4年ごと": ORANGE, "400年に97回": BLUE, "33年に8回": GREEN, "128年に31回": PURPLE}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def offsets(rule, years=400, year=YEAR):
    """年1〜年years の、太陽の1年の始まりのずれ（日）"""
    s = year_starts(years - 1, rule)
    return np.arange(years) * year - s


def width(o):
    return float(np.ptp(o))


def even(p, q):
    """q年にp回を、なるべく等しい間で入れる"""
    return lambda y: (y * p) // q - ((y - 1) * p) // q


def dropped(skip):
    """4で割り切れる年に入れ、skip の年だけ入れない（400年でくり返す）"""
    skip = np.array(sorted(skip)) % 400
    return lambda y: (y % 4 == 0) & ~np.isin(y % 400, skip)


def by_hand(rule, years=400):
    """別の作り：1年ずつ日数を足していく"""
    day, hi, lo = 0, -9e9, 9e9
    for y in range(1, years + 1):
        v = (y - 1) * YEAR - day
        hi, lo = max(hi, v), min(lo, v)
        day += 366 if rule(y) else 365
    return hi - lo


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な値 ----
    rows, off = [], {}
    for name, r in LEAP_RULES.items():
        o = off[name] = offsets(r)
        lg = offsets(r, 1300)
        win = [width(lg[a:a + 400]) for a in range(800)]
        blocks = [width(offsets(r, 2000)[a:a + 400]) for a in range(0, 2000, 400)]
        leaps = int(sum(bool(r(y)) for y in range(1, 401)))
        rows.append({"rule": name, "leap_days_400": leaps, "drift_400_formula": 400 * (YEAR - 365 - MEAN[name]),
                     "width_400": width(o), "highest": float(o.max()), "highest_year": int(o.argmax()) + 1,
                     "lowest": float(o.min()), "lowest_year": int(o.argmin()) + 1,
                     "start_year_800_min": min(win), "start_year_800_max": max(win),
                     "blocks_400_min": min(blocks), "blocks_400_max": max(blocks),
                     "even_width_400": width(offsets(even(*PQ[name]))), "by_hand_width_400": by_hand(r)})
    write_csv(RES / "width_by_rule.csv", rows)
    out["main"] = rows
    out["by_hand_max_difference"] = max(abs(r["width_400"] - r["by_hand_width_400"]) for r in rows)
    w = {r["rule"]: r["width_400"] for r in rows}
    out["ratio_97_over_8"] = w["400年に97回"] / w["33年に8回"]
    out["between_leaps_4_years"] = 3 * (YEAR - 365)

    # ---- 見る年数 ----
    spans = (33, 100, 200, 300, 400, 1000, 2000, 4000)
    span = []
    for name, r in LEAP_RULES.items():
        o = offsets(r, 4000)
        span.append({"rule": name, **{f"years_{n}": width(o[:n]) for n in spans}})
    write_csv(RES / "width_by_span.csv", span)
    out["by_span"] = span

    # ---- 97回の並べ方だけを替える（回数は400年に97回のまま） ----
    place = []
    every = []
    for keep in range(4):
        for s in range(0, 100, 4):
            sk = [(s + 100 * j) % 400 for j in range(4) if j != keep]
            assert int(dropped(sk)(np.arange(1, 401)).sum()) == 97
            every.append((width(offsets(dropped(sk))), s, keep))
    for name, sk in (("もと：100・200・300年目で抜く", (100, 200, 300)), ("抜く年を52年うしろへ：152・252・352年目", (152, 252, 352)),
                     ("抜く年を48年まえへ：52・152・252年目", (52, 152, 252)),
                     ("続けて抜く：100・104・108年目", (100, 104, 108)), ("抜く間をそろえる：132・264・400年目", (132, 264, 400)),
                     ("抜く間をそろえ、始めの半分の所から：68・200・332年目", (68, 200, 332))):
        r = dropped(sk)
        o = offsets(r)
        assert int(r(np.arange(1, 401)).sum()) == 97
        place.append({"placement": name, "leap_days_400": 97, "width_400": width(o)})
    e = offsets(even(97, 400))
    place.append({"placement": "97回ともなるべく等しい間で入れる", "leap_days_400": int(even(97, 400)(np.arange(1, 401)).sum()), "width_400": width(e)})
    write_csv(RES / "same_97_other_places.csv", place)
    out["placements"] = place
    ws = [v[0] for v in every]
    out["placements_100"] = {"min": min(ws), "max": max(ws), "count": len(ws),
                             "at_least_original": int(sum(v >= w["400年に97回"] - 1e-9 for v in ws)),
                             "same_as_original": int(sum(abs(v - w["400年に97回"]) < 1e-9 for v in ws))}
    g = np.diff(np.flatnonzero(even(97, 400)(np.arange(1, 801))))
    out["even_97_gaps"] = {str(k): int((g == k).sum()) for k in np.unique(g)}

    # ---- 100年の中の動きと、抜く所の前後 ----
    o = off["400年に97回"]
    turn = [{"year": y, "offset": float(o[y - 1])} for y in (1, 97, 104, 197, 204, 297, 304, 397, 400)]
    out["turning_points_97"] = turn
    f = YEAR - 365
    out["sum_97"] = {"eight_years_without_leap_day": 7 * f, "rise_per_100_years": 1 - 100 * (0.25 - f),
                     "sum": 7 * f + 2 * (1 - 100 * (0.25 - f))}

    # ---- 日付で見た動き（太陽の始まりを年1の0〜23時に置く） ----
    dates = []
    for name in LEAP_RULES:
        noon = np.floor(off[name] + 0.5).astype(int)
        cnt = [len(np.unique(np.floor(off[name] + h / 24 + 1e-9))) for h in range(24)]
        v, c = np.unique(noon, return_counts=True)
        dates.append({"rule": name, "noon_first": int(v[0]), "noon_last": int(v[-1]), "noon_dates": len(v),
                      "noon_years": "・".join(f"{a}日:{b}年" for a, b in zip(v, c)), "dates_24_min": min(cnt), "dates_24_max": max(cnt)})
    write_csv(RES / "dates.csv", dates)
    out["dates"] = dates

    # ---- 1年の長さを変える ----
    length = [{"rule": n, **{f"year_{v:.4f}": width(offsets(r, year=v)) for v in (365.2420, 365.2422, 365.2424)}} for n, r in LEAP_RULES.items()]
    write_csv(RES / "year_length.csv", length)
    out["year_length"] = length

    with open(RES / "a4065_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(DATA / "offset_by_year.csv", [{"year": y + 1, **{f"offset_{k}": float(off[n][y]) for n, k in zip(LEAP_RULES, ("4", "97_400", "8_33", "31_128"))},
                                             "offset_97_400_even": float(e[y])} for y in range(400)])

    # ---- 図1：ずれの折れ線 ----
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.6), sharex=True, sharey=True)
    for ax, n in zip(axes, ("4年ごと", "400年に97回", "33年に8回")):
        ax.plot(np.arange(1, 401), off[n], color=COLOR[n], lw=1.0)
        ax.axhline(off[n].max(), color=INK, lw=0.8, ls=":"); ax.axhline(off[n].min(), color=INK, lw=0.8, ls=":")
        ax.set_title(f"{n}：幅 {w[n]:.2f}日", loc="left", fontsize=12, color=INK)
        ax.set_ylabel("ずれ（日）"); ax.set_ylim(-3.7, 2.3); ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    axes[-1].set_xlabel("年（年1からの番号）"); axes[-1].set_xlim(0, 402)
    fig.suptitle("太陽の1年の始まりは、暦の年の始まりからどれだけずれるか", y=0.97)
    fig.tight_layout()
    save(fig, "a4065_offset_400_years.png", SRC + "。点線は、400年でいちばん大きいずれと、いちばん小さいずれ")

    # ---- 図2：同じ97回でも、並べ方で幅が変わる ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = [("400年に97回\n（100・200・300年目\nで抜く）", w["400年に97回"], BLUE), ("同じ97回\n（132・264・400年目\nで抜く）", place[4]["width_400"], GRAY),
            ("同じ97回\n（なるべく等しい\n間で入れる）", place[-1]["width_400"], GRAY), ("33年に8回\n（年1〜400で97回）", w["33年に8回"], GREEN)]
    for i, (n, v, c) in enumerate(bars):
        ax.bar(i, v, color=c, width=0.6); ax.text(i, v + 0.04, f"{v:.2f}日", ha="center", fontsize=11)
    dr = [abs(rows[1]["drift_400_formula"])] * 3 + [abs(rows[2]["drift_400_formula"])]
    for i, v in enumerate(dr):
        ax.plot([i - 0.3, i + 0.3], [v, v], color=INK, ls=":", lw=1.6, label="400年でずれていく分（式）" if i == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels([b[0] for b in bars], fontsize=9.5)
    ax.set_ylim(0, 2.5); ax.set_ylabel("400年の幅（日）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("ずれていく分はほぼ同じでも、閏日の並べ方で幅が変わる")
    save(fig, "a4065_same_97_other_places.png", SRC, y=-0.07)

    # ---- 図3：見る年数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for n, r in LEAP_RULES.items():
        lg = offsets(r, 4000)
        run = np.maximum.accumulate(lg) - np.minimum.accumulate(lg)
        x = np.arange(33, 4001)
        ax.plot(x, run[32:], color=COLOR[n], lw=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([50, 100, 200, 400, 1000, 2000, 4000]); ax.set_xticklabels(["50", "100", "200", "400", "1,000", "2,000", "4,000"])
    ax.set_yticks([1, 2, 5, 10, 20, 30]); ax.set_yticklabels(["1", "2", "5", "10", "20", "30"]); ax.minorticks_off()
    ax.axvline(400, color=INK, lw=0.8, ls=":")
    for n in LEAP_RULES:
        ax.plot([], [], color=COLOR[n], lw=2, label=n)
    ax.legend(frameon=False, loc="upper left"); ax.set_xlabel("年1から見る年数（等しい倍率の目盛り）"); ax.set_ylabel("幅（日。等しい倍率の目盛り）")
    ax.set_title("見る年数を延ばすと、4年ごとだけが大きく広がる")
    save(fig, "a4065_width_by_span.png", SRC + "。縦の点線は400年")


if __name__ == "__main__":
    main()
