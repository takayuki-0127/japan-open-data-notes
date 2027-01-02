"""4113 影の長さを10分おきに測り、いちばん短かった時刻を南中と読むときの外れと、早い・遅いを逆に読む日"""
import csv, json, time
from common import *

SEED = 4113
SRC = "作成者が置いた架空の庭（北緯35度・棒1m。乱数の種 4113）"
R4 = lambda x: round_half_up(x, 4)


def marks(step, half=90.0, shift=0.0):
    """時計の12時からの分。前後 half 分を step 分おき"""
    return np.arange(-half, half + 1e-9, step) + shift


def lengths(t, phi=PHI):
    """日×印の、ぶれのない影の長さ（m）と、その日の進み（分）"""
    ahead = sun(DAYS)[1]
    h = (t[None] + ahead[:, None]) / 4
    tip = shadow_tip(sun_vector(h, sun(DAYS[:, None], h)[0], phi))
    return np.hypot(tip[..., 0], tip[..., 1]), ahead


def read_noon(seed, t, years, noise=0.005, phi=PHI, method="min", blur=0.0):
    """年×日の、南中と読んだ時刻（時計の12時からの分）と、その日の進み。blur は、影の先のぼけのどこを読むかの散り（太陽の半径、度）"""
    L, ahead = lengths(t, phi)
    x = L[None] + np.random.default_rng(seed).normal(0, noise, (years,) + L.shape)
    if blur:                                   # 印ごとに、ぼけの幅の別々の所を影の先と読む
        u = np.random.default_rng([SEED, 2]).uniform(-1, 1, x.shape) * blur
        x = x + 1 / np.tan(np.arctan(1 / L)[None] + u * RAD) - L[None]
    if method == "min":
        return t[x.argmin(-1)], ahead
    A = np.stack([np.ones_like(t), t, t * t], 1)
    c = np.einsum("ij,rdj->rdi", np.linalg.pinv(A), x)
    return np.clip(-c[..., 1] / (2 * c[..., 2]), t[0], t[-1]), ahead


def judge(got, ahead):
    err = np.abs(got + ahead[None])
    zero = np.abs(got) < 1e-9
    wrong = np.where(ahead > 0, got > 1e-9, got < -1e-9)
    return err, wrong, zero


def summary(got, ahead):
    err, wrong, zero = judge(got, ahead)
    big = np.abs(ahead) > 5
    lo, hi = np.percentile(wrong.sum(1), [2.5, 97.5])
    return {"miss_min": R4(err.mean()), "wrong_days": R4(wrong.mean() * 365), "noon12_days": R4(zero.mean() * 365),
            "right_days": R4((~wrong & ~zero).mean() * 365),
            "wrong_days_p2_5": R4(lo), "wrong_days_p97_5": R4(hi),
            "wrong_pct_over5min_days": R4(wrong[:, big].mean() * 100)}


def around(center, half=15):
    return (np.arange(center - half, center + half + 1) - 1) % 365


def crosscheck(years=40):
    """別の作り：1日ずつ、高さの式から長さを出し、19回を順に見て短い時刻を覚えていく"""
    rng = np.random.default_rng([SEED, 9]); miss = wrong = zero = 0
    for _ in range(years):
        for day in range(1, 366):
            ahead = float(sun(day)[1]); best, when = 1e9, None
            for k in range(19):
                clock = -90 + 10 * k
                ha = (clock + ahead) / 4
                d = math.radians(float(sun(day, ha)[0])); p = math.radians(PHI)
                up = math.sin(p) * math.sin(d) + math.cos(p) * math.cos(d) * math.cos(math.radians(ha))
                x = math.sqrt(1 - up * up) / up + rng.normal(0, 0.005)
                if x < best:
                    best, when = x, clock
            miss += abs(when + ahead); zero += when == 0; wrong += when * ahead > 0
    n = years * 365
    return {"years": years, "miss_min": R4(miss / n), "wrong_days": R4(wrong / years), "noon12_days": R4(zero / years)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    M = [SEED, 1]; T10 = marks(10)
    g_min, ahead = read_noon(M, T10, 1000)
    g_fit, _ = read_noon(M, T10, 1000, method="fit")
    out["main_shortest"], out["main_curve"] = summary(g_min, ahead), summary(g_fit, ahead)
    out["ratio_shortest_over_curve"] = R4(out["main_shortest"]["miss_min"] / out["main_curve"]["miss_min"])
    out["remake"] = [summary(read_noon([411300 + i, 1], T10, 1000)[0], ahead) for i in range(1, 6)]
    out["remake_curve"] = [summary(read_noon([411300 + i, 1], T10, 1000, method="fit")[0], ahead) for i in range(1, 6)]
    out["early_late_days"] = {"early": int((ahead > 0).sum()), "late": int((ahead < 0).sum())}

    # 季節：節目の日だけと、その前後15日（31日）
    err = {"shortest": judge(g_min, ahead)[0], "curve": judge(g_fit, ahead)[0]}
    out["season"] = [{"season": n, "day": q, **{f"{k}_one_day": R4(e[:, q - 1].mean()) for k, e in err.items()},
                      **{f"{k}_31days": R4(e[:, around(q)].mean()) for k, e in err.items()}}
                     for n, q in (("夏", SUMMER), ("春", SPRING), ("秋", AUTUMN), ("冬", WINTER))]

    # 進みの大きさごと
    _, wrong, zero = judge(g_min, ahead); a = np.abs(ahead)
    out["by_gap"] = [{"gap_from_min": lo, "gap_to_min": hi, "days": int(m.sum()), "wrong_pct": R4(wrong[:, m].mean() * 100),
                      "noon12_pct": R4(zero[:, m].mean() * 100), "wrong_days": R4(wrong[:, m].sum() / 1000),
                      "curve_wrong_days": R4(judge(g_fit, ahead)[1][:, m].sum() / 1000)}
                     for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 17)) for m in [(a > lo) & (a <= hi)]]

    # 決まりを変える（200年ずつ）
    rows = []
    def add(name, t, **k):
        for method in ("min", "fit"):
            g, _ = read_noon(M, t, 200, method=method, **k)
            rows.append({"case": name, "method": "いちばん短い" if method == "min" else "曲線", "marks": len(t), **summary(g, ahead)})
    add("20分おき（12時ちょうどの印なし）", marks(20)); add("20分おき（12時ちょうどの印あり）", marks(20, 80))
    add("10分おき", T10); add("10分おき・5分ずらす（12時ちょうどの印なし）", marks(10, 85))
    add("5分おき", marks(5)); add("5分おき・2.5分ずらす（12時ちょうどの印なし）", marks(5, 87.5))
    add("2.5分おき", marks(2.5)); add("2.5分おき・1.25分ずらす（12時ちょうどの印なし）", marks(2.5, 88.75))
    for q in (0, 1, 2, 10): add(f"ぶれ{q}mm", T10, noise=q / 1000)
    for p in (26.0, 43.0): add(f"北緯{p:g}度", T10, phi=p)
    for w in (60, 120): add(f"前後{w}分", marks(10, w))
    add("影の先のぼけも入れる（印ごとに別々の所を読む）", T10, blur=SUN_HALF)
    wcsv(RES / "by_rule.csv", rows)

    # 3日続けて測り、読んだ時刻を平均する
    out["three_days"] = {}
    for k, g in (("shortest", g_min), ("curve", g_fit)):
        m3 = (np.roll(g, 1, 1) + g + np.roll(g, -1, 1)) / 3
        out["three_days"][k] = summary(m3, ahead)

    # 式どおり：南中から離れた影が何mm長いか、5mmより短い差しかない印の数
    out["longer_than_noon_mm"] = [{"season": n, **{f"after_{m}min": R4((float(np.hypot(*shadow_tip(sun_vector(m / 4, sun(q)[0])))) - float(noon_length(sun(q)[0]))) * 1000)
                                                   for m in (5, 10, 20, 30)}} for n, q in (("夏", SUMMER), ("春", SPRING), ("冬", WINTER))]
    out["month_ahead_min"] = [round_half_up(ahead[d - 1], 1) for d in (15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349)]
    out["crosscheck"] = crosscheck()
    json.dump(out, open(RES / "a4113_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(DATA / "by_day.csv", [{"day": int(d), "ahead_min": R4(ahead[i]), "miss_shortest_min": R4(err["shortest"][:, i].mean()),
                               "miss_curve_min": R4(err["curve"][:, i].mean()), "wrong_pct": R4(wrong[:, i].mean() * 100),
                               "noon12_pct": R4(zero[:, i].mean() * 100)} for i, d in enumerate(DAYS)])

    # 図1：印の間と3つの日数
    pick = {(r["case"], r["method"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(9.5, 5))
    show = [("10分おき\nいちばん短い", ("10分おき", "いちばん短い"), BLUE), ("5分おき\nいちばん短い", ("5分おき", "いちばん短い"), BLUE),
            ("2.5分おき\nいちばん短い", ("2.5分おき", "いちばん短い"), BLUE),
            ("10分おき・5分ずらす\nいちばん短い", ("10分おき・5分ずらす（12時ちょうどの印なし）", "いちばん短い"), BLUE), ("10分おき・曲線", ("10分おき", "曲線"), LIGHT)]
    for i, (_, k, c) in enumerate(show):
        r = out["main_shortest"] if i == 0 else out["main_curve"] if i == 4 else pick[k]
        ax.barh(i, r["wrong_days"], color=c)
        ax.barh(i, r["noon12_days"], left=r["wrong_days"], color="white", edgecolor=GRAY, hatch="///")
        ax.text(r["wrong_days"] + r["noon12_days"] + 3, i, f"逆 {round_half_up(r['wrong_days'], 1)}日・12時ちょうど {round_half_up(r['noon12_days'], 1)}日", va="center", fontsize=10)
    ax.set_yticks(range(5), [s[0] for s in show]); ax.invert_yaxis(); ax.set_xlim(0, 250)
    ax.set_xlabel("1年（365日）のうちの日数。残りは、早い・遅いを正しく読んだ日")
    ax.set_title("12時ちょうどの印があるかどうかで、逆に読む日は大きく変わる")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=LIGHT), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, hatch="///")],
              labels=["逆に読む日（いちばん短い）", "逆に読む日（曲線）", "12時ちょうどと読む日（分からない日）"], loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=3, frameon=False, fontsize=9)
    save(fig, "a4113_three_day_counts.png", SRC + "。長さのぶれ5mm", y=-0.09)

    # 図2：1日ごとの外れ
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True)
    axes[0].plot(DAYS, -ahead, color=INK); axes[0].axhline(0, color=GRAY, lw=.8)
    axes[0].set_ylabel("本当の南中\n（12時から何分後か）", fontsize=10, labelpad=8); axes[0].set_title("南中の動き（式どおり）と、読んだ時刻の外れの平均")
    axes[1].plot(DAYS, err["shortest"].mean(0), color=BLUE); axes[1].plot(DAYS, err["curve"].mean(0), color=LIGHT, lw=2.5)
    axes[1].set_ylim(0, 10.5); axes[1].set_ylabel("外れの平均（分）"); axes[1].set_xlabel("年の何日目か"); axes[1].set_xlim(1, 365)
    axes[1].text(200, 7.9, "いちばん短かった時刻", color=BLUE); axes[1].text(200, 1.0, "2次の曲線を当てる", color="#5f8fc9")
    save(fig, "a4113_miss_by_day.png", SRC + "。10分おき19回・長さのぶれ5mm、1,000年分")

    # 図3：1回の測り（春の1年目）
    L, _ = lengths(T10); x = L + np.random.default_rng(M).normal(0, .005, (1000,) + L.shape)[0]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, (n, q) in zip(axes, (("夏", SUMMER), ("春", SPRING), ("冬", WINTER))):
        y = x[q - 1] * 100; k = y.argmin(); c = np.polyfit(T10, y, 2); tt = np.linspace(-90, 90, 200)
        ax.plot(tt, np.polyval(c, tt), color=LIGHT, lw=2.5); ax.plot(T10, y, "o", color=BLUE, ms=4)
        ax.plot(T10[k], y[k], "o", ms=11, mfc="none", mec=BLUE, mew=1.8); ax.axvline(-ahead[q - 1], color=INK, ls=":", lw=1.3)
        ax.set_title(f"{n}（{q}日目）", fontsize=12); ax.set_xlabel("時計の12時からの分"); ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    axes[0].set_ylabel("読んだ影の長さ（cm）")
    fig.suptitle("測った19回の例（1年目）：丸がいちばん短い印、点線が本当の南中、薄い線が当てた曲線", y=1.03, fontsize=12)
    fig.tight_layout(); save(fig, "a4113_one_day_examples.png", SRC + "。縦の目盛りは季節ごとに違い、0から始まらない")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
