"""4124 南中の影の長さを1cmのぶれで測って日付を見込むと、春の節目のころと夏の節目のころで平均何日外れるか"""
import csv, json, time
from common import *

SEED = 4124
SRC = "作成者が置いた架空の庭（北緯35度・棒1m。乱数の種 4124）"
R4 = lambda x: round_half_up(x, 4)
MONTHS12 = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
AROUND = (("春", SPRING), ("夏", SUMMER), ("秋", AUTUMN), ("冬", WINTER))


def halves(length):
    """影が短くなる半年と、長くなる半年の、日の並び（0が1日目。年をまたぐ分は負の番号）"""
    lo, hi = int(length.argmin()), int(length.argmax())
    return np.arange(hi - 365, lo + 1), np.arange(lo, hi + 1), lo, hi


def answers(seed, n=2000, noise=0.01, phi=PHI, reads=1, known=True, blur=0.0):
    """365日×n回。返り値：外れの日数（符号つき。正は本当の日より後）。known=False は、1年の全部の日から選ぶ。blur は、影の先のぼけのどこを読むかの散り（太陽の半径、度）"""
    length = noon_length(sun(DAYS)[0], phi)
    up, down, lo, hi = halves(length)
    rng = np.random.default_rng(seed)
    more = np.random.default_rng([SEED, 2]); out = np.empty((365, n))
    for i in range(365):
        x = length[i] + rng.normal(0, noise / math.sqrt(reads), n)
        if blur:                               # ぼけの幅のどこかを影の先と読む
            x = x + 1 / np.tan(np.arctan(1 / length[i]) + more.uniform(-1, 1, n) * blur * RAD) - length[i]
        half = (up if (i <= lo or i > hi) else down) if known else np.arange(365)
        k = i if i in half else i - 365
        order = np.argsort(length[half % 365]); s = length[half % 365][order]
        j = np.clip(np.searchsorted(s, x), 1, len(s) - 1)
        j = np.where(np.abs(s[j - 1] - x) <= np.abs(s[j] - x), j - 1, j)
        e = half[order[j]] - k
        out[i] = e if known else (e + 182) % 365 - 182       # 近い側の日数で数える
    return out


def around(day_values, c, w=7):
    return float(day_values[c - 1 - w:c + w].mean())


def summary(e):
    m = np.abs(e).mean(1)
    return {"year_days": R4(m.mean()), **{f"{k}_days": R4(around(m, q)) for k, q in (("spring", SPRING), ("summer", SUMMER), ("autumn", AUTUMN), ("winter", WINTER))},
            "worst_days": R4(m.max()), "worst_day": int(m.argmax() + 1), "days_over_3": int((m > 3).sum())}


def crosscheck(n=1000):
    """別の作り：影の長さを三角の式で1日ずつ出し、半年の日を全部比べて、いちばん近い日を探す"""
    e = answers([SEED, 1])
    L = [math.tan(math.radians(PHI - float(sun(q)[0]))) for q in range(1, 366)]
    rng = np.random.default_rng([SEED, 1])
    z = rng.normal(0, .01, (365, 2000))
    res = []
    for name, q, half in (("春", 80, range(-8, 174)), ("夏", 172, range(-8, 174)), ("夏の少し前", 165, range(-8, 174)), ("秋", 266, range(173, 357)), ("冬", 356, range(173, 357))):
        H = [(i, L[(i - 1) % 365]) for i in half]
        o = [abs(min(H, key=lambda p: abs(p[1] - (L[q - 1] + z[q - 1, r])))[0] - q) for r in range(n)]
        res.append({"around": name, "day": q, "reads": n, "other_way_days": R4(np.mean(o)), "this_way_days": R4(np.abs(e[q - 1, :n]).mean())})
    return res


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    length = noon_length(sun(DAYS)[0]); up, down, lo, hi = halves(length)
    out["halves"] = {"shortest_day": lo + 1, "longest_day": hi + 1, "days_getting_shorter": len(up), "days_getting_longer": len(down)}
    e = answers([SEED, 1]); m = np.abs(e).mean(1)
    out["main"] = summary(e)
    out["main_half_width"] = {k: R4(1.96 * math.sqrt(sum(np.abs(e[i]).var(ddof=1) / e.shape[1] for i in range(q - 8, q + 7))) / 15) for k, q in AROUND}
    out["ratio_summer_spring"] = R4(around(m, SUMMER) / around(m, SPRING))
    rs = [summary(answers([SEED * 100 + i, 1])) for i in range(1, 6)]
    out["remake"] = {k: [min(r[k] for r in rs), max(r[k] for r in rs)] for k in rs[0]}
    # 節目のころの答えの中身
    out["around"] = {n: {"within_1day_pct": R4((np.abs(e[q - 8:q + 7]) <= 1).mean() * 100), "over_7days_pct": R4((np.abs(e[q - 8:q + 7]) > 7).mean() * 100),
                         "answered_end_day_pct": R4(np.mean([np.mean(np.isin(i + e[i], (lo, hi, hi - 365))) for i in range(q - 8, q + 7)]) * 100)} for n, q in AROUND}
    # 1日に変わる長さと、式の見込み
    step = np.abs(np.r_[length[1:], length[0]] - np.r_[length[-1], length[:-1]]) / 2 * 100
    form = 1 / np.maximum(step, 1e-9) * math.sqrt(2 / math.pi)
    out["formula"] = {n: {"change_cm_a_day": R4(step[q - 8:q + 7].mean()), "formula_days": R4(form[q - 8:q + 7].mean()), "counted_days": R4(around(m, q))} for n, q in AROUND}
    # 決まりを変える
    rows = [{"case": "ぶれ1cm（主）", **out["main"]}]
    for name, k in (("ぶれ0.2cm", {"noise": .002}), ("ぶれ0.5cm", {"noise": .005}), ("ぶれ2cm", {"noise": .02}), ("4回測って平均", {"reads": 4}), ("北緯26度", {"phi": 26.0}), ("北緯43度", {"phi": 43.0}),
                    ("どちらの半年か分からない", {"known": False}), ("影の先のぼけも入れる", {"blur": SUN_HALF})):
        rows.append({"case": name, **summary(answers([SEED, 1], **k))})
    wcsv(RES / "by_rule.csv", rows)
    wcsv(RES / "by_month.csv", [{"month": i + 1, "day": int(q), "noon_shadow_m": R4(length[q - 1]), "change_cm_a_day": R4(step[q - 1]), "off_days": R4(m[q - 1]), "formula_days": R4(form[q - 1])} for i, q in enumerate(MONTHS12)])
    un = np.abs(answers([SEED, 1], known=False)).mean(1)
    wcsv(DATA / "by_day.csv", [{"day": int(q), "noon_shadow_m": R4(length[q - 1]), "change_cm_a_day": R4(step[q - 1]), "off_days": R4(m[q - 1]), "off_days_half_unknown": R4(un[q - 1])} for q in DAYS])
    out["crosscheck"] = crosscheck()
    json.dump(out, open(RES / "a4124_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # 図1
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 6), sharex=True)
    a1.plot(DAYS, length, color=INK, lw=1.8); a1.set_ylabel("南中の影の長さ（m）"); a1.set_ylim(0, 2.0)
    a2.plot(DAYS, m, color=BLUE, lw=1.8); a2.set_ylabel("日付の外れの平均（日）"); a2.set_ylim(0, 7); a2.set_xlim(1, 365); a2.set_xlabel("年の何日目か")
    for ax in (a1, a2):
        for n, q in AROUND:
            ax.axvspan(q - 7, q + 7, color=GRAY, alpha=.25, lw=0)
    for n, q in AROUND:
        a1.text(q, 1.97, n, ha="center", va="top")
    a1.set_title("影の長さがほとんど変わらない夏の節目のころに、日付は大きく外れる")
    fig.tight_layout(); save(fig, "a4124_by_day.png", SRC + "。長さのぶれ1cm、1日あたり2,000回。灰色の帯は節目の前後7日")
    # 図2
    g = {r["case"]: r for r in rows}; K = ("ぶれ0.2cm", "ぶれ0.5cm", "ぶれ1cm（主）", "ぶれ2cm")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.9), sharey=True)
    for ax, (n, _), key in zip(axes, AROUND, ("spring_days", "summer_days", "autumn_days", "winter_days")):
        v = [g[k][key] for k in K]; ax.bar(range(4), v, .7, color=[BLUE if "主" in k else GRAY for k in K])
        for x, y in enumerate(v):
            ax.text(x, y + .12, f"{round_half_up(y, 2):.2f}", ha="center", fontsize=9.5)
        ax.set_xticks(range(4), ["0.2", "0.5", "1", "2"]); ax.set_title(f"{n}の節目のころ", fontsize=12); ax.set_xlabel("長さのぶれ（cm）"); ax.set_ylim(0, 8.8)
    axes[0].set_ylabel("日付の外れの平均（日）"); fig.suptitle("ぶれを小さくしたときの縮み方は、夏の節目のころがいちばん小さい", y=1.02)
    fig.tight_layout(); save(fig, "a4124_by_noise.png", SRC + "。前後7日の15日の平均。青は1cm")
    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, q, n in zip(axes, (SPRING, SUMMER), ("春（80日目）", "夏（172日目）")):
        ax.hist(e[q - 1], bins=np.arange(-24.5, 6.5), weights=np.full(e.shape[1], 100 / e.shape[1]), color=BLUE); ax.set_title(n, fontsize=12)
        ax.set_xlabel("見込んだ日 − 本当の日（日）"); ax.set_xlim(-24, 6)
    axes[0].set_ylabel("読みの割合（%）"); fig.suptitle("同じ1cmのぶれでも、夏の節目の日は、前の日へ長くのびる", y=1.02)
    fig.tight_layout(); save(fig, "a4124_spread.png", SRC + "。2,000回。影が短くなる半年の中で選ぶ")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
