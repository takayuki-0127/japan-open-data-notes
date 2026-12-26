"""3778 1日だけ測って置き場所を並べると、1年の平均の順と前後が逆になる組は何%か（植木の日当たり）

同じ庭の192か所から2か所ずつの18,336組で、その日と1年の平均の長い短いが反対の組を数える。
共通の場（種3777）、作り直し5通り、決まりを1つ変えた9通り、刻みを変えた4通り。
"""
import csv, json, sys
from common import *

SRC = "出典：作成者が置いた架空の庭（記事3778）。乱数の種3777"
MODES = {"北緯30度": dict(lat=30.0), "北緯40度": dict(lat=40.0), "塀なし": dict(wall=0.0), "家の高さ5〜9m": dict(height=(5.0, 9.0)),
         "家を2m遠くに": dict(gap=(3.0, 6.0)), "4つの側の全部に家": dict(four=True), "地面で調べる": dict(pot=0.0),
         "高さ60cmで調べる": dict(pot=0.6), "太陽が10度より上だけ": dict(low=10.0)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
FINE = {"10分": dict(step=10.0), "2.5分": dict(step=2.5), "1.25分": dict(step=1.25), "場所を25cmおき": dict(grid=0.25)}
SUNKEYS = ("step", "grid", "pot", "lat", "low")
NAMES = ("冬", "5月1日", "夏")
DAYS3 = (WINTER, MAY1, SUMMER)


def wcsv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def hours(days, seed=FIELD_SEED, **m):
    """[庭, 日, 場所] の日の当たる時間"""
    s = {k: m.pop(k) for k in list(m) if k in SUNKEYS}
    h = sun_hours(field_yards(seed, **m), days, **s)
    return h.reshape(*h.shape[:2], -1)


def pair_diff(a, i, j):
    return np.rint((a[i] - a[j]) * 1e6)


def flips(day, year):
    """庭ごとの（逆になる組%、その日が同じ値の組%）"""
    i, j = np.triu_indices(day.shape[1], 1); out = []
    for a, b in zip(day, year):
        da, db = pair_diff(a, i, j), pair_diff(b, i, j)
        out.append((100 * (da * db < 0).mean(), 100 * (da == 0).mean()))
    return np.array(out)


def three(**m):
    h = hours(MONTHS + DAYS3, **m); y = h[:, :12].mean(1)
    return [float(flips(h[:, 12 + k], y)[:, 0].mean()) for k in range(3)]


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    h = hours(MONTHS + DAYS3 + (80,)); year = h[:, :12].mean(1)

    # 主な値
    per = {n: flips(h[:, 12 + k], year) for k, n in enumerate(NAMES)}
    out["main"] = {n: dict(flip_pct=mean_band(v[:, 0]), same_value_pct=mean_band(v[:, 1]), flip_pct_of_decided=100 * float(v[:, 0].mean() / (100 - v[:, 1].mean())),
                           yards_10_50_90=[float(q_inv(v[:, 0], q)) for q in (.1, .5, .9)]) for n, v in per.items()}
    gap = {f"{b}−{a}": mean_band(per[b][:, 0] - per[a][:, 0]) for a, b in (("冬", "夏"), ("冬", "5月1日"), ("夏", "5月1日"))}
    out["gap_between_days_pt"] = gap
    out["yards_winter_fewest_pct"] = float(100 * ((per["冬"][:, 0] < per["5月1日"][:, 0]) & (per["冬"][:, 0] < per["夏"][:, 0])).mean())
    out["day80_flip_pct"] = float(flips(h[:, 15], year)[:, 0].mean())
    print("main", out["main"], gap, flush=True)

    # 各月15日、2日の平均
    mon = [flips(h[:, k], year).mean(0) for k in range(12)]
    out["months_15th"] = [dict(month=k + 1, flip_pct=float(v[0]), same_value_pct=float(v[1])) for k, v in enumerate(mon)]
    wcsv(RES / "months.csv", ["月（15日）", "逆になる組（%）", "その日が同じ値の組（%）"], [(k + 1, f"{a:.6f}", f"{b:.6f}") for k, (a, b) in enumerate(mon)])
    two = {"1月と7月の15日": (0, 6), "いちばん短い日と長い日": (12, 14), "4月と10月の15日": (3, 9)}
    out["two_days_mean"] = {n: float(flips(h[:, list(v)].mean(1), year)[:, 0].mean()) for n, v in two.items()}

    # 1年の平均の差が大きい組だけ：線0.5時間・1時間と、差の幅ごと
    i, j = np.triu_indices(year.shape[1], 1)
    edges = [0, .5, 1, 2, 3, 4, 99]; cnt = np.zeros((3, len(year), 6)); tot = np.zeros((len(year), 6))
    for r in range(len(year)):
        dy = pair_diff(year[r], i, j); a = np.abs(dy) / 1e6
        kind = np.searchsorted(edges, a + 1e-9, side="right") - 1
        tot[r] = np.bincount(kind, minlength=6)
        for k in range(3):
            cnt[k, r] = np.bincount(kind[pair_diff(h[r, 12 + k], i, j) * dy < 0], minlength=6)
    lines = {}
    for g, c in ((.5, 1), (1.0, 2)):
        ok = tot[:, c:].sum(1) > 0
        lines[f"{g}時間以上"] = {n: float((100 * cnt[k][ok, c:].sum(1) / tot[ok, c:].sum(1)).mean()) for k, n in enumerate(NAMES)}
    out["only_pairs_with_year_gap"] = lines
    label = ["0.5時間未満", "0.5〜1時間", "1〜2時間", "2〜3時間", "3〜4時間", "4時間以上"]
    share = 100 * tot.sum(0) / tot.sum(); band = 100 * cnt.sum(1) / tot.sum(0)
    out["by_year_gap"] = [dict(gap=label[c], pairs_share_pct=float(share[c]), **{n: float(band[k, c]) for k, n in enumerate(NAMES)}) for c in range(6)]
    wcsv(RES / "by_year_gap.csv", ["1年の平均の差", "組の割合（%）"] + [f"{n}に逆（%）" for n in NAMES], [[label[c], f"{share[c]:.6f}"] + [f"{band[k, c]:.6f}" for k in range(3)] for c in range(6)])

    # 1年の平均を12日でなく5日おきの73日で取る
    y73 = hours(tuple(range(3, 366, 5))).mean(1)
    out["year_mean_from_73_days"] = {n: float(flips(h[:, 12 + k], y73)[:, 0].mean()) for k, n in enumerate(NAMES)}
    print("73", out["year_mean_from_73_days"], flush=True)

    # 決まりを1つ変える・作り直し・刻み
    tab = [("共通の場", "主", [out["main"][n]["flip_pct"][0] for n in NAMES])]
    for n, m in MODES.items(): tab.append((n, "決まりを1つ変える", three(**m))); print(tab[-1], flush=True)
    for s in REMAKE: tab.append((f"場の種{s}", "作り直し", three(seed=s))); print(tab[-1], flush=True)
    for n, m in FINE.items(): tab.append((n, "刻みを変える", three(**m))); print(tab[-1], flush=True)
    out["settings"] = [dict(setting=a, kind=b, **dict(zip(NAMES, v))) for a, b, v in tab]
    wcsv(RES / "settings.csv", ["置き方", "種類"] + [f"{n}に逆（%）" for n in NAMES], [[a, b] + [f"{x:.6f}" for x in v] for a, b, v in tab])
    rem = np.array([v for a, b, v in tab if b == "作り直し"])
    out["remake_range"] = {n: [float(rem[:, k].min()), float(rem[:, k].max())] for k, n in enumerate(NAMES)}
    json.dump(out, open(RES / "a3778_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(DATA / "flips_per_yard.csv", ["庭の番号"] + [f"{n}に逆（%）" for n in NAMES], [[r + 1] + [f"{per[n][r, 0]:.6f}" for n in NAMES] for r in range(len(year))])

    # 図1：3つの日
    col = (BLUE, GREEN, ORANGE)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for k, n in enumerate(NAMES):
        m, lo, hi = out["main"][n]["flip_pct"]
        ax.bar(k, m, .55, color=col[k]); ax.errorbar(k, m, [[m - lo], [hi - m]], color=INK, capsize=4, lw=1.2)
        ax.plot(np.full(5, k + .36), rem[:, k], "o", color=GRAY, ms=4, label="作り直し5通り" if k == 0 else None)
        g = next(v for a, b, v in tab if a == "場所を25cmおき")[k]
        ax.plot(k + .43, g, "D", color=GRAY, mec=INK, ms=6, label="場所を25cmおきにした値" if k == 0 else None)
        ax.text(k, m / 2, f"{round_half_up(m, 2):.2f}%", ha="center", color="white", fontsize=12)
    ax.set_xticks(range(3)); ax.set_xticklabels(["冬\n（いちばん短い日）", "5月1日", "夏\n（いちばん長い日）"]); ax.set_ylim(0, 31); ax.set_ylabel("1年の平均の順と逆になる組（%）")
    ax.set_title("その日だけで並べると、逆になる組"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3778_three_days.png", SRC)

    # 図2：各月15日
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    cc = [BLUE if k in (0, 1, 11) else ORANGE if k in (5, 6, 7) else GREEN for k in range(12)]
    ax.bar(range(1, 13), [v[0] for v in mon], color=cc, width=.7)
    for k, v in enumerate(mon): ax.text(k + 1, v[0] + .5, f"{round_half_up(v[0], 1):.1f}", ha="center", fontsize=9)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GREEN, ORANGE)], labels=["12〜2月", "3〜5月・9〜11月", "6〜8月"], frameon=False, ncol=3, fontsize=9.5, loc="upper right")
    ax.set_xticks(range(1, 13)); ax.set_ylim(0, 34); ax.set_xlabel("測った月（15日）"); ax.set_ylabel("逆になる組（%）"); ax.set_title("各月15日の1日だけで並べたとき")
    save(fig, "a3778_months.png", SRC)

    # 図3：1年の平均の差ごと
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for k, (n, mk) in enumerate(zip(NAMES, "osD")): ax.plot(range(6), band[k], color=col[k], marker=mk, lw=2, label=n)
    ax.set_xticks(range(6)); ax.set_xticklabels(label, fontsize=9.5); ax.set_ylim(0, 45); ax.set_xlabel("2か所の1年の平均の差"); ax.set_ylabel("その組のうち逆になる割合（%）")
    ax.set_title("冬の逆は近い場所どうしに多く、5月と夏は差が大きくても残る"); ax.legend(frameon=False)
    save(fig, "a3778_by_year_gap.png", SRC)

    # 図4：1つの庭（平均と同じ向き＝冬がいちばん少ない、始めの庭）
    v = np.stack([per[n][:, 0] for n in NAMES], 1); r = int(np.argmax((v[:, 0] < v[:, 1]) & (v[:, 0] < v[:, 2])))
    out["sample_yard"] = r + 1
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharex=True)
    for k, ax in enumerate(axes):
        ax.plot(year[r], h[r, 12 + k], "o", color=LIGHT, mec=col[k], mew=.7, ms=4.5); ax.set_title(f"{NAMES[k]}（逆 {round_half_up(v[r, k], 1):.1f}%）", fontsize=12, color=col[k])
        ax.set_xlabel("1年の平均（時間）"); ax.set_ylim(0, 14.5)
    axes[0].set_ylabel("その日の時間（時間）"); fig.suptitle(f"庭{r + 1}の192か所（冬の逆がいちばん少ない、始めの庭）", y=1.02); fig.tight_layout()
    save(fig, "a3778_one_yard.png", SRC)
    json.dump(out, open(RES / "a3778_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(DATA / "one_yard.csv", ["置き場所の番号", "1年の平均（時間）"] + [f"{n}（時間）" for n in NAMES], [[p + 1, f"{year[r, p]:.6f}"] + [f"{h[r, 12 + k, p]:.6f}" for k in range(3)] for p in range(year.shape[1])])


if __name__ == "__main__":
    main()
