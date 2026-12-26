"""3783 1年の平均で1日7時間ほど日の当たる場所どうしでも、4時間以上当たる日は1年に何日あり、少ない方の1割の場所と真ん中の場所とで何日違うのか？

主な計算：共通の場（場の種3777、300の庭）で、3日目から5日おきの73日を数える。確かめは a3783_check_days.py と a3783_check_rules.py。
"""
import json, time
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scene import *


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    c = collect(curves=True); w = np.abs(c["mean"] - MID) <= HALF + 1e-9; v = c["count"][LINE][w]; days = c["days"]
    print("main", round(time.time() - t0, 1), flush=True)
    m = points(c); out["main"] = {**m, "yards_with_place": int(w.any(1).sum()), "band": redraw(c), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "all_year_pct": float(100 * (v >= 364.9).mean()), "days_counted": len(days)}
    out["lines"] = [{"line_h": L, **points(c, line=L)} for L in LINES]
    out["width"] = [{"half_min": h * 60, **points(c, half=h)} for h in (.125, .25, .5)]
    out["mid"] = [{"mean_h": q, **points(c, mid=q)} for q in (6., 7., 8.)]
    # 日数の少ない1割・真ん中のあたり・1年中の場所の、日ごとの時間
    H = np.stack([c["hours"][:, i][w] for i in range(len(days))], 1).astype(float); low = c["low"][w]      # [場所, 日]
    sets = {"少ない1割": v <= m["p10"] + .1, "真ん中のあたり": np.abs(v - m["p50"]) <= 5.1, "1年中": v >= 364.9}
    k_w, k_s = int(np.argmin(np.abs(days - WINTER))), int(np.argmin(np.abs(days - SUMMER))); grp = []
    for n, s in sets.items():
        grp.append({"group": n, "places": int(s.sum()), "days_min": float(v[s].min()), "days_max": float(v[s].max()), "mean_h": float(H[s].mean()), "winter_h": float(H[s, k_w].mean()), "summer_h": float(H[s, k_s].mean()), "zero_day_pct": float(100 * (H[s] <= 1e-9).mean())})
    out["groups"] = grp; out["group_days"] = [int(days[k_w]), int(days[k_s])]
    # 線に届かない日が、1年のどこにあるか（数えた日を、日の短い3か月・長い3か月と、その間の2つに分ける）
    d = H < LINE - 1e-9; part = [("11〜1月", (days <= 31) | (days >= 305)), ("2〜4月", (days > 31) & (days <= 120)), ("5〜7月", (days > 120) & (days <= 212)), ("8〜10月", (days > 212) & (days < 305))]
    out["short_days_when"] = [{"group": n, **{p: float(100 * d[s][:, q].sum() / max(d[s].sum(), 1)) for p, q in part}} for n, s in sets.items() if d[s].any()]
    # 見本：平均が7時間の前後15分で、少ない1割と真ん中のあたりの両方の場所がある、最初の庭
    cnt = c["count"][LINE]; ok = [r for r in range(RUNS) if (cnt[r][w[r]] <= m["p10"] + .1).any() and (np.abs(cnt[r][w[r]] - m["p50"]) <= 5.1).any()]; r = ok[0]; xs, ys = places(); ex = []
    for n, cond in (("少ない1割", cnt[r] <= m["p10"] + .1), ("真ん中のあたり", np.abs(cnt[r] - m["p50"]) <= 5.1)):
        i = int(np.flatnonzero(w[r] & cond)[0]); ex.append({"group": n, "yard": r + 1, "x_m": float(xs[i % len(xs)]), "y_m": float(ys[i // len(xs)]), "mean_h": float(c["mean"][r, i]), "days": float(cnt[r, i]), "index": i})
    out["example"] = ex
    json.dump(out, open(RES / "a3783_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "lines.csv", [{"change": f"線{int(q['line_h'])}時間", **q} for q in out["lines"]]); wcsv(RES / "groups.csv", grp)
    wcsv(DATA / "places.csv", [{"yard": int(a) + 1, "x_m": float(xs[b % len(xs)]), "y_m": float(ys[b // len(xs)]), "mean_h": float(c["mean"][a, b]), "days_over_4h": int(round(cnt[a, b])), "shortest_h": float(c["low"][a, b])} for a, b in zip(*np.nonzero(w))])

    # 図1：見本の2か所
    fig, ax = plt.subplots(figsize=(10, 4.8)); tick = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    for e, col, ls in zip(ex, (GOLD, INK), ("-", "--")):
        ax.plot(days, c["hours"][r, :, e["index"]], color=col, ls=ls, lw=2.4, label=f"平均{round_half_up(e['mean_h'], 2):.2f}時間・4時間以上は{int(round(e['days']))}日（{e['group']}）")
    ax.axhline(LINE, color=GRAY, lw=1.4, ls=":"); ax.text(366, LINE, "4時間", va="center", fontsize=9.5, color=INK)
    ax.set_xticks(tick); ax.set_xticklabels([f"{k}月" for k in range(1, 13)]); ax.set_xlim(1, 365); ax.set_ylim(0, 15.5); ax.set_ylabel("日の当たる時間（時間）"); ax.set_xlabel("月（目もりは各月の1日）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("平均はどちらも7時間ほどでも、4時間に届かない日の数は違う", fontsize=12); save(fig, "a3783_two_places.png", SRC + f"。{r + 1}つ目の庭の2か所（少ない1割と真ん中のあたりの両方がある、最初の庭）")

    # 図2：日数の分布
    fig, ax = plt.subplots(figsize=(10, 4.6)); x = np.arange(190, 366, 5); y = [100 * float((np.abs(v - q) < .1).mean()) for q in x]
    ax.bar(x, y, 4.2, color=[GOLD if q <= m["p10"] else LIGHT for q in x]); ax.text(359, y[-1] - 2.2, f"1年中\n{round_half_up(y[-1], 1)}%", ha="right", fontsize=9.5)
    for q, t in ((m["p10"], "10%点"), (m["p50"], "50%点")): ax.axvline(q, color=INK, lw=1.2, ls=":"); ax.text(q, 31, f"{t}\n{int(q)}日", ha="center", va="bottom", fontsize=10, bbox=dict(fc="white", ec="none", pad=2))
    ax.annotate("", (m["p50"], 25), (m["p10"], 25), arrowprops=dict(arrowstyle="<->", color=INK)); ax.text((m["p10"] + m["p50"]) / 2, 25.6, f"{int(m['diff'])}日", ha="center", fontsize=11)
    ax.set_xlim(187, 370); ax.set_ylim(0, 42); ax.set_xlabel("4時間以上当たる日数（1年あたり、5日刻み）"); ax.set_ylabel("場所の割合（%）")
    ax.legend(handles=[Patch(fc=GOLD, label="10%点までの場所"), Patch(fc=LIGHT, label="そのほかの場所")], frameon=False, loc="upper center", bbox_to_anchor=(.45, .99))
    ax.set_title(f"平均が7時間の前後15分に入る{m['places']:,}か所の、4時間以上当たる日数", fontsize=12, pad=14); save(fig, "a3783_days_hist.png", SRC)

    # 図3：組ごとの日ごとの平均
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for (n, s), col, ls in zip(sets.items(), (GOLD, INK, LIGHT), ("-", "--", "-")):
        ax.plot(days, H[s].mean(0), color=col, ls=ls, lw=2.6, label=f"{n}（{int(s.sum()):,}か所）")
    ax.axhline(LINE, color=GRAY, lw=1.4, ls=":"); ax.text(366, LINE, "4時間", va="center", fontsize=9.5, color=INK)
    ax.set_xticks(tick); ax.set_xticklabels([f"{k}月" for k in range(1, 13)]); ax.set_xlim(1, 365); ax.set_ylim(0, 14.5); ax.set_ylabel("日の当たる時間の平均（時間）"); ax.set_xlabel("月（目もりは各月の1日）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("日数の少ない1割の場所は、夏に長く、冬に短い", fontsize=12); save(fig, "a3783_groups_by_day.png", SRC + "。どの組も、1年の平均は7時間の前後15分")
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), "yard", r + 1)


if __name__ == "__main__":
    main()
