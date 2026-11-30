"""1662 1日ずつではなく1週ずつまとめて回すと、1年の回数の差はどれだけ開き、休業日のある週に当たった人はどれだけ得をするのか（当番の回り方）

企画72の共通の場（架空の職場の大人の集まりの当番、9人 A〜I、52週×月〜金＝260日、休業日10日、休み4%）。
場の作り方はこのファイルに書く（common.py は801のまま）。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED_FIELD, SEED = 1653, 1662
Y, P = 10_000, 0.04
NAMES = "ABCDEFGHIJ"
WD = "月火水木金"
SRC = "出典：架空の職場の当番（作成者が置いた決まりと乱数、場の種1653・seed 1662）"

# ---- 共通の場：暦と休業日 ----
DAYS = np.arange(1, 261)                         # 日の番号 1〜260
WEEK = (DAYS - 1) // 5 + 1                       # 週 1〜52
DOW = (DAYS - 1) % 5                             # 0=月 … 4=金
HOLI = sorted([5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)] + [5 * 25 + 4, 5 * 25 + 5] + [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5])
OPEN = ~np.isin(DAYS, HOLI)                      # 営業日
assert OPEN.sum() == 250


def quant(x, q):
    """小さい順に並べ、累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x).ravel())
    k = int(np.ceil(q * len(s) - 1e-12)) - 1
    return s[max(k, 0)].item()


def q3(x):
    return {"p10": quant(x, 0.1), "p50": quant(x, 0.5), "p90": quant(x, 0.9)}


def check_field():
    rng = np.random.default_rng(SEED_FIELD)
    a = rng.random((260, 10)) < 0.04
    return {"absent_total_260x10": int(a.sum()), "absent_open_days_A_to_I": int(a[OPEN][:, :9].sum()),
            "expected": [132, 118]}


def first_present(absent, start, n):
    """absent: (Y, n)、start: (Y,)。start から順番に見て最初に休んでいない人（全員休みは -1）"""
    out = np.full(len(start), -1)
    for k in range(n):
        c = (start + k) % n
        ok = (out < 0) & ~absent[np.arange(len(start)), c]
        out[ok] = c[ok]
    return out


def run_daily(absent, n):
    """既定の「飛ばす」決まり（1日ずつ）。absent: (Y, 260, n)"""
    y = absent.shape[0]
    tag = np.zeros(y, dtype=int)
    cnt = np.zeros((y, n), dtype=int)
    none = 0
    for d in np.where(OPEN)[0]:
        who = first_present(absent[:, d, :], tag, n)
        ok = who >= 0
        none += int((~ok).sum())
        cnt[np.arange(y)[ok], who[ok]] += 1
        tag = np.where(ok, (who + 1) % n, tag)
    return cnt, none


def run_block(absent, n, weeks_per_block):
    """1週（またはB週）ずつ回す。札の人が受け持ち、休んだ日は札の順でその人の次から最初に休んでいない人が入る（札は動かさない）"""
    y = absent.shape[0]
    cnt = np.zeros((y, n), dtype=int)
    sub = np.zeros((y, n), dtype=int)          # 代わりに入った回数
    none = 0
    for d in np.where(OPEN)[0]:
        holder = ((WEEK[d] - 1) // weeks_per_block) % n
        h = np.full(y, holder)
        who = first_present(absent[:, d, :], h, n)
        ok = who >= 0
        none += int((~ok).sum())
        cnt[np.arange(y)[ok], who[ok]] += 1
        s = ok & (who != holder)
        sub[np.arange(y)[s], who[s]] += 1
    return cnt, sub, none


def draw_years(seed, n, p):
    """年ごとに rng.random((260, n)) < p を引くのと同じ並び（1,000年ずつまとめて引く）"""
    rng = np.random.default_rng(seed)
    for _ in range(Y // 1000):
        yield rng.random((1000, 260, n)) < p


def simulate(n, p, blocks=(1,)):
    """daily と各ブロックの回数の差。同じ休みの表を両方に使う"""
    res = {"daily": [], **{f"w{b}": [] for b in blocks}}
    cnt_keep = {"daily": [], **{f"w{b}": [] for b in blocks}}
    sub_keep = {f"w{b}": [] for b in blocks}
    none = {"daily": 0, **{f"w{b}": 0 for b in blocks}}
    for ab in draw_years(SEED, n, p):
        c, z = run_daily(ab, n)
        cnt_keep["daily"].append(c); none["daily"] += z
        for b in blocks:
            c2, s2, z2 = run_block(ab, n, b)
            cnt_keep[f"w{b}"].append(c2); sub_keep[f"w{b}"].append(s2); none[f"w{b}"] += z2
    cnt_keep = {k: np.concatenate(v) for k, v in cnt_keep.items()}
    sub_keep = {k: np.concatenate(v) for k, v in sub_keep.items()}
    return cnt_keep, sub_keep, none


def no_absence(n, rule, weeks_per_block=1):
    ab = np.zeros((1, 260, n), dtype=bool)
    if rule == "daily":
        return run_daily(ab, n)[0][0]
    return run_block(ab, n, weeks_per_block)[0][0]


def gap_stats(cnt):
    g = cnt.max(1) - cnt.min(1)
    total = cnt.sum(1)
    ratio = cnt.max(1) / (total / cnt.shape[1])
    return {"gap_mean": float(g.mean()), "gap_q": q3(g), "gap_min": int(g.min()), "gap_max": int(g.max()),
            "max_over_mean_mean": float(ratio.mean()), "sd_within_year_mean": float(cnt.std(1).mean())}


def main():
    out = {"field_check": check_field(), "years": Y, "absent_rate": P, "n_people": 9,
           "holidays_day_no": HOLI, "open_days": int(OPEN.sum())}
    n = 9
    # ---- 休みがないとき（作りどおり） ----
    base_d = no_absence(n, "daily")
    base_w = no_absence(n, "week", 1)
    weeks_held = {NAMES[i]: [int(w) for w in range(1, 53) if (w - 1) % n == i] for i in range(n)}
    open_in_week = {int(w): int(OPEN[WEEK == w].sum()) for w in range(1, 53)}
    holi_weeks = [w for w, k in open_in_week.items() if k < 5]
    out["no_absence"] = {"daily_counts": dict(zip(NAMES, base_d.tolist())), "weekly_counts": dict(zip(NAMES, base_w.tolist())),
                         "daily_gap": int(base_d.max() - base_d.min()), "weekly_gap": int(base_w.max() - base_w.min()),
                         "weeks_held": weeks_held, "holiday_weeks_open_days": {int(w): open_in_week[w] for w in holi_weeks}}
    # ---- 休み4%、10,000年 ----
    cnt, sub, none = simulate(n, P, blocks=(1, 2, 4))
    out["none_days"] = none
    out["main"] = {k: gap_stats(v) for k, v in cnt.items()}
    # 1日ずつと1週ずつの差を同じ年で比べる
    gd = cnt["daily"].max(1) - cnt["daily"].min(1)
    gw = cnt["w1"].max(1) - cnt["w1"].min(1)
    out["paired"] = {"share_week_gap_larger": float((gw > gd).mean()), "share_equal": float((gw == gd).mean()),
                     "gap_ratio_of_means": float(gw.mean() / gd.mean())}
    # 人ごと（1週ずつ）
    per = []
    for i in range(n):
        held = weeks_held[NAMES[i]]
        per.append({"person": NAMES[i], "weeks_held": len(held),
                    "holiday_weeks_held": [w for w in held if w in holi_weeks],
                    "open_days_in_held_weeks": int(sum(open_in_week[w] for w in held)),
                    "weekly_mean": float(cnt["w1"][:, i].mean()), "weekly_sub_mean": float(sub["w1"][:, i].mean()),
                    "weekly_q": q3(cnt["w1"][:, i]),
                    "daily_mean": float(cnt["daily"][:, i].mean()), "daily_q": q3(cnt["daily"][:, i]),
                    "daily_no_absence": int(base_d[i]), "weekly_no_absence": int(base_w[i])})
    out["per_person"] = per
    # 休業日のある週の受け持ち：1週あたりの当番
    full_mean = 5 * (1 - P)
    out["holiday_week_gain"] = {
        "full_week_open_days": 5, "four_day_weeks": [w for w in holi_weeks if open_in_week[w] == 4],
        "three_day_weeks": [w for w in holi_weeks if open_in_week[w] == 3], "two_day_weeks": [w for w in holi_weeks if open_in_week[w] == 2],
        "lightest_person_weekly": min(per, key=lambda r: r["weekly_mean"])["person"],
        "heaviest_person_weekly": max(per, key=lambda r: r["weekly_mean"])["person"],
        "weekly_mean_max_minus_min": float(max(r["weekly_mean"] for r in per) - min(r["weekly_mean"] for r in per)),
        "daily_mean_max_minus_min": float(max(r["daily_mean"] for r in per) - min(r["daily_mean"] for r in per)),
        "expected_own_days_full_week": full_mean}
    # ---- 確かめ：人数 × 休みの割合（1日ずつと1週ずつ） ----
    rob = []
    for nn in (7, 9, 10):
        for pp in (0.0, 0.02, 0.04, 0.08):
            if pp == 0.0:
                bd, bw = no_absence(nn, "daily"), no_absence(nn, "week", 1)
                rob.append({"n": nn, "p": pp, "daily_gap_mean": float(bd.max() - bd.min()), "daily_gap_p90": int(bd.max() - bd.min()),
                            "weekly_gap_mean": float(bw.max() - bw.min()), "weekly_gap_p90": int(bw.max() - bw.min()),
                            "weekly_counts_no_absence": bw.tolist()})
                continue
            if nn == 9 and pp == P:
                c = cnt
            else:
                c, _, _ = simulate(nn, pp, blocks=(1,))
            sd_, sw_ = gap_stats(c["daily"]), gap_stats(c["w1"])
            rob.append({"n": nn, "p": pp, "daily_gap_mean": sd_["gap_mean"], "daily_gap_p90": sd_["gap_q"]["p90"],
                        "weekly_gap_mean": sw_["gap_mean"], "weekly_gap_p90": sw_["gap_q"]["p90"],
                        "weekly_over_daily": sw_["gap_mean"] / sd_["gap_mean"]})
    out["robust"] = rob
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("n_people,absent_rate,daily_gap_mean,daily_gap_p90,weekly_gap_mean,weekly_gap_p90,weekly_over_daily\n")
        for r in rob:
            wd = f"{r['weekly_over_daily']:.4f}" if "weekly_over_daily" in r else ""
            f.write(f"{r['n']},{r['p']},{r['daily_gap_mean']:.4f},{r['daily_gap_p90']},{r['weekly_gap_mean']:.4f},{r['weekly_gap_p90']},{wd}\n")
    # 単位の長さ（休みなし・休み4%）
    unit = []
    for key, lab, b in (("daily", "1日", None), ("w1", "1週", 1), ("w2", "2週", 2), ("w4", "4週", 4)):
        b0 = base_d if b is None else no_absence(n, "week", b)
        st = out["main"][key]
        unit.append({"unit": lab, "no_absence_gap": int(b0.max() - b0.min()), "no_absence_counts": b0.tolist(),
                     "gap_mean": st["gap_mean"], **{f"gap_{k}": v for k, v in st["gap_q"].items()}})
    out["unit_length"] = unit
    with open(RES / "unit_length.csv", "w", encoding="utf-8") as f:
        f.write("unit,no_absence_gap,gap_mean,gap_p10,gap_p50,gap_p90\n")
        for r in unit:
            f.write(f"{r['unit']},{r['no_absence_gap']},{r['gap_mean']:.4f},{r['gap_p10']},{r['gap_p50']},{r['gap_p90']}\n")
    with open(RES / "per_person.csv", "w", encoding="utf-8") as f:
        f.write("person,weeks_held,holiday_weeks_held,open_days_in_held_weeks,weekly_no_absence,weekly_mean,weekly_sub_mean,daily_no_absence,daily_mean\n")
        for r in per:
            f.write(f"{r['person']},{r['weeks_held']},{' '.join(map(str, r['holiday_weeks_held']))},{r['open_days_in_held_weeks']},"
                    f"{r['weekly_no_absence']},{r['weekly_mean']:.4f},{r['weekly_sub_mean']:.4f},{r['daily_no_absence']},{r['daily_mean']:.4f}\n")
    # data：例の1年（場の種1653の休みの表、A〜I）で両方の決まりを回した日ごとの当番
    rng = np.random.default_rng(SEED_FIELD)
    ex = (rng.random((260, 10)) < 0.04)[:, :9]
    ab = ex[None]
    tag, rows = 0, []
    for d in range(260):
        if not OPEN[d]:
            rows.append((d + 1, WEEK[d], WD[DOW[d]], 0, "", "", "")); continue
        whod = first_present(ab[:, d, :], np.array([tag]), 9)[0]
        tag = (whod + 1) % 9 if whod >= 0 else tag
        holder = (WEEK[d] - 1) % 9
        whow = first_present(ab[:, d, :], np.array([holder]), 9)[0]
        absn = "".join(NAMES[i] for i in range(9) if ex[d, i])
        rows.append((d + 1, WEEK[d], WD[DOW[d]], 1, absn, NAMES[whod], NAMES[whow]))
    with open(DATA / "example_year.csv", "w", encoding="utf-8") as f:
        f.write("day,week,weekday,open,absent,daily_duty,weekly_duty\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
    exd = {c: sum(1 for r in rows if r[5] == c) for c in NAMES[:9]}
    exw = {c: sum(1 for r in rows if r[6] == c) for c in NAMES[:9]}
    out["example_year"] = {"daily_counts": exd, "weekly_counts": exw,
                           "daily_gap": max(exd.values()) - min(exd.values()), "weekly_gap": max(exw.values()) - min(exw.values())}
    # 年ごとの差の分布（data）
    with open(DATA / "gap_by_year.csv", "w", encoding="utf-8") as f:
        f.write("year,daily_gap,weekly_gap\n")
        for i in range(Y):
            f.write(f"{i + 1},{gd[i]},{gw[i]}\n")

    # ---- 図 ----
    # 図1：差の分布
    fig, ax = plt.subplots(figsize=(7.5, 4))
    mx = int(max(gd.max(), gw.max()))
    xs = np.arange(0, mx + 1)
    ax.bar(xs - 0.2, [(gd == v).mean() * 100 for v in xs], 0.4, color=BLUE, label="1日ずつ（飛ばす）")
    ax.bar(xs + 0.2, [(gw == v).mean() * 100 for v in xs], 0.4, color=ORANGE, label="1週ずつ")
    ax.set_xticks(range(0, mx + 1, 2))
    ax.set_xlabel("1年でいちばん多い人と少ない人の回数の差（回）")
    ax.set_ylabel("年の割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("1年の回数の差の分布（9人・休み4%・10,000年）")
    ax.legend(frameon=False)
    save(fig, "a1662_gap_hist.png", SRC)
    # 図2：人ごとの1年の回数（休みなし）
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(n)
    ax.bar(x - 0.2, base_d, 0.4, color=BLUE, label="1日ずつ")
    ax.bar(x + 0.2, base_w, 0.4, color=ORANGE, label="1週ずつ")
    for i in range(n):
        ax.text(i + 0.2, base_w[i] + 0.3, str(base_w[i]), ha="center", fontsize=9, color=INK)
        ax.text(i - 0.2, base_d[i] + 0.3, str(base_d[i]), ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [f"{r['person']}\n{r['weeks_held']}週\n休業{5 * r['weeks_held'] - r['open_days_in_held_weeks']}日" for r in per])
    ax.set_ylim(0, 36)
    ax.set_ylabel("1年の回数（回）")
    ax.set_title("休みがないときの人ごとの1年の回数（作りどおり）")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    save(fig, "a1662_per_person.png", SRC, y=-0.1)
    # 図3：単位の長さと差（休み4%の平均と休みなし）
    fig, ax = plt.subplots(figsize=(7, 4))
    labs = [u["unit"] for u in unit]
    xx = np.arange(len(unit))
    ax.bar(xx - 0.2, [u["no_absence_gap"] for u in unit], 0.4, color=GRAY, label="休みなし（作りどおり）")
    ax.bar(xx + 0.2, [u["gap_mean"] for u in unit], 0.4, color=ORANGE, label="休み4%（10,000年の平均）")
    for i, u in enumerate(unit):
        ax.text(i - 0.2, u["no_absence_gap"] + 0.4, f"{u['no_absence_gap']}", ha="center", fontsize=9)
        ax.text(i + 0.2, u["gap_mean"] + 0.4, f"{u['gap_mean']:.3f}", ha="center", fontsize=9)
    ax.set_xticks(xx, [f"{l}ずつ" for l in labs])
    ax.set_ylim(0, None)
    ax.set_ylabel("1年の回数の差（回）")
    ax.set_title("回す単位の長さと1年の回数の差（9人）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1662_unit_length.png", SRC)

    with open(RES / "a1662_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"done {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
