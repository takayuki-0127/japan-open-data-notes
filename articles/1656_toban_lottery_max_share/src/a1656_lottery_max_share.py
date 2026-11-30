"""1656 毎日くじで1人選ぶと、1年でいちばん多く当たる人は、平均の何倍になるのか？（架空のデータ）

企画72の共通の場：架空の職場の大人の集まりの当番（9人 A〜I、1日1人）。
架空の1年＝52週×月〜金＝260日、休業日10日で営業日250日。休みは1人1営業日あたり4%で別々に。
くじ：その日に休んでいない人から1人を同じ割合で選ぶ。比べ：順に回す「飛ばす」決まり。
くり返しは10,000年（種は記事番号1656）。年ごとに休みの表を引き、くじはそのあとに引く。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED_FIELD, SEED = 1653, 1656
SRC = "架空の職場の当番（企画72の共通の場、作成者が置いた暦・休み・くじの乱数、seed 1653・1656）"
DAYS, WEEKS = 260, 52
HOLIDAYS = [5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)] + [5 * 25 + 4, 5 * 25 + 5] + [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5]
OPEN = np.array([d for d in range(1, DAYS + 1) if d not in HOLIDAYS])  # 営業日（日の番号）
YEARS = 10_000
P_ABS = 0.04
NAMES = "ABCDEFGHIJ"
WD = "月火水木金"


def qpt(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x))
    return s[max(int(math.ceil(q * len(s) - 1e-9)) - 1, 0)]


def draw_years(rng, n, p, years):
    """年ごとに休みの表（260日×n）を引き、そのあとにくじの乱数（営業日250日分）を引く"""
    absent = np.empty((years, len(OPEN), n), bool)
    u = np.empty((years, len(OPEN)))
    for y in range(years):
        a = rng.random((DAYS, n)) < p
        absent[y] = a[OPEN - 1]
        u[y] = rng.random(len(OPEN))
    return absent, u


def run_lottery(absent, u):
    years, nd, n = absent.shape
    avail = ~absent
    counts = np.zeros((years, n), int)
    none = 0
    rows = np.arange(years)
    for d in range(nd):
        av = avail[:, d, :]
        k = av.sum(1)
        ok = k > 0
        none += int((~ok).sum())
        idx = np.floor(u[:, d] * k).astype(int)
        cs = np.cumsum(av, 1)
        hit = (cs == (idx + 1)[:, None]) & av
        who = hit.argmax(1)
        counts[rows[ok], who[ok]] += 1
    return counts, none


def run_rotation(absent):
    """飛ばす決まり：札の人から順に見て最初に休んでいない人。札はその人の次へ"""
    years, nd, n = absent.shape
    avail = ~absent
    counts = np.zeros((years, n), int)
    ptr = np.zeros(years, int)
    rows = np.arange(years)
    none = 0
    for d in range(nd):
        order = (ptr[:, None] + np.arange(n)) % n
        av = avail[rows[:, None], d, order]
        ok = av.any(1)
        none += int((~ok).sum())
        first = av.argmax(1)
        who = order[rows, first]
        counts[rows[ok], who[ok]] += 1
        ptr = np.where(ok, (who + 1) % n, ptr)
    return counts, none


def summ(counts):
    tot = counts.sum(1)
    n = counts.shape[1]
    mean = tot / n
    r = counts.max(1) / mean
    rmin = counts.min(1) / mean
    gap = counts.max(1) - counts.min(1)
    return {"people": n, "per_person_mean_raw": float(mean.mean()),
            "max_count_mean_raw": float(counts.max(1).mean()),
            "min_count_mean_raw": float(counts.min(1).mean()),
            "max_ratio_mean_raw": float(r.mean()),
            "max_ratio_mean": round(float(r.mean()), 3),
            "max_ratio_p10": round(float(qpt(r, .1)), 4), "max_ratio_p50": round(float(qpt(r, .5)), 4),
            "max_ratio_p90": round(float(qpt(r, .9)), 4),
            "min_ratio_mean": round(float(rmin.mean()), 3),
            "gap_mean_raw": float(gap.mean()), "gap_mean": round(float(gap.mean()), 3),
            "gap_p10": int(qpt(gap, .1)), "gap_p50": int(qpt(gap, .5)), "gap_p90": int(qpt(gap, .9)),
            "max_count_p10": int(qpt(counts.max(1), .1)), "max_count_p50": int(qpt(counts.max(1), .5)),
            "max_count_p90": int(qpt(counts.max(1), .9)),
            "share_ratio_ge_1_2_pct": round(float((r >= 1.2).mean() * 100), 2)}


def main():
    t0 = time.time()
    # 共通の場の確かめ
    frng = np.random.default_rng(SEED_FIELD)
    field = frng.random((DAYS, 10)) < P_ABS
    check = {"absent_all_260x10": int(field.sum()), "absent_open_AtoI": int(field[OPEN - 1][:, :9].sum()),
             "expected_260x10": 132, "expected_open_AtoI": 118, "open_days": int(len(OPEN)),
             }
    check["match"] = check["absent_all_260x10"] == 132 and check["absent_open_AtoI"] == 118

    rng = np.random.default_rng(SEED)
    # 基本：9人・休み4%・10,000年
    ab, u = draw_years(rng, 9, P_ABS, YEARS)
    lot, none_lot = run_lottery(ab, u)
    rot, none_rot = run_rotation(ab)
    base_lot, base_rot = summ(lot), summ(rot)

    # 例の1年：共通の場の休みの表（A〜I・営業日）で、くじは基本のあとに同じ乱数から引く
    ex_abs = field[OPEN - 1][:, :9][None]
    ex_u = rng.random(len(OPEN))[None]
    ex_lot, _ = run_lottery(ex_abs, ex_u)
    ex_rot, _ = run_rotation(ex_abs)
    example = {"lottery_counts": ex_lot[0].tolist(), "rotation_counts": ex_rot[0].tolist(),
               "lottery_max": int(ex_lot.max()), "lottery_min": int(ex_lot.min()),
               "lottery_max_ratio": round(float(ex_lot.max() / (ex_lot.sum() / 9)), 4),
               "rotation_max": int(ex_rot.max()), "rotation_min": int(ex_rot.min()),
               "rotation_max_ratio": round(float(ex_rot.max() / (ex_rot.sum() / 9)), 4)}
    # 例の1年の日ごとの記録（くじ）
    av = ~ex_abs[0]
    who_day = []
    for d in range(len(OPEN)):
        k = av[d].sum(); idx = int(math.floor(ex_u[0, d] * k))
        who_day.append(NAMES[np.flatnonzero(av[d])[idx]])
    pd.DataFrame({"day": OPEN, "week": (OPEN - 1) // 5 + 1, "weekday": [WD[(d - 1) % 5] for d in OPEN],
                  **{f"absent_{NAMES[i]}": ex_abs[0][:, i].astype(int) for i in range(9)},
                  "duty_lottery": who_day}).to_csv(DATA / "example_year.csv", index=False)

    # 何年分を足して数えるか（基本の10,000年を続けて区切る）
    multi = []
    for Y in (1, 2, 5, 10, 25):
        g = lot[: YEARS // Y * Y].reshape(-1, Y, 9).sum(1)
        s = summ(g); s["years"] = Y; s["groups"] = len(g)
        multi.append(s)
    multi = pd.DataFrame(multi)

    # いちばん多い人は年ごとに入れかわるか
    mx = lot == lot.max(1, keepdims=True)
    again = float((mx[:-1] & mx[1:]).any(1).mean() * 100)
    share_top = (mx.mean(0) * 100).round(2).tolist()

    # 確かめ：人数 7・9・10 × 休み 0%・4%・10%
    rob = []
    for n in (7, 9, 10):
        for p in (0.0, 0.04, 0.10):
            if n == 9 and p == P_ABS:
                sl, sr, nl, nr = base_lot, base_rot, none_lot, none_rot
            else:
                a2, u2 = draw_years(rng, n, p, YEARS)
                c1, nl = run_lottery(a2, u2); c2, nr = run_rotation(a2)
                sl, sr = summ(c1), summ(c2)
            rob.append({"people": n, "absent_pct": p * 100, "per_person_mean": round(sl["per_person_mean_raw"], 3),
                        "lottery_max_ratio_mean": sl["max_ratio_mean"], "lottery_max_ratio_p10": sl["max_ratio_p10"],
                        "lottery_max_ratio_p90": sl["max_ratio_p90"], "lottery_gap_mean": sl["gap_mean"],
                        "rotation_max_ratio_mean": sr["max_ratio_mean"], "rotation_gap_mean": sr["gap_mean"],
                        "no_duty_days_lottery": nl, "no_duty_days_rotation": nr})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)
    multi.to_csv(RES / "by_years.csv", index=False)
    pd.DataFrame(lot, columns=list(NAMES[:9])).assign(year=np.arange(1, YEARS + 1))[["year"] + list(NAMES[:9])].to_csv(
        DATA / "lottery_counts_10000years.csv", index=False)

    out = {"field_check": check, "base_lottery": base_lot, "base_rotation": base_rot,
           "no_duty_days_lottery": none_lot, "no_duty_days_rotation": none_rot,
           "example_year": example, "top_again_next_year_pct": round(again, 2),
           "share_years_top_by_person_pct": dict(zip(NAMES[:9], share_top)),
           "by_years": multi[["years", "groups", "per_person_mean_raw", "max_ratio_mean", "max_ratio_p10",
                              "max_ratio_p90", "gap_mean"]].to_dict("records"),
           "robust_lottery_ratio_range": [float(rob.lottery_max_ratio_mean.min()), float(rob.lottery_max_ratio_mean.max())],
           "robust_rotation_ratio_range": [float(rob.rotation_max_ratio_mean.min()), float(rob.rotation_max_ratio_mean.max())]}

    # 図1：いちばん多い人÷平均の分布（くじと飛ばす決まり）
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ml, mr = lot.max(1), rot.max(1)
    xs = np.arange(min(ml.min(), mr.min()), max(ml.max(), mr.max()) + 1)
    pd.DataFrame({"max_count": xs, "years_lottery": [int((ml == v).sum()) for v in xs],
                  "years_rotation": [int((mr == v).sum()) for v in xs]}).to_csv(RES / "max_count_dist.csv", index=False)
    ax.bar(xs - .2, [(ml == v).sum() for v in xs], .4, color=BLUE, label="毎日くじ")
    ax.bar(xs + .2, [(mr == v).sum() for v in xs], .4, color=ORANGE, label="順に回す（休んだ人を飛ばす）")
    ax.axvline(250 / 9, color=GRAY, lw=1, ls="--")
    ax.text(29.8, ax.get_ylim()[1] * .55, "点線：1人あたりの平均\n27.778回", fontsize=9, color=INK)
    ax.set_xlabel("いちばん多く当たった人の1年の回数"); ax.set_ylabel("年の数（10,000年のうち）")
    ax.set_title(f"9人・休み4%：いちばん多い人の回数（くじの平均は平均の{base_lot['max_ratio_mean']}倍）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1656_max_ratio.png", SRC)

    # 図2：例の1年（共通の場の休みの表）
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(9)
    ax.bar(x - .2, ex_lot[0], .4, color=BLUE, label="毎日くじ")
    ax.bar(x + .2, ex_rot[0], .4, color=ORANGE, label="順に回す（飛ばす）")
    for i in range(9):
        ax.text(i - .2, ex_lot[0][i] + .4, str(ex_lot[0][i]), ha="center", fontsize=8)
        ax.text(i + .2, ex_rot[0][i] + .4, str(ex_rot[0][i]), ha="center", fontsize=8)
    ax.axhline(250 / 9, color=GRAY, lw=1, ls="--")
    ax.set_xticks(x, list(NAMES[:9])); ax.set_ylim(0, max(ex_lot.max(), ex_rot.max()) + 9)
    ax.set_ylabel("1年の当番の回数"); ax.set_title("例の1年（共通の場の休みの表）の回数")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    save(fig, "a1656_example_year.png", SRC)

    # 図3：何年分で数えるか
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    yy = multi.years.astype(str) + "年"
    ax.bar(yy, multi.max_ratio_mean, color=BLUE)
    ax.errorbar(np.arange(len(multi)), multi.max_ratio_mean,
                yerr=[multi.max_ratio_mean - multi.max_ratio_p10, multi.max_ratio_p90 - multi.max_ratio_mean],
                fmt="none", ecolor=INK, capsize=4, lw=1)
    for i, v in enumerate(multi.max_ratio_mean):
        ax.text(i, 0.05, f"{v}倍", ha="center", color="white", fontsize=9)
    ax.set_ylim(0, 1.6); ax.axhline(1, color=GRAY, lw=1, ls="--")
    ax.set_ylabel("いちばん多い人 ÷ 平均"); ax.set_xlabel("足して数えた年数（線は10〜90%点）")
    ax.set_title("毎日くじ：足す年数を増やすと平均に近づく")
    save(fig, "a1656_by_years.png", SRC)

    with open(RES / "a1656_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
