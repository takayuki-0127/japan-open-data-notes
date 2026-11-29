"""1485 1%の利用者に配った版で、落ちた件数が0だったとき、落ちる率についてどこまで言え、0件でも見落としている不具合の率はどれくらいか？（架空のデータ）

作成者が置いた架空の社内の連絡のアプリ（利用者5万人）。
・利用者ごとに端末の種類（A〜F の記号だけ）と、平日1日に開く（起動する）回数の平均を置く。
  平日の平均は全体で6回、人ごとの差は形の決まった右に長い分布（形1.5）。土日は平日の0.1倍しか開かない
・1日に開く回数は、その人の平均を中心にでたらめに散らばる（回数の分布）
・新しい版は、まず利用者の1%（500人）に配り、2日（火・水）見る。落ちた（途中で止まった）件数を数える
・0件のとき言えるのは「起動1万回あたりの落ちる件数は、この値より小さいだろう」（95%の片側の上限）まで。
  上限は 1−0.05^(1÷起動回数)、ほぼ 3÷起動回数（式どおり）
・見落としの数え方：作成者が架空の版を2,000個置く。どの版にも全端末で起動1万回あたり0.5件の落ち方があり、
  30%の版には不具合を1つ足す（1万回あたり1〜100件のあいだで、対数で一様に置く）。足した不具合の半分は全端末で、
  半分は端末の種類1つ（A〜F から同じ確率で選ぶ）でだけ起きる
・1%の段で0件だった版について、全員に配ったときの本当の落ちる率と、0件からの上限を比べる
確かめ：段の大きさ（0.5・1・2%）×見る日数（1・2・3日）×始める曜日（火・金・土）の27通り、
不具合のある版の割合（10・30・50%）×1種類でだけ起きる割合（0・50・100%）の9通り。各2,000版。
seed 1485
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1485
SRC = "架空の社内の連絡のアプリ（作成者が置いた利用と落ち方からの乱数、seed 1485）"
POP = 50000
DEV = list("ABCDEF")
DEV_SHARE = np.array([0.30, 0.25, 0.20, 0.12, 0.08, 0.05])
WEEK = ["月", "火", "水", "木", "金", "土", "日"]
DAYF = np.array([1, 1, 1, 1, 1, 0.1, 0.1])
NVER = 2000
BASE_RATE = 0.5          # 起動1万回あたり、どの版にもある落ち方
BUG_SHARE = 0.30
ONE_DEV_SHARE = 0.5
BUG_LO, BUG_HI = 1.0, 100.0
PER = 10000


def r(x, d=2):
    return round(float(x), d) + 0.0


def upper0(n):
    """0件のときの95%の片側の上限（起動1万回あたり）"""
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(n > 0, (1 - 0.05 ** (1 / np.maximum(n, 1))) * PER, np.inf)


def make_users(rng):
    dev = rng.choice(6, POP, p=DEV_SHARE)
    mean = rng.gamma(1.5, 6 / 1.5, POP)
    return dev, mean


def day_factor(start, days):
    return float(sum(DAYF[(start + k) % 7] for k in range(days)))


def make_versions(rng, bug_share, one_dev_share):
    has_bug = rng.random(NVER) < bug_share
    bug_rate = np.exp(rng.uniform(np.log(BUG_LO), np.log(BUG_HI), NVER)) * has_bug
    one_dev = has_bug & (rng.random(NVER) < one_dev_share)
    bug_dev = rng.integers(0, 6, NVER)
    rate = np.full((NVER, 6), BASE_RATE)               # 版×端末の、起動1万回あたり
    allm = has_bug & ~one_dev
    rate[allm] += bug_rate[allm, None]
    rate[one_dev, bug_dev[one_dev]] += bug_rate[one_dev]
    true_all = rate @ DEV_SHARE                         # 全員に配ったときの率（開く回数は端末で同じ置き方）
    return dict(has_bug=has_bug, bug_rate=bug_rate, one_dev=one_dev, bug_dev=bug_dev, rate=rate, true_all=true_all)


def stage(rng, dev, mean, share, start, days):
    """版ごとに、段に入る人を選び、端末ごとの起動回数を返す（版×端末）"""
    n = int(round(POP * share))
    idx = rng.integers(0, POP, (NVER, n))
    lam = mean[idx] * day_factor(start, days)
    launches = rng.poisson(lam)
    out = np.zeros((NVER, 6))
    d = dev[idx]
    for k in range(6):
        out[:, k] = (launches * (d == k)).sum(axis=1)
    return out


def evaluate(rng, ver, lau):
    lam = (ver["rate"] * lau).sum(axis=1) / PER
    crashes = rng.poisson(lam)
    n = lau.sum(axis=1)
    ub = upper0(n)
    zero = crashes == 0
    ubd = upper0(lau)                                    # 端末ごとの上限
    worst = ver["rate"].max(axis=1)
    worst_k = ver["rate"].argmax(axis=1)
    worst_ub = ubd[np.arange(NVER), worst_k]
    z = zero
    res = {
        "launches_median": r(np.median(n), 0), "launches_p5": r(np.percentile(n, 5), 0), "launches_p95": r(np.percentile(n, 95), 0),
        "upper_per10k_at_median": r(upper0(np.median(n)), 2),
        "share_versions_zero_pct": r(z.mean() * 100, 2),
        "share_zero_with_added_bug_pct": r(ver["has_bug"][z].mean() * 100, 2),
        "share_bug_versions_passed_zero_pct": r(z[ver["has_bug"]].mean() * 100, 2),
        "zero_true_rate_mean_per10k": r(ver["true_all"][z].mean(), 3),
        "zero_true_rate_p90_per10k": r(np.percentile(ver["true_all"][z], 90), 3),
        "zero_true_above_upper_pct": r((ver["true_all"][z] > ub[z]).mean() * 100, 2),
        "zero_worst_device_above_overall_upper_pct": r((worst[z] > ub[z]).mean() * 100, 2),
        "zero_worst_device_above_device_upper_pct": r((worst[z] > worst_ub[z]).mean() * 100, 2),
        "zero_worst_device_rate_p90_per10k": r(np.percentile(worst[z], 90), 2),
        "zero_share_of_all_full_crashes_pct": r((ver["true_all"][z].sum() / ver["true_all"].sum()) * 100, 2),
        "zero_bug_one_device_share_pct": r(ver["one_dev"][z & ver["has_bug"]].mean() * 100, 2) if (z & ver["has_bug"]).any() else None,
        "zero_bug_rate_median_per10k": r(np.median(ver["bug_rate"][z & ver["has_bug"]]), 2) if (z & ver["has_bug"]).any() else None,
        "zero_bug_rate_max_per10k": r(ver["bug_rate"][z & ver["has_bug"]].max(), 2) if (z & ver["has_bug"]).any() else None,
        "one_device_bug_passed_zero_pct": r(z[ver["one_dev"]].mean() * 100, 2) if ver["one_dev"].any() else None,
        "all_device_bug_passed_zero_pct": r(z[ver["has_bug"] & ~ver["one_dev"]].mean() * 100, 2) if (ver["has_bug"] & ~ver["one_dev"]).any() else None,
        "zero_added_bug_share_of_true_rate_pct": r(((ver["true_all"][z] - BASE_RATE).sum() / ver["true_all"][z].sum()) * 100, 2),
    }
    return res, dict(crashes=crashes, n=n, ub=ub, zero=zero, worst=worst, worst_ub=worst_ub)


def main():
    rng = np.random.default_rng(SEED)
    dev, mean = make_users(rng)
    pd.DataFrame({"user": np.arange(1, POP + 1), "device": np.array(DEV)[dev], "weekday_launch_mean": np.round(mean, 3)}).to_csv(DATA / "users.csv", index=False)

    # 式：起動回数ごとの0件の上限
    ns = [500, 1000, 2000, 3000, 6000, 10000, 30000, 100000, 300000]
    ftab = pd.DataFrame({"launches": ns, "upper95_per10k": [r(upper0(n), 3) for n in ns], "three_over_n_per10k": [r(3 / n * PER, 3) for n in ns]})
    ftab.to_csv(RES / "formula_upper_zero.csv", index=False)
    rates = [0.5, 1, 2, 5, 10, 20, 50]
    prob0 = []
    for rt in rates:
        for n in [600, 6000, 60000]:
            prob0.append({"true_rate_per10k": rt, "launches": n, "prob_zero_pct": r(np.exp(-rt * n / PER) * 100, 2)})
    pd.DataFrame(prob0).to_csv(RES / "formula_prob_zero.csv", index=False)

    # 始める曜日×日数ごとの起動回数（期待値）と上限
    total_mean = mean.sum()
    sd_rows = []
    for s in range(7):
        for days in [1, 2, 3, 7]:
            n_exp = total_mean * 0.01 * day_factor(s, days)
            sd_rows.append({"start": WEEK[s], "days": days, "launches_expected": r(n_exp, 0), "upper95_per10k": r(upper0(n_exp), 2)})
    sd_tab = pd.DataFrame(sd_rows)
    sd_tab.to_csv(RES / "start_day_launches.csv", index=False)

    # 基本：1%・2日・火曜から
    ver = make_versions(rng, BUG_SHARE, ONE_DEV_SHARE)
    lau = stage(rng, dev, mean, 0.01, 1, 2)
    base, b = evaluate(rng, ver, lau)
    dev_l = lau.mean(axis=0)
    dev_tab = pd.DataFrame({"device": DEV, "user_share_pct": DEV_SHARE * 100, "launches_mean": np.round(dev_l, 0),
                            "upper95_per10k_if_zero": [r(upper0(x), 2) for x in dev_l]})
    dev_tab.to_csv(RES / "device_launches_upper.csv", index=False)
    vt = pd.DataFrame({"version": np.arange(1, NVER + 1), "has_added_bug": ver["has_bug"].astype(int), "added_bug_per10k": np.round(ver["bug_rate"], 3),
                       "one_device_only": ver["one_dev"].astype(int), "bug_device": np.where(ver["one_dev"], np.array(DEV)[ver["bug_dev"]], ""),
                       "true_rate_all_per10k": np.round(ver["true_all"], 4), "stage_launches": b["n"].astype(int), "stage_crashes": b["crashes"],
                       "upper95_if_zero_per10k": np.round(b["ub"], 3)})
    vt.to_csv(DATA / "versions_base.csv", index=False)

    # 0件で通った版の内訳（足した不具合の大きさの区切り）
    z = b["zero"]
    band = []
    edges = [0, 1, 3, 10, 30, 101]
    for lo, hi in zip(edges[:-1], edges[1:]):
        for kind, mk in [("all_devices", ver["has_bug"] & ~ver["one_dev"]), ("one_device", ver["one_dev"])]:
            m = mk & (ver["bug_rate"] >= lo) & (ver["bug_rate"] < hi)
            if lo == 0:
                continue
            band.append({"added_bug_from_per10k": lo, "added_bug_to_per10k": hi, "kind": kind, "versions": int(m.sum()),
                         "passed_zero_pct": r(z[m].mean() * 100, 2) if m.sum() else None})
    band = pd.DataFrame(band)
    band.to_csv(RES / "passed_zero_by_bug_size.csv", index=False)

    # 確かめ1：段の大きさ×日数×始める曜日
    grid = []
    for share in [0.005, 0.01, 0.02]:
        for days in [1, 2, 3]:
            for s in [1, 4, 5]:
                v = make_versions(rng, BUG_SHARE, ONE_DEV_SHARE)
                l = stage(rng, dev, mean, share, s, days)
                res, _ = evaluate(rng, v, l)
                grid.append({"stage_share_pct": share * 100, "days": days, "start": WEEK[s], **res})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid_stage.csv", index=False)

    # 確かめ2：版の置き方
    g2 = []
    for bs in [0.1, 0.3, 0.5]:
        for od in [0.0, 0.5, 1.0]:
            v = make_versions(rng, bs, od)
            l = stage(rng, dev, mean, 0.01, 1, 2)
            res, _ = evaluate(rng, v, l)
            g2.append({"bug_version_share_pct": bs * 100, "one_device_share_pct": od * 100, **res})
    g2 = pd.DataFrame(g2)
    g2.to_csv(RES / "grid_versions.csv", index=False)

    out = {"setup": {"users": POP, "stage_users": 500, "stage_days": 2, "start": "火", "versions": NVER, "base_rate_per10k": BASE_RATE,
                     "added_bug_version_share_pct": BUG_SHARE * 100, "one_device_share_of_bugs_pct": ONE_DEV_SHARE * 100,
                     "weekday_launch_mean_all": r(mean.mean(), 3), "weekend_factor": 0.1},
           "formula": {"upper_at_6000_per10k": r(upper0(6000), 3), "three_over_6000_per10k": r(3 / 6000 * PER, 3)},
           "base": base,
           "start_tue_2days_expected": sd_tab[(sd_tab.start == "火") & (sd_tab.days == 2)].iloc[0].to_dict(),
           "start_sat_2days_expected": sd_tab[(sd_tab.start == "土") & (sd_tab.days == 2)].iloc[0].to_dict(),
           "start_fri_2days_expected": sd_tab[(sd_tab.start == "金") & (sd_tab.days == 2)].iloc[0].to_dict(),
           "grid_stage_range": {k: [r(grid[k].min(), 3), r(grid[k].max(), 3)] for k in
                                ["launches_median", "upper_per10k_at_median", "share_versions_zero_pct", "share_zero_with_added_bug_pct",
                                 "zero_true_rate_mean_per10k", "zero_true_above_upper_pct", "zero_worst_device_above_overall_upper_pct",
                                 "zero_worst_device_above_device_upper_pct", "one_device_bug_passed_zero_pct", "all_device_bug_passed_zero_pct",
                                 "share_bug_versions_passed_zero_pct"]},
           "grid_versions_range": {k: [r(g2[k].min(), 3), r(g2[k].max(), 3)] for k in
                                   ["share_zero_with_added_bug_pct", "zero_true_rate_mean_per10k", "zero_true_above_upper_pct",
                                    "zero_worst_device_above_overall_upper_pct", "zero_worst_device_above_device_upper_pct"]}}
    for k in ["start_tue_2days_expected", "start_sat_2days_expected", "start_fri_2days_expected"]:
        out[k] = {kk: (vv if isinstance(vv, str) else r(vv, 2)) for kk, vv in out[k].items()}
    with open(RES / "a1485_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：起動回数と0件の上限（式）
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    xs = np.logspace(2.5, 5.5, 200)
    ax.plot(xs, upper0(xs), color=BLUE, lw=2)
    for lab, row, c in [("火曜から2日", out["start_tue_2days_expected"], BLUE), ("土曜から2日", out["start_sat_2days_expected"], ORANGE)]:
        n_, u_ = row["launches_expected"], row["upper95_per10k"]
        ax.plot([n_], [u_], "o", color=c)
        ax.annotate(f"{lab}：起動{n_:,.0f}回→{u_:.2f}件", (n_, u_), (n_ * 1.6, u_ * 1.25), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("1%の段で見た起動の回数（対数の目盛り）"); ax.set_ylabel("0件のときの上限（起動1万回あたり、対数）")
    ax.set_title("0件から言えるのは「約3÷起動回数より小さい」まで（式どおり）", fontsize=11.5)
    save(fig, "a1485_upper.png", "出典：" + SRC + "。線は式の値、点は利用者500人の起動回数の見込み")

    # 図2：始める曜日ごとの2日間の起動回数
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    t2 = sd_tab[sd_tab.days == 2]
    cols = [ORANGE if s in ("金", "土", "日") else BLUE for s in t2.start]
    ax.bar(range(7), t2.launches_expected, color=cols)
    for i, (n_, u_) in enumerate(zip(t2.launches_expected, t2.upper95_per10k)):
        ax.text(i, n_ + 120, f"{n_:,.0f}回\n上限{u_:.2f}件", ha="center", fontsize=8)
    ax.set_xticks(range(7)); ax.set_xticklabels([f"{s}曜から" for s in t2.start])
    ax.set_ylim(0, t2.launches_expected.max() * 1.25); ax.set_ylabel("1%（500人）の2日間の起動回数")
    ax.set_title("同じ1%・2日でも、土日にかかると起動回数が減り、上限が広がる", fontsize=11.5)
    save(fig, "a1485_startday.png", "出典：" + SRC + "。起動回数は見込みの値、上限は0件のときの起動1万回あたり")

    # 図3：足した不具合の大きさごとの、0件で通った割合
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labs = ["1〜3件", "3〜10件", "10〜30件", "30〜100件"]
    x = np.arange(4)
    for k, (kind, c, nm) in enumerate([("all_devices", BLUE, "全端末で起きる不具合"), ("one_device", ORANGE, "端末1種類だけで起きる不具合")]):
        v = band[band.kind == kind].passed_zero_pct.values
        ax.bar(x + (k - 0.5) * 0.38, v, width=0.38, color=c, label=nm)
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 0.5) * 0.38, vi + 1.2, f"{vi:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_xlabel("足した不具合の大きさ（起きる端末での、起動1万回あたり）")
    ax.set_ylim(0, 80); ax.set_ylabel("1%の段で0件で通った版の割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("端末1種類だけで起きる不具合は、大きくても0件で通りやすい（1%・2日・火曜から）", fontsize=11)
    save(fig, "a1485_passed.png", "出典：" + SRC + "。2,000版のうち不具合を足した版（区切りごとに60〜79版）")


if __name__ == "__main__":
    main()
