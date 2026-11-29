"""A1488 配る割合を上げるたびに累計で落ちる率を見ると、あとの段で初めて入った端末の不具合はどれだけ薄まるか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1488
SRC = "出典：架空の写真整理のアプリの起動と落ちた記録（作成者が置いた率からの乱数、seed 1488）"
DEV = list("ABCDEF")
SHARE = np.array([0.24, 0.22, 0.18, 0.16, 0.10, 0.10])
OLD = np.array([2.0, 2.5, 3.0, 3.5, 4.5, 5.0])  # 起動1万回あたり
MEAN_LAUNCH, SHAPE = 3.0, 2.0
STAGES = [0.01, 0.10, 0.50]
LATE_STAGE = 2  # 端末Fは50%の段から


def simulate(rng, n_users=1_000_000, bug=20.0, late_dev=5, late_share=None,
             stage_days=(3, 3, 5), late_stage=LATE_STAGE, keep_users=False):
    share = SHARE.copy()
    if late_share is not None:
        rest = (1 - late_share) / (1 - share[late_dev])
        share = share * rest
        share[late_dev] = late_share
    dev = rng.choice(6, size=n_users, p=share / share.sum())
    m = rng.gamma(SHAPE, MEAN_LAUNCH / SHAPE, size=n_users)
    u = rng.random(n_users)
    new_rate = OLD.copy(); new_rate[late_dev] += bug
    rows = []
    day = 0
    for s, (frac, nd) in enumerate(zip(STAGES, stage_days)):
        on_new = (u < frac) & ((dev != late_dev) | (s >= late_stage))
        for _ in range(nd):
            day += 1
            lau = rng.poisson(m)
            for d in range(6):
                for ver, mask, rate in (("new", on_new, new_rate[d]), ("old", ~on_new, OLD[d])):
                    L = int(lau[mask & (dev == d)].sum())
                    c = int(rng.binomial(L, rate / 1e4)) if L > 0 else 0
                    rows.append((day, s, ver, DEV[d], L, c, L * rate / 1e4))
    df = pd.DataFrame(rows, columns=["day", "stage", "ver", "device", "launches", "crashes", "expected"])
    if keep_users:
        return df, dev, m, u
    return df


def daily_table(df, late_entry_day, col="crashes"):
    g = df.groupby(["day", "stage", "ver"])[["launches", col]].sum().unstack("ver")
    out = pd.DataFrame({"day": g.index.get_level_values(0), "stage": g.index.get_level_values(1)})
    for v in ("new", "old"):
        L = g[("launches", v)].values; C = g[(col, v)].values
        out[f"{v}_launches"] = L; out[f"{v}_crashes"] = C
        out[f"{v}_daily"] = np.where(L > 0, C / np.maximum(L, 1) * 1e4, np.nan)
        out[f"{v}_cum"] = np.cumsum(C) / np.maximum(np.cumsum(L), 1) * 1e4
    out["ratio_daily"] = out["new_daily"] / out["old_daily"]
    out["ratio_cum"] = out["new_cum"] / out["old_cum"]
    return out.reset_index(drop=True)


def first_alarm(t, col, entry_day, thr=1.5):
    hit = t[(t["day"] >= entry_day) & (t[col] > thr)]
    return int(hit["day"].iloc[0]) if len(hit) else None


def row(tab, day):
    return tab[tab.day == day].iloc[0]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    stage_days = (3, 3, 5)
    entry = sum(stage_days[:LATE_STAGE]) + 1  # 7日目
    last = sum(stage_days)
    df, dev, m, u = simulate(rng, keep_users=True)
    t = daily_table(df, entry)                    # 落ちた件数（乱数）
    te = daily_table(df, entry, "expected")       # 起動の数×置いた率（落ちる件数の振れなし）
    out = t.copy()
    for c in ("new_daily", "new_cum", "old_daily", "old_cum", "ratio_daily", "ratio_cum"):
        out[c + "_expected"] = te[c]
    out.round(4).to_csv(RES / "daily_base.csv", index=False)

    # 対照：はじめの段からいる端末Aに同じ大きさの不具合
    dfc = simulate(np.random.default_rng(SEED + 1), late_dev=0, late_stage=0)
    tce = daily_table(dfc, 1, "expected")

    base = {}
    for d in range(entry, last + 1):
        r, re_ = row(t, d), row(te, d)
        base[f"day{d}"] = {
            "observed": {"new_daily": round(float(r.new_daily), 3), "new_cum": round(float(r.new_cum), 3),
                         "old_daily": round(float(r.old_daily), 3), "old_cum": round(float(r.old_cum), 3),
                         "ratio_daily": round(float(r.ratio_daily), 4), "ratio_cum": round(float(r.ratio_cum), 4)},
            "expected": {"new_daily": round(float(re_.new_daily), 3), "new_cum": round(float(re_.new_cum), 3),
                         "old_daily": round(float(re_.old_daily), 3), "old_cum": round(float(re_.old_cum), 3),
                         "ratio_daily": round(float(re_.ratio_daily), 4), "ratio_cum": round(float(re_.ratio_cum), 4),
                         "excess_daily": round(float(re_.new_daily - re_.old_daily), 3),
                         "excess_cum": round(float(re_.new_cum - re_.old_cum), 3),
                         "cum_over_daily_pct": round(float((re_.new_cum - re_.old_cum) / (re_.new_daily - re_.old_daily) * 100), 2)}}
    newL = df[df.ver == "new"].groupby("day").launches.sum()
    newF = df[(df.ver == "new") & (df.device == "F")].groupby("day").launches.sum().reindex(newL.index, fill_value=0)
    shares = {}
    for d in range(entry, last + 1):
        sd_, sc_ = newF[d] / newL[d], newF[:d].sum() / newL[:d].sum()
        shares[f"day{d}"] = {"F_share_day_pct": round(float(sd_ * 100), 2), "F_share_cum_pct": round(float(sc_ * 100), 2),
                             "cum_over_day_pct": round(float(sc_ / sd_ * 100), 2)}
    before = t[t.day < entry]
    main_res = {
        "n_users": int(len(dev)),
        "stage_days": {"1pct": 3, "10pct": 3, "50pct": 5}, "F_entry_day": entry,
        "true_rates_per10k": {"old": dict(zip(DEV, OLD.tolist())), "new_F": float(OLD[5] + 20.0)},
        "base": base,
        "F_share_of_new_launches": shares,
        "new_launches_cum_before_F_entry": int(newL[:entry - 1].sum()),
        "new_launches_day_F_entry": int(newL[entry]),
        "alarm_1p5": {"observed_daily_first_day": first_alarm(t, "ratio_daily", entry),
                      "observed_cum_first_day": first_alarm(t, "ratio_cum", entry),
                      "expected_daily_first_day": first_alarm(te, "ratio_daily", entry),
                      "expected_cum_first_day": first_alarm(te, "ratio_cum", entry)},
        "before_F_entry_observed": {"new_daily_min": round(float(before.new_daily.min()), 3),
                                    "new_daily_max": round(float(before.new_daily.max()), 3),
                                    "ratio_daily_max": round(float(before.ratio_daily.max()), 4),
                                    "days_ratio_daily_over_1p5": int((before.ratio_daily > 1.5).sum())},
        "control_bug_on_A_expected": {f"day{d}": {
            "excess_daily": round(float(row(tce, d).new_daily - row(tce, d).old_daily), 3),
            "excess_cum": round(float(row(tce, d).new_cum - row(tce, d).old_cum), 3),
            "cum_over_daily_pct": round(float((row(tce, d).new_cum - row(tce, d).old_cum) / (row(tce, d).new_daily - row(tce, d).old_daily) * 100), 2)}
            for d in (1, 4, 7, 11)},
    }

    # 確かめ：不具合の大きさ×端末Fの割合×10%の段の日数（落ちる件数は振れなしの見込み）
    grid = []
    rng_g = np.random.default_rng(SEED + 2)
    for bug in (10.0, 20.0, 40.0):
        for fs in (0.05, 0.10, 0.20):
            for d10 in (1, 3, 7):
                sd = (3, d10, 5)
                e = sum(sd[:2]) + 1
                tg = daily_table(simulate(rng_g, n_users=300_000, bug=bug, late_share=fs, stage_days=sd), e, "expected")
                r1, r3, r5 = row(tg, e), row(tg, e + 2), row(tg, e + 4)
                ad, ac = first_alarm(tg, "ratio_daily", e), first_alarm(tg, "ratio_cum", e)
                f = lambda r: round(float((r.new_cum - r.old_cum) / (r.new_daily - r.old_daily) * 100), 2)
                grid.append({"bug_per10k": bug, "F_share_pct": fs * 100, "days_at_10pct": d10,
                             "cum_over_daily_day1_pct": f(r1), "cum_over_daily_day3_pct": f(r3), "cum_over_daily_day5_pct": f(r5),
                             "ratio_daily_day1": round(float(r1.ratio_daily), 4), "ratio_cum_day1": round(float(r1.ratio_cum), 4),
                             "alarm_daily_day_from_entry": None if ad is None else ad - e + 1,
                             "alarm_cum_day_from_entry": None if ac is None else ac - e + 1})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    both = g.alarm_daily_day_from_entry.notna() & g.alarm_cum_day_from_entry.notna()
    main_res["grid_summary"] = {
        "n": len(g),
        "cum_over_daily_day1_pct_range": [float(g.cum_over_daily_day1_pct.min()), float(g.cum_over_daily_day1_pct.max())],
        "cum_over_daily_day5_pct_range": [float(g.cum_over_daily_day5_pct.min()), float(g.cum_over_daily_day5_pct.max())],
        "day1_pct_range_by_days_at_10pct": {int(k): [float(v.min()), float(v.max())] for k, v in g.groupby("days_at_10pct").cum_over_daily_day1_pct},
        "daily_alarm_n": int(g.alarm_daily_day_from_entry.notna().sum()),
        "daily_alarm_on_day1_n": int((g.alarm_daily_day_from_entry == 1).sum()),
        "cum_alarm_n": int(g.alarm_cum_day_from_entry.notna().sum()),
        "cum_alarm_on_day1_n": int((g.alarm_cum_day_from_entry == 1).sum()),
        "daily_yes_cum_never_n": int((g.alarm_daily_day_from_entry.notna() & g.alarm_cum_day_from_entry.isna()).sum()),
        "both_alarm_n": int(both.sum()),
        "both_alarm_cum_later_n": int((both & (g.alarm_cum_day_from_entry > g.alarm_daily_day_from_entry)).sum()),
        "both_alarm_delay_days_range": [int((g.alarm_cum_day_from_entry - g.alarm_daily_day_from_entry)[both].min()),
                                        int((g.alarm_cum_day_from_entry - g.alarm_daily_day_from_entry)[both].max())],
        "note": "grid は利用者30万人、落ちる件数は起動の数×置いた率（振れなし）",
    }

    pd.DataFrame({"user_id": np.arange(3000), "device": [DEV[i] for i in dev[:3000]],
                  "mean_launches_per_day": np.round(m[:3000], 4), "rollout_draw": np.round(u[:3000], 6)}).to_csv(DATA / "users_head.csv", index=False)
    with open(RES / "a1488_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)

    # 図1
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(te.day, te.new_daily, "-o", color=ORANGE, label="新しい版：その日の率")
    ax.plot(te.day, te.new_cum, "-s", color=BLUE, label="新しい版：配り始めからの累計の率")
    ax.plot(te.day, te.old_daily, "--", color=GRAY, label="古い版：その日の率")
    ax.plot(te.day, te.old_daily * 1.5, ":", color=INK, lw=1, label="古い版の1.5倍")
    for b, lab in zip([0.5, 3.5, 6.5], ["1%の段", "10%の段", "50%の段"]):
        ax.axvline(b, color=LIGHT, lw=1); ax.text(b + 0.1, 0.3, lab, color=GRAY, fontsize=9)
    ax.set_ylim(0, te.new_daily.max() * 1.25)
    ax.set_xlabel("配り始めてからの日"); ax.set_ylabel("起動1万回あたりの落ちる件数（見込み）")
    ax.set_title("端末Fが入る7日目から、累計の率はその日の率より上がりが小さい")
    ax.set_xticks(te.day); ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, "a1488_daily_vs_cum.png", SRC + "。落ちる件数は起動の数×置いた率（振れなし）")

    # 図2
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    days = list(range(entry, last + 1))
    ed = [base[f"day{d}"]["expected"]["excess_daily"] for d in days]; ec = [base[f"day{d}"]["expected"]["excess_cum"] for d in days]
    x = np.arange(len(days)); w = 0.38
    ax.bar(x - w / 2, ed, w, color=ORANGE, label="その日の率の差")
    ax.bar(x + w / 2, ec, w, color=BLUE, label="累計の率の差")
    for i in range(len(days)):
        ax.text(x[i] - w / 2, ed[i], f"{ed[i]:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, ec[i], f"{ec[i]:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{d}日目" for d in days])
    ax.set_ylim(0, max(ed + ec) * 1.3)
    ax.set_ylabel("新しい版−古い版（起動1万回あたり）"); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.set_title("50%の段（端末Fが入ったあと）の、古い版との差")
    save(fig, "a1488_excess_bars.png", SRC + "。落ちる件数は起動の数×置いた率（振れなし）")

    # 図3
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    labels, vals, cols = [], [], []
    pal = {1: LIGHT, 3: BLUE, 7: INK}
    for d10 in (1, 3, 7):
        for _, r in g[g.days_at_10pct == d10].iterrows():
            labels.append(f"+{int(r.bug_per10k)}・F{int(r.F_share_pct)}%"); vals.append(r.cum_over_daily_day1_pct); cols.append(pal[d10])
    xx = np.arange(len(vals))
    ax.bar(xx, vals, color=cols)
    ax.set_xticks(xx); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylim(0, 100); ax.set_ylabel("累計の差÷その日の差（%）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=pal[d10], label=f"10%の段が{d10}日") for d10 in (1, 3, 7)],
              frameon=False, fontsize=8.5, loc="upper right", ncol=3)
    ax.set_title("端末Fが入った日に、累計の率に出た差の割合（27通り）")
    ax.set_xlabel("不具合の大きさ（起動1万回あたり）・端末Fの割合")
    save(fig, "a1488_grid.png", SRC + "。落ちる件数は起動の数×置いた率（振れなし）", y=-0.12)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
