"""1495 利用者が増えるほどサーバが混んで起きる不具合は、1%・10%の段ではどれだけ見えず、何%の段で初めて現れるのか？（架空のデータ）

作成者が置いた架空の社内の連絡のアプリ。利用者4万人、1人1日6回起動（平日の1日の起動24万回）。
・1分ごとの起動の数は、1日の形（朝9時・昼13時の山、8〜19時は多く夜は少ない）×日ごとの揺れ（標準偏差8%）を平均とする数の乱数
・起動1回でサーバへの問い合わせを、古い版は10回、新しい版は10×k回送る（基本 k＝2：新しい版で同期を足したと置く）
・サーバが1分にさばける問い合わせの数 C は、古い版だけのときの「いちばん混む1分の平均」の何割を使うか（ρ0、基本0.7）で決める
・1分の問い合わせが C を超えると、超えた分の割合 f＝1−C÷（その1分の問い合わせ）がさばけずに時間切れになる
・時間切れの問い合わせ1回につき2%でアプリが落ちる。起動1回の、混みで落ちる確からしさ＝1−(1−0.02f)^(問い合わせの回数)
・混みと関係なく落ちる分は、古い版・新しい版とも起動1万回あたり5件（新しい版そのものは悪くないと置く）
・新しい版を配る段：1%→10%→50%→全員を3日ずつ（12日）。どの起動が新しい版かは、配った割合でのでたらめ
数える値：段ごとの、新しい版と古い版の起動1万回あたりの落ちる件数、古い版に対する倍率、混んだ（C を超えた）分の数
         配る割合を1〜100%の13通りにして各40日（日ごとの揺れは同じ40日）流し、新しい版の起動1万回あたりで
         混みで足される件数の見込み（乱数の振れを除いた値）が2.5件（混みのないときの半分。合わせて7.5件）以上になる
         いちばん小さい割合（「初めて現れる割合」）。式の見込み：いちばん混む1分の平均が C に届く割合 (1÷ρ0−1)÷(k−1)
確かめ：ρ0 0.5・0.6・0.7・0.8 × k 1.5・2・3
seed 1495
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1495
SRC = "架空の社内の連絡のアプリ（作成者が置いた起動の数・サーバのさばける数・落ちる確からしさからの乱数、seed 1495）"
USERS = 40_000
PER_USER = 6
REQ = 10
Q = 0.02
BASE = 5 / 10_000
DAY_SD = 0.08
STAGES = [(0.01, 3), (0.10, 3), (0.50, 3), (1.00, 3)]
SHARES = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
SWEEP_DAYS = 40
ADD_LINE = 2.5   # 混みで足される件数（起動1万回あたり、見込み）がこれ以上で「現れた」とする
RHOS = [0.5, 0.6, 0.7, 0.8]
KS = [1.5, 2.0, 3.0]
LINE = 1.5


def r(x, d=3):
    return round(float(x), d) + 0.0


def day_shape():
    h = (np.arange(1440) + 0.5) / 60
    s = 0.05 + np.exp(-((h - 9) / 0.7) ** 2) + 0.7 * np.exp(-((h - 13) / 0.8) ** 2) + 0.35 * ((h > 8) & (h < 19))
    return s / s.sum()


SHAPE = day_shape()
MEAN_MIN = USERS * PER_USER * SHAPE          # 1分の起動の平均（揺れなし）


def capacity(rho0):
    return MEAN_MIN.max() * REQ / rho0


def simulate(rng, shares_by_day, rho0, k, mults=None):
    """日ごとの配る割合の列を受け取り、1分ごとの数を返す。mults を渡すと日ごとの揺れをそれに固定する"""
    C = capacity(rho0)
    out = []
    for d, s in enumerate(shares_by_day):
        mult = mults[d] if mults is not None else max(0.0, 1 + DAY_SD * rng.standard_normal())
        lam = MEAN_MIN * mult
        launches = rng.poisson(lam)
        new = rng.binomial(launches, s)
        old = launches - new
        reqs = old * REQ + new * REQ * k
        f = np.where(reqs > C, 1 - C / np.maximum(reqs, 1), 0.0)
        p_old = 1 - (1 - BASE) * (1 - Q * f) ** REQ
        p_new = 1 - (1 - BASE) * (1 - Q * f) ** (REQ * k)
        c_old = rng.binomial(old, p_old)
        c_new = rng.binomial(new, p_new)
        out.append(pd.DataFrame({"day": d + 1, "minute": np.arange(1440), "share": s, "launch_old": old, "launch_new": new,
                                 "requests": reqs, "over": (reqs > C).astype(int), "timeout_share": np.round(f, 5),
                                 "crash_old": c_old, "crash_new": c_new,
                                 "load_added_new_expected": np.round(np.maximum(new * (p_new - BASE), 0.0), 5) + 0.0}))
    return pd.concat(out, ignore_index=True)


def summarize(df):
    lo, ln = df["launch_old"].sum(), df["launch_new"].sum()
    co, cn = df["crash_old"].sum(), df["crash_new"].sum()
    return {"launch_new": int(ln), "crash_new": int(cn), "launch_old": int(lo), "crash_old": int(co),
            "new_per10k": r(cn / ln * 1e4, 3) if ln else None, "old_per10k": r(co / lo * 1e4, 3) if lo else None,
            "over_minutes_per_day": r(df["over"].sum() / df["day"].nunique(), 2),
            "load_added_new_per10k_expected": r(df["load_added_new_expected"].sum() / ln * 1e4, 3) if ln else None}


def main():
    rng = np.random.default_rng(SEED)

    # ① 基本の段の流れ（ρ0 0.7、k 2）
    days = sum([[s] * n for s, n in STAGES], [])
    run = simulate(rng, days, 0.7, 2.0)
    run.to_csv(DATA / "minutes_stage_run.csv", index=False)
    srows = []
    for s, _ in STAGES:
        sm = summarize(run[run["share"] == s])
        sm["stage_pct"] = r(s * 100, 0)
        sm["ratio_new_over_old"] = r(sm["new_per10k"] / sm["old_per10k"], 3) if sm["old_per10k"] else None
        sm["over_line"] = bool(sm["new_per10k"] > BASE * 1e4 * LINE)
        srows.append(sm)
    sd = pd.DataFrame(srows)[["stage_pct", "launch_new", "crash_new", "new_per10k", "launch_old", "crash_old", "old_per10k",
                              "ratio_new_over_old", "over_minutes_per_day", "over_line"]]
    sd.to_csv(RES / "stages_base.csv", index=False)

    # 段の中の日ごと
    drows = []
    for d, g in run.groupby("day"):
        sm = summarize(g); sm["day"] = int(d); sm["stage_pct"] = r(g["share"].iloc[0] * 100, 0)
        drows.append(sm)
    dd = pd.DataFrame(drows)[["day", "stage_pct", "launch_new", "crash_new", "new_per10k", "crash_old", "old_per10k", "over_minutes_per_day"]]
    dd.to_csv(RES / "days_base.csv", index=False)

    # ② 配る割合ごとの率と、初めて現れる割合（ρ0×k の12通り、各20日）
    wrows, trows = [], []
    mults = np.maximum(0.0, 1 + DAY_SD * rng.standard_normal(SWEEP_DAYS))   # 日ごとの揺れはどの置き方でも同じ40日を使う
    for rho0 in RHOS:
        for k in KS:
            first = None
            for s in SHARES:
                g = simulate(rng, [s] * SWEEP_DAYS, rho0, k, mults)
                sm = summarize(g)
                per_day = g.groupby("day")[["launch_new", "crash_new"]].sum()
                day_rate = per_day["crash_new"] / per_day["launch_new"] * 1e4
                wrows.append({"rho0": rho0, "k": k, "share_pct": r(s * 100, 0), "new_per10k": sm["new_per10k"],
                              "old_per10k": sm["old_per10k"], "ratio_new_over_old": r(sm["new_per10k"] / sm["old_per10k"], 3) if sm["old_per10k"] else None,
                              "days_over_line_pct": r((day_rate > BASE * 1e4 * LINE).mean() * 100, 1),
                              "over_minutes_per_day": sm["over_minutes_per_day"],
                              "crash_new_per_day": r(sm["crash_new"] / SWEEP_DAYS, 2),
                              "load_added_new_per10k_expected": sm["load_added_new_per10k_expected"]})
                if first is None and sm["load_added_new_per10k_expected"] >= ADD_LINE:
                    first = s
            formula = (1 / rho0 - 1) / (k - 1)
            trows.append({"rho0": rho0, "k": k, "first_share_pct": r(first * 100, 0) if first else None,
                          "formula_peak_full_pct": r(formula * 100, 1)})
    wd = pd.DataFrame(wrows); wd.to_csv(RES / "sweep_share.csv", index=False)
    td = pd.DataFrame(trows); td.to_csv(RES / "first_share.csv", index=False)

    base_sweep = wd[(wd.rho0 == 0.7) & (wd.k == 2.0)]
    main_json = {
        "setting": {"users": USERS, "launch_per_user_day": PER_USER, "requests_old": REQ, "k_base": 2.0, "rho0_base": 0.7,
                    "crash_per_timeout": Q, "base_crash_per10k": 5, "line_per10k": BASE * 1e4 * LINE,
                    "stages": [[s, n] for s, n in STAGES], "sweep_days": SWEEP_DAYS,
                    "peak_minute_launch_mean": r(MEAN_MIN.max(), 2), "capacity_requests_per_min_base": r(capacity(0.7), 1)},
        "stages_base": sd.to_dict(orient="records"),
        "base_sweep_new_per10k": dict(zip(base_sweep["share_pct"].astype(int).astype(str), base_sweep["new_per10k"])),
        "base_sweep_load_added_per10k_expected": dict(zip(base_sweep["share_pct"].astype(int).astype(str), base_sweep["load_added_new_per10k_expected"])),
        "base_first_share_pct": td[(td.rho0 == 0.7) & (td.k == 2.0)]["first_share_pct"].iloc[0],
        "first_share_range_pct": [r(td["first_share_pct"].min(), 0), r(td["first_share_pct"].max(), 0)],
        "first_share_never_count": int(td["first_share_pct"].isna().sum()),
        "first_minus_formula_pt_range": [r((td["first_share_pct"] - td["formula_peak_full_pct"]).min(), 1),
                                         r((td["first_share_pct"] - td["formula_peak_full_pct"]).max(), 1)],
        "share_1_10_max_load_added_per10k_over_grid": r(wd[wd.share_pct <= 10]["load_added_new_per10k_expected"].max(), 3),
        "share_1_max_load_added_per10k_over_grid": r(wd[wd.share_pct == 1]["load_added_new_per10k_expected"].max(), 3),
    }
    (RES / "a1495_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 図1：段ごとの新しい版・古い版の率
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(len(sd)); w = 0.36
    ax.bar(x - w / 2, sd["new_per10k"], w, color=ORANGE, label="新しい版")
    ax.bar(x + w / 2, sd["old_per10k"].fillna(0), w, color=BLUE, label="古い版")
    TOP = 30
    for i, row in sd.iterrows():
        v = row["new_per10k"]
        if v > TOP:
            ax.text(i + 0.02, TOP * 0.9, f"{v:.3f}\n（{TOP}より上は\n切った）", ha="left", va="top", fontsize=8.5)
        else:
            ax.text(i - w / 2, v + 0.4, f"{v:.3f}", ha="center", fontsize=8.5)
        if pd.notna(row["old_per10k"]):
            ax.text(i + w / 2, row["old_per10k"] + 0.4, f"{row['old_per10k']:.3f}", ha="center", fontsize=8.5)
    ax.axhline(BASE * 1e4 * LINE, color=INK, lw=0.8, ls="--", label="混みのないときの1.5倍（7.5件）")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v)}%の段（3日）" if v < 100 else "全員（3日）" for v in sd["stage_pct"]])
    ax.set_ylim(0, TOP)
    ax.set_ylabel("起動1万回あたりの落ちる件数")
    ax.set_title("混みで起きる落ちは、1%・10%の段では見えない（基本の置き方）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1495_stages.png", SRC + "\nいちばん混む1分に古い版だけでサーバの7割を使い、新しい版は1起動で2倍問い合わせると置いた。全員の段には古い版がない")

    # 図2：配る割合ごとの新しい版の率（ρ0 ごと、k＝2）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for rho0, col in zip(RHOS, (GREEN, BLUE, ORANGE, INK)):
        g = wd[(wd.rho0 == rho0) & (wd.k == 2.0)]
        ax.plot(g["share_pct"], g["load_added_new_per10k_expected"], marker="o", ms=4, color=col, label=f"古い版だけで{int(rho0*100)}%使う")
    ax.axhline(ADD_LINE, color=GRAY, lw=0.8, ls="--")
    ax.text(1, ADD_LINE + 0.8, "2.5件", fontsize=8.5, color=GRAY)
    ax.set_xlabel("新しい版を配った割合（%）"); ax.set_ylabel("混みで足される件数（起動1万回あたり、見込み）", fontsize=10)
    ax.set_ylim(0, 60); ax.set_xlim(0, 101)
    ax.set_title("配る割合ごとの、新しい版で混みのために足される落ちる件数")
    ax.legend(frameon=False, fontsize=8.5, title="いちばん混む1分", title_fontsize=8.5)
    save(fig, "a1495_sweep.png", SRC + "\n各40日。新しい版は1起動で2倍問い合わせる（k＝2）。60件より上は切った")

    # 図3：初めて現れる割合と式の見込み
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(len(RHOS)); w = 0.26
    for j, (k, col) in enumerate(zip(KS, (BLUE, ORANGE, GREEN))):
        g = td[td.k == k].set_index("rho0").loc[RHOS]
        v = g["first_share_pct"].fillna(0).values
        ax.bar(x + (j - 1) * w, v, w, color=col, label=f"新しい版の問い合わせ {k:g}倍")
        for i, (vv, ff) in enumerate(zip(g["first_share_pct"], g["formula_peak_full_pct"])):
            if pd.notna(vv):
                ax.text(i + (j - 1) * w, vv / 2, f"{vv:.0f}%", ha="center", va="center", fontsize=8, color="white")
            else:
                ax.text(i + (j - 1) * w, 2, "出ない", ha="center", fontsize=8)
            ax.plot([i + (j - 1.4) * w, i + (j - 0.6) * w], [min(ff, 100)] * 2, color=INK, lw=1.4)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v*100)}%" for v in RHOS])
    ax.set_ylim(0, 115)
    ax.set_xlabel("古い版だけのとき、いちばん混む1分にサーバの何%を使うか")
    ax.set_ylabel("初めて現れた配る割合（%）")
    ax.set_title("混みで足される件数が初めて2.5件以上になる配る割合")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    save(fig, "a1495_first_share.png", SRC + "\n棒は13通りの配る割合（各40日）で、混みで足される件数の見込みが初めて起動1万回あたり2.5件以上になった割合。\n黒い横線は、いちばん混む1分の平均がさばける数に届く割合（式の見込み、100%で切った）")


if __name__ == "__main__":
    main()
