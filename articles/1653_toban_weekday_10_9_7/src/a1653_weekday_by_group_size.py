"""1653 人数が5で割り切れる10人で順に回すと、同じ人が同じ曜日に当たり続けるのか（当番の回り方）

企画72の共通の場：架空の職場の大人の集まりの当番（1営業日に1人、記号 A〜J）。
暦は 52週×月〜金＝260日、休業日10日（第10・20・30・40・50週の月曜、第26週の木・金、第52週の水・木・金）で営業日250日。
休みは1人1営業日あたり4%で、人・日ごとに別々にでたらめ。回し方は「飛ばす」決まり（札の人から順に見て最初に休んでいない人）。
この記事は人数（10人・9人・7人）だけを変え、曜日の散らばりを数える。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1653            # 場面の乱数（記事番号）
FIELD_SEED = 1653      # 共通の場の乱数（企画72の最初の記事番号）
N_DAYS = 260
P_ABS = 0.04
YEARS = 10_000
SIZES = [10, 9, 7]
NAMES = list("ABCDEFGHIJ")
WD = ["月", "火", "水", "木", "金"]
SRC = "出典：架空の職場の当番（企画72の共通の場。作成者が置いた暦・休業日と、休みの乱数 seed 1653）"


# ---------- 共通の場 ----------
def holidays():
    mon = [5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)]
    w26 = [5 * 25 + 4, 5 * 25 + 5]           # 第26週の木・金
    w52 = [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5]  # 第52週の水・木・金
    return sorted(mon + w26 + w52)


HOL = holidays()
OPEN = np.ones(N_DAYS, bool)
OPEN[np.array(HOL) - 1] = False
WEEKDAY = np.arange(N_DAYS) % 5          # 0＝月 … 4＝金（日の番号 d の曜日は (d−1) mod 5）


def example_absent():
    rng = np.random.default_rng(FIELD_SEED)
    return rng.random((N_DAYS, 10)) < P_ABS


def quant(x, p):
    """小さい順に並べて累積の割合が初めて p 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x).ravel())
    k = int(np.ceil(p * len(s))) - 1
    return s[max(k, 0)]


# ---------- 回す ----------
def rotate(absent, open_mask):
    """absent: (Y, 260, n) の休み。「飛ばす」決まりで回す。
    返す：当番の人 (Y, 260)（休業日・当番なしは −1）、曜日ごとの回数 (Y, n, 5)、
    同じ人の前の回と同じ曜日だった回数・2回目以降の回数、同じ曜日が続いたいちばん長い回数 (Y, n)"""
    Y, _, n = absent.shape
    ar = np.arange(Y)
    ptr = np.zeros(Y, int)
    duty = np.full((Y, N_DAYS), -1, int)
    wdc = np.zeros((Y, n, 5), int)
    last = np.full((Y, n), -1, int)
    run = np.zeros((Y, n), int)
    best = np.zeros((Y, n), int)
    same = 0
    later = 0
    nobody = 0
    for d in np.nonzero(open_mask)[0]:
        ab = absent[:, d, :]
        who = np.full(Y, -1, int)
        for k in range(n):
            c = (ptr + k) % n
            ok = (who < 0) & ~ab[ar, c]
            who[ok] = c[ok]
        has = who >= 0
        nobody += int((~has).sum())
        y = ar[has]
        w = who[has]
        wd = WEEKDAY[d]
        duty[y, d] = w
        wdc[y, w, wd] += 1
        prev = last[y, w]
        cont = prev == wd
        later += int((prev >= 0).sum())
        same += int(cont.sum())
        run[y, w] = np.where(cont, run[y, w] + 1, 1)
        best[y, w] = np.maximum(best[y, w], run[y, w])
        last[y, w] = wd
        ptr[has] = (w + 1) % n
    return duty, wdc, same, later, best, nobody


def summarize(wdc, same, later, best):
    tot = wdc.sum(axis=2)
    share = wdc.max(axis=2) / np.maximum(tot, 1)
    zero_wd = (wdc == 0).sum(axis=2)
    return {
        "max_weekday_share_mean": float(share.mean()),
        "max_weekday_share_q10": float(quant(share, 0.1)),
        "max_weekday_share_q50": float(quant(share, 0.5)),
        "max_weekday_share_q90": float(quant(share, 0.9)),
        "share_person_years_max_ge_50pct": float((share >= 0.5).mean()),
        "same_weekday_as_prev_turn_share": same / later if later else float("nan"),
        "longest_same_weekday_run_mean": float(best.mean()),
        "longest_same_weekday_run_q90": int(quant(best, 0.9)),
        "longest_same_weekday_run_max": int(best.max()),
        "zero_weekday_count_mean": float(zero_wd.mean()),
    }


def main():
    t0 = time.time()
    ex = example_absent()
    main_res = {
        "field_check": {
            "holidays_day_numbers": HOL,
            "open_days": int(OPEN.sum()),
            "example_absent_total_260x10": int(ex.sum()),
            "example_absent_open_AtoI": int(ex[OPEN][:, :9].sum()),
            "expected_total_260x10": 132,
            "expected_open_AtoI": 118,
            "open_mondays": int((OPEN & (WEEKDAY == 0)).sum()),
            "open_by_weekday": [int((OPEN & (WEEKDAY == k)).sum()) for k in range(5)],
        }
    }

    # 休みのない年（決まりどおり）と、例の1年（共通の場の休み）
    rows = []
    timeline = {}
    for n in SIZES:
        for label, absn in [("休みなし", np.zeros((1, N_DAYS, n), bool)), ("例の1年", ex[None, :, :n])]:
            duty, wdc, same, later, best, nobody = rotate(absn, OPEN)
            for i in range(n):
                tot = int(wdc[0, i].sum())
                rows.append({"people": n, "year": label, "person": NAMES[i],
                             **{f"wd_{WD[k]}": int(wdc[0, i, k]) for k in range(5)},
                             "total": tot, "max_weekday_share": wdc[0, i].max() / tot,
                             "longest_same_weekday_run": int(best[0, i])})
            if label == "例の1年":
                pd.DataFrame({"day": np.arange(1, N_DAYS + 1), "weekday": [WD[k] for k in WEEKDAY],
                              "open": OPEN.astype(int),
                              "duty": [NAMES[x] if x >= 0 else "" for x in duty[0]]}).to_csv(
                    DATA / f"example_duty_{n}people.csv", index=False)
                timeline[n] = duty[0]
            main_res.setdefault("deterministic", {}).setdefault(str(n), {})[label] = summarize(wdc, same, later, best)
    ex_df = pd.DataFrame(rows)
    ex_df.to_csv(RES / "weekday_counts_example.csv", index=False)

    # 例の1年の休みの表
    df_abs = pd.DataFrame(ex.astype(int), columns=NAMES)
    df_abs.insert(0, "open", OPEN.astype(int))
    df_abs.insert(0, "weekday", [WD[k] for k in WEEKDAY])
    df_abs.insert(0, "day", np.arange(1, N_DAYS + 1))
    df_abs.to_csv(DATA / "example_year_absent.csv", index=False)

    # 10,000年のくり返し（人数ごとに種 1653 から引き直す。休みの割合は同じ乱数をしきい値だけ変える）
    sim_rows = []
    for n in SIZES:
        U = np.random.default_rng(SEED).random((YEARS, N_DAYS, n))
        for hol_label, om in [("休業日あり", OPEN), ("休業日なし", np.ones(N_DAYS, bool))]:
            for p in [0.0, 0.02, 0.04, 0.08]:
                if p == 0.0:
                    absn = np.zeros((1, N_DAYS, n), bool)
                else:
                    absn = U < p
                duty, wdc, same, later, best, nobody = rotate(absn, om)
                s = summarize(wdc, same, later, best)
                if n == 10 and hol_label == "休業日あり" and p == P_ABS:
                    # 10人の1年目は例の1年と同じ休み（種が同じ）。年ごとの「いちばん多い曜日の割合」の人の平均で、例の1年の位置を数える
                    ysh = (wdc.max(axis=2) / np.maximum(wdc.sum(axis=2), 1)).mean(axis=1)
                    main_res["example_year_position_10"] = {
                        "year1_mean_max_weekday_share": float(ysh[0]),
                        "share_years_ge_year1": float((ysh >= ysh[0]).mean()),
                        "year_mean_max_weekday_share_q50": float(quant(ysh, 0.5)),
                        "year_mean_max_weekday_share_q90": float(quant(ysh, 0.9)),
                    }
                sim_rows.append({"people": n, "calendar": hol_label, "p_absent": p,
                                 "years": int(absn.shape[0]), "days_without_duty": nobody, **s})
    sim = pd.DataFrame(sim_rows)
    sim.to_csv(RES / "sim_summary.csv", index=False)
    base = sim[(sim.calendar == "休業日あり") & (sim.p_absent == P_ABS)].set_index("people")
    main_res["sim_base_4pct"] = {str(n): base.loc[n].drop(["calendar"]).to_dict() for n in SIZES}
    main_res["years"] = YEARS
    main_res["uniform_share"] = 0.2

    # ---------- 図1：例の1年の曜日ごとの回数 ----------
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), gridspec_kw={"width_ratios": [10, 9, 7]})
    for ax, n in zip(axes, SIZES):
        m = ex_df[(ex_df.people == n) & (ex_df.year == "例の1年")][[f"wd_{w}" for w in WD]].to_numpy().T
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=28, aspect="auto")
        for i in range(5):
            for j in range(n):
                ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] > 16 else INK)
        ax.set_xticks(range(n))
        ax.set_xticklabels(NAMES[:n])
        ax.set_yticks(range(5))
        ax.set_yticklabels(WD)
        ax.set_title(f"{n}人で回す")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("例の1年（休み4%・休業日あり）：人ごとの曜日ごとの当番の回数", y=1.0)
    save(fig, "a1653_example_heatmap.png", SRC)

    # ---------- 図2：前の回と同じ曜日だった割合（人数×休みの割合） ----------
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ps = [0.0, 0.02, 0.04, 0.08]
    x = np.arange(len(ps))
    wbar = 0.26
    cols = {10: BLUE, 9: ORANGE, 7: GREEN}
    for k, n in enumerate(SIZES):
        v = [sim[(sim.people == n) & (sim.calendar == "休業日あり") & (sim.p_absent == p)]
             .same_weekday_as_prev_turn_share.iloc[0] * 100 for p in ps]
        ax.bar(x + (k - 1) * wbar, v, wbar, color=cols[n], label=f"{n}人")
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 1) * wbar, vi + 1.2, f"{vi:.2f}", ha="center", fontsize=8)
    ax.axhline(20, color=GRAY, ls="--", lw=1, label="曜日がでたらめなら20%")
    ax.set_xticks(x)
    ax.set_xticklabels(["休みなし", "休み2%", "休み4%", "休み8%"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("同じ人の前の回と同じ曜日だった割合（%）")
    ax.set_title("前の回と同じ曜日に当たった割合（休業日あり、10,000年）")
    ax.legend(frameon=False)
    save(fig, "a1653_same_weekday.png", SRC)

    # ---------- 図3：例の1年で A が当たった曜日の並び ----------
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.6), sharex=True)
    for ax, n in zip(axes, SIZES):
        dd = np.nonzero(timeline[n] == 0)[0]
        ax.scatter(dd + 1, WEEKDAY[dd], s=18, color=cols[n])
        for h in HOL:
            ax.axvline(h, color=LIGHT, lw=0.8, zorder=0)
        ax.set_yticks(range(5))
        ax.set_yticklabels(WD)
        ax.set_ylim(4.6, -0.6)
        ax.set_title(f"{n}人：A が当たった日（{len(dd)}回）", fontsize=11, loc="left")
    axes[-1].set_xlabel("日の番号（1〜260、薄い縦線は休業日）")
    axes[-1].set_xlim(0, 261)
    fig.suptitle("例の1年で A が当たった曜日", y=1.0)
    fig.tight_layout()
    save(fig, "a1653_timeline_A.png", SRC)

    with open(RES / "a1653_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1, default=float)
    print(f"{time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
