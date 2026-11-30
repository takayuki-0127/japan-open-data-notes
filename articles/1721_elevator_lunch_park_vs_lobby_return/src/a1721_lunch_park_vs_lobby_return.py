"""1721 昼に、用のないかごをその階で待たせるか1階に戻すかで、1階から上る人と上の階から下る人の待ちはそれぞれどれだけ違うのか（エレベーターの待ち）

企画77の共通の場（種1713）：架空の事務所の建物（12階）、エレベーター4台（定員16人、1階分2.0秒、止まると扉6.0秒＋1人1.0秒）、
昼 12:00〜13:00 に、1階から上る300人・1階へ下る330人（2〜12階から30人ずつ）・階どうしの110人×30日。
呼びは上と下のボタン、いちばん早く着けるかご1台を当てる（共通の場の昼の回り方）。
用のないかごを ①その階で扉を閉めて止めて待たせる（既定）か、②1階へ戻す（戻る途中も呼びを当てられる。1階では扉を開けずに止まる）。
待ち（乗れるまで）を、1階から上る人・1階へ下る人・階どうしの人に分けてくらべる。
確かめ：場面の乱数（種1721）で同じ作り方の30日分を200組作り直し、①と②の差の向きがそろうかを数える。
"""
import json
import math
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    run_lunch, gen_lunch, r3, pct, HOUR, TOP, N_CARS)

SEED = 1721
SRC = "出典：架空の建物とエレベーター（作成者が置いた値。共通の場は乱数 seed 1713、作り直しは seed 1721）"
KINDS = [(0, "1階から上る人"), (1, "1階へ下る人"), (2, "階どうしの人")]
N_SETS = 200
# 企画の節に書かれた、作成者の手元の値（くらべるために並べる）
AUTHOR = {"stay": {"all": 12.638, "up": 10.85, "down": 13.97}, "lobby": {"all": 13.620, "up": 10.63, "down": 15.91}}


def q(x, p):
    """小さい順に並べて、累積の割合が初めて p 以上になる値"""
    s = np.sort(np.asarray(x))
    return s[max(int(math.ceil(p * len(s))) - 1, 0)]


def summarize(L, stops, idle, days):
    w, a, k = L["wait"], L["to_arr"], L["kind"]
    out = {"all": {"n": int(len(w)), "wait_mean_s": r3(w.mean() / 10), "wait_mean_raw_s": float(w.mean() / 10),
                   "wait_zero_pct": pct((w == 0).mean()), "wait_ge30_pct": pct((w >= 300).mean()),
                   "wait_p90_s": round(float(q(w, 0.9)) / 10, 1), "to_arr_mean_s": r3(a.mean() / 10)}}
    for kk, name in KINDS:
        m = k == kk
        out[["up", "down", "inter"][kk]] = {"n": int(m.sum()), "wait_mean_s": r3(w[m].mean() / 10),
                                            "wait_mean_raw_s": float(w[m].mean() / 10),
                                            "wait_zero_pct": pct((w[m] == 0).mean()),
                                            "wait_ge30_pct": pct((w[m] >= 300).mean()),
                                            "wait_p90_s": round(float(q(w[m], 0.9)) / 10, 1),
                                            "to_arr_mean_s": r3(a[m].mean() / 10)}
    # 下る人を出る階で2つに分ける（2〜6階・7〜12階）
    for lab, lo, hi in [("down_2_6", 2, 6), ("down_7_12", 7, 12)]:
        m = (k == 1) & (L["org"] >= lo) & (L["org"] <= hi)
        out[lab] = {"n": int(m.sum()), "wait_mean_s": r3(w[m].mean() / 10)}
    out["stops_per_day"] = round(float(stops.mean()), 1)
    tot = idle.sum(axis=0) / (days * HOUR * N_CARS)
    out["idle_share_pct"] = {"floor1": pct(tot[1]), "floor2_12": pct(tot[2:].sum()), "all": pct(tot.sum())}
    out["idle_share_by_floor_pct"] = [pct(v) for v in tot[1:]]
    return out


def one_set(days):
    res = {}
    for pol, pk in [("stay", False), ("lobby", True)]:
        L, s, _ = run_lunch(days, park_lobby=pk)
        w, k = L["wait"], L["kind"]
        res[pol] = {"all": float(w.mean() / 10), "up": float(w[k == 0].mean() / 10),
                    "down": float(w[k == 1].mean() / 10), "inter": float(w[k == 2].mean() / 10),
                    "stops": float(s.mean())}
    return res


def main():
    t0 = time.time()
    F = make_field()
    field_check, _, (L0, s0) = check_field(F)
    days = F["lunch"]

    # ---- 場の1組 ----
    main_res = {}
    recs = {}
    for pol, pk in [("stay", False), ("lobby", True)]:
        L, s, idle = run_lunch(days, park_lobby=pk)
        recs[pol] = L
        main_res[pol] = summarize(L, s, idle, len(days))
    diff = {}
    for key in ["all", "up", "down", "inter"]:
        diff[key] = r3(main_res["lobby"][key]["wait_mean_raw_s"] - main_res["stay"][key]["wait_mean_raw_s"])

    # ---- 確かめ：呼びを当てる見積もりで、動いているかごの残りを0.1秒長く見る（共通の場の値と合わない理由を探る） ----
    lag = {}
    for pol, pk in [("stay", False), ("lobby", True)]:
        L, s, idle = run_lunch(days, park_lobby=pk, eta_lag=1)
        sm = summarize(L, s, idle, len(days))
        lag[pol] = {"all": sm["all"]["wait_mean_s"], "up": sm["up"]["wait_mean_s"], "down": sm["down"]["wait_mean_s"],
                    "inter": sm["inter"]["wait_mean_s"], "wait_ge30_pct": sm["all"]["wait_ge30_pct"],
                    "to_arr_mean_s": sm["all"]["to_arr_mean_s"], "stops_per_day": sm["stops_per_day"]}

    # ---- 200組（場面の乱数 種1721、場の生成器とは別。組は順に作ってから、2つずつ同時に回す） ----
    rng = np.random.default_rng(SEED)
    all_sets = [gen_lunch(rng) for _ in range(N_SETS)]
    with Pool(2) as pool:
        res = pool.map(one_set, all_sets, chunksize=10)
    rows = []
    for i, r in enumerate(res):
        row = {"set": i + 1}
        for pol in ("stay", "lobby"):
            for key in ("all", "up", "down", "inter", "stops"):
                row[f"{pol}_{key}"] = r[pol][key]
        rows.append(row)
    sets = pd.DataFrame(rows)
    sets.round(6).to_csv(RES / "sets200.csv", index=False)
    s_sum = {}
    for key in ("all", "up", "down", "inter"):
        d = sets[f"lobby_{key}"] - sets[f"stay_{key}"]
        s_sum[key] = {"stay_mean": r3(sets[f"stay_{key}"].mean()), "lobby_mean": r3(sets[f"lobby_{key}"].mean()),
                      "diff_mean": r3(d.mean()), "diff_p10": r3(q(d, 0.1)), "diff_p50": r3(q(d, 0.5)),
                      "diff_p90": r3(q(d, 0.9)), "diff_min": r3(d.min()), "diff_max": r3(d.max()),
                      "sets_lobby_longer": int((d > 0).sum()), "sets_lobby_shorter": int((d < 0).sum())}
        s_sum[key]["stay_min"] = r3(sets[f"stay_{key}"].min()); s_sum[key]["stay_max"] = r3(sets[f"stay_{key}"].max())

    # ---- データ：場の1組の人ごとの記録（刻み＝0.1秒） ----
    day = np.concatenate([np.full(len(d[0]), k + 1) for k, d in enumerate(days)])
    L = recs["stay"]
    pd.DataFrame({"day": day, "arrive_tick": L["t"], "from": L["org"], "to": L["dst"], "kind": L["kind"],
                  "wait_stay_tick": recs["stay"]["wait"], "wait_lobby_tick": recs["lobby"]["wait"],
                  "to_arr_stay_tick": recs["stay"]["to_arr"], "to_arr_lobby_tick": recs["lobby"]["to_arr"]}
                 ).to_csv(DATA / "field_lunch_people.csv", index=False)

    out = {"field_check": field_check,
           "author_values_in_brief": AUTHOR,
           "main": main_res, "diff_lobby_minus_stay_s": diff, "eta_lag_0_1s": lag, "sets200": s_sum}
    with open(RES / "a1721_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：人の種類ごとの待ち ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    keys = ["up", "down", "inter", "all"]
    labs = ["1階から上る人\n（300人/日）", "1階へ下る人\n（330人/日）", "階どうしの人\n（110人/日）", "全員\n（740人/日）"]
    w = 0.36
    for j, (pol, lab, c) in enumerate([("stay", "その階で待たせる（既定）", BLUE), ("lobby", "1階に戻す", ORANGE)]):
        vals = [main_res[pol][k]["wait_mean_s"] for k in keys]
        xs = np.arange(4) + (j - 0.5) * w
        ax.bar(xs, vals, width=w, color=c, label=lab)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.3, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs)
    ax.set_ylabel("待ち（乗れるまで）の平均（秒）"); ax.set_ylim(0, 20)
    ax.set_title("1階に戻すと、1階の人は少し早く、下る人は遅くなった（場の30日）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1721_wait_by_kind.png", SRC)

    # ---- 図2：200組の差 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for j, (key, lab, c) in enumerate([("up", "1階から上る人", BLUE), ("down", "1階へ下る人", ORANGE),
                                       ("inter", "階どうしの人", GREEN), ("all", "全員", INK)]):
        d = (sets[f"lobby_{key}"] - sets[f"stay_{key}"]).to_numpy()
        jit = ((np.arange(len(d)) % 7) - 3) * 0.05
        ax.scatter(d, j + jit, s=9, color=c, alpha=0.6)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_yticks(range(4)); ax.set_yticklabels(["1階から上る人", "1階へ下る人", "階どうしの人", "全員"])
    ax.invert_yaxis()
    ax.set_xlabel("1階に戻す − その階で待たせる（待ちの平均、秒）。右なら戻すほうが長い")
    ax.set_title(f"作り直した{N_SETS}組（1組＝30日）ごとの差")
    save(fig, "a1721_sets200_diff.png", SRC)

    # ---- 図3：扉を閉めて止まっていたかごの時間の階ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(1, TOP + 1)
    for j, (pol, lab, c) in enumerate([("stay", "その階で待たせる（既定）", BLUE), ("lobby", "1階に戻す", ORANGE)]):
        v = main_res[pol]["idle_share_by_floor_pct"]
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.38, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f"{f}" for f in x])
    ax.set_xlabel("階"); ax.set_ylabel("止まって待っていた割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("用のないかごが扉を閉めて止まって待っていた階（4台×1時間に占める割合）", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1721_idle_where.png", SRC)
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
