"""1532 「1人が1時間に受けられる客の数」を空いた時間帯の記録から出すと、手が空いた時間が入ってどれだけ少なく出て、要る人数をどれだけ多く見込むのか？（架空のデータ）

架空の催しの案内の持ち場（9時〜21時の12の時間帯）。時間帯ごとの1時間あたりの客の数、1人の客を受ける時間を作成者が置き、
乱数で400日分の客を作る。記録した日は、平均の待ち3分以内になる人数（朝から順に決めたもの）を置いた。
記録の「1人1時間あたり受けた客の数」＝その時間帯に受けた客の数÷置いた人数。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from shiftsim import make_days, run_day, slot_of, greedy

SEED = 1532
SRC = "出典：架空の催しの案内の持ち場（作成者が置いた客の来方・受ける時間からの乱数、seed 1532）"
RATES = np.array([12, 25, 45, 70, 90, 65, 35, 50, 80, 60, 30, 15], dtype=float)
LABEL = [f"{9 + h}時" for h in range(12)]
N_DAYS, SVC_MEAN, SVC_SD = 400, 3.0, 2.0
OK = lambda w: w.mean() <= 3.0


def by_div(rates, r):
    """客の数÷1人が受けられる数を切り上げ（少なくとも1人）"""
    return np.maximum(1, np.ceil(rates / r - 1e-9)).astype(int)


def study(rates, svc_mean, svc_sd, n_days, seed, extra=0):
    rng = np.random.default_rng(seed)
    a, s, o = make_days(rng, rates, n_days, svc_mean, svc_sd)
    sl = slot_of(o); R = n_days
    need = greedy(a, s, o, OK)
    rec_staff = need + extra
    served = np.array([(sl == h).sum() / R for h in range(12)])
    busy = np.array([s[sl == h].sum() / R / 60 for h in range(12)]) / rec_staff
    per = served / rec_staff
    return a, s, o, sl, need, rec_staff, served, per, busy


def main():
    a, s, o, sl, need, rec_staff, served, per, busy = study(RATES, SVC_MEAN, SVC_SD, N_DAYS, SEED)
    cap = 60 / SVC_MEAN
    tab = pd.DataFrame({"slot": LABEL, "customers_per_hour_set": RATES, "served_per_day": np.round(served, 2),
                        "staff_on_record_day": rec_staff, "per_person_per_hour": np.round(per, 2),
                        "busy_share_pct": np.round(busy * 100, 2), "busy_share_x_capacity": np.round(busy * cap, 2)})
    tab.to_csv(RES / "by_slot.csv", index=False)

    d0 = slice(o[0, 0], o[0, -1])
    wN, _ = run_day(a, s, o, need)
    pd.DataFrame({"slot": sl[d0] + 9, "arrive_min": np.round(a[d0], 3), "service_min": np.round(s[d0], 3),
                  "wait_min": np.round(wN[d0], 3)}).to_csv(DATA / "customers_day1.csv", index=False)

    # 見込み方ごとの人数
    day_rate = served.sum() / rec_staff.sum()
    quiet = int(np.argmin(busy))
    ways = [("記録：いちばん手が空いた時間帯（%s）" % LABEL[quiet], per[quiet]),
            ("記録：客がいちばん少ない時間帯（%s）" % LABEL[int(np.argmin(RATES))], per[int(np.argmin(RATES))]),
            ("記録：1日の合計（受けた客÷人・時間）", day_rate),
            ("記録：いちばん混む時間帯（%s）" % LABEL[int(np.argmax(RATES))], per[int(np.argmax(RATES))]),
            ("受ける時間から（60分÷平均%g分）" % SVC_MEAN, cap)]
    rows = []
    for name, r in ways:
        p = by_div(RATES, r)
        w, _ = run_day(a, s, o, p)
        mw = [float(np.mean(w[sl == h])) for h in range(12)]
        rows.append({"way": name, "per_person_per_hour": round(float(r), 2), "staff_hours": int(p.sum()),
                     "peak_staff": int(p.max()), "vs_need_staff_hours": int(p.sum() - need.sum()),
                     "slots_more": int((p > need).sum()), "slots_less": int((p < need).sum()),
                     "max_slot_mean_wait": round(max(mw), 3), "slot_of_max_wait": LABEL[int(np.argmax(mw))], "mean_wait_all": round(float(w.mean()), 3),
                     "plan": " ".join(map(str, p))})
    rows.append({"way": "平均の待ち3分以内になる人数（記録した日の人数）", "per_person_per_hour": None,
                 "staff_hours": int(need.sum()), "peak_staff": int(need.max()), "vs_need_staff_hours": 0,
                 "slots_more": 0, "slots_less": 0, "max_slot_mean_wait": round(max(float(np.mean(wN[sl == h])) for h in range(12)), 3),
                 "slot_of_max_wait": LABEL[int(np.argmax([float(np.mean(wN[sl == h])) for h in range(12)]))],
                 "mean_wait_all": round(float(wN.mean()), 3), "plan": " ".join(map(str, need))})
    ways_df = pd.DataFrame(rows)
    ways_df.to_csv(RES / "ways.csv", index=False)

    # 12の時間帯それぞれの記録を使ったとき
    each = []
    for h in range(12):
        p = by_div(RATES, per[h])
        each.append({"record_slot": LABEL[h], "per_person_per_hour": float(np.round(per, 2)[h]), "busy_share_pct": round(float(busy[h] * 100), 2),
                     "staff_hours": int(p.sum()), "vs_need_staff_hours": int(p.sum() - need.sum()),
                     "vs_need_pct": round(float((p.sum() / need.sum() - 1) * 100), 2), "peak_staff": int(p.max())})
    each_df = pd.DataFrame(each)
    each_df.to_csv(RES / "each_slot_record.csv", index=False)

    # 確かめ：受ける時間の平均×記録した日の人数（要る人数どおり／1人ずつ多め）。仕事の量は同じにそろえる
    rrows = []
    for k, m in enumerate([2.0, 3.0, 4.0]):
        for extra in [0, 1]:
            _, _, _, _, nd, rs, sv, pr, bz = study(RATES * SVC_MEAN / m, m, m * SVC_SD / SVC_MEAN, 200, SEED * 10 + k * 2 + extra, extra)
            q = int(np.argmin(bz))
            pq = by_div(RATES * SVC_MEAN / m, pr[q]); pdy = by_div(RATES * SVC_MEAN / m, sv.sum() / rs.sum())
            rrows.append({"service_mean_min": m, "record_staff": "要る人数どおり" if extra == 0 else "各時間帯1人多め",
                          "capacity_per_hour": round(60 / m, 3), "quiet_slot": LABEL[q], "quiet_per_person": round(float(pr[q]), 2),
                          "quiet_busy_share_pct": round(float(bz[q] * 100), 2), "day_per_person": round(float(sv.sum() / rs.sum()), 2),
                          "need_staff_hours": int(nd.sum()), "quiet_staff_hours": int(pq.sum()), "day_staff_hours": int(pdy.sum()),
                          "quiet_over_pct": round(float((pq.sum() / nd.sum() - 1) * 100), 2),
                          "day_over_pct": round(float((pdy.sum() / nd.sum() - 1) * 100), 2)})
    robust = pd.DataFrame(rrows)
    robust.to_csv(RES / "robust.csv", index=False)

    out = {"setup": {"customers_per_hour": RATES.tolist(), "service_mean_min": SVC_MEAN, "service_sd_min": SVC_SD,
                     "days": N_DAYS, "customers": int(len(a)), "capacity_per_person_hour": cap,
                     "record_day_staff": need.tolist(), "target": "その時間帯に来た客の平均の待ち3分以内"},
           "base": {"need_staff_hours": int(need.sum()), "quiet_slot": LABEL[quiet],
                    "quiet_per_person": round(float(per[quiet]), 2), "quiet_busy_share_pct": round(float(busy[quiet] * 100), 2),
                    "day_per_person": round(float(day_rate), 2), "busy_day_pct": round(float(s.sum() / N_DAYS / 60 / need.sum() * 100), 2),
                    "max_per_person": round(float(per.max()), 2), "min_per_person": round(float(per.min()), 2),
                    "per_vs_busyxcap_max_abs_diff": round(float(np.abs(per - busy * cap).max()), 3)},
           "ways": ways_df.to_dict("records"),
           "each_slot_summary": {"vs_need_pct_min": float(each_df.vs_need_pct.min()), "vs_need_pct_max": float(each_df.vs_need_pct.max())},
           "robust_summary": {"quiet_over_pct_min": float(robust.quiet_over_pct.min()), "quiet_over_pct_max": float(robust.quiet_over_pct.max()),
                              "day_over_pct_min": float(robust.day_over_pct.min()), "day_over_pct_max": float(robust.day_over_pct.max())}}
    json.dump(out, open(RES / "a1532_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    x = np.arange(12)
    # 図1：時間帯ごとの記録の1人1時間あたり
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(x, per, color=[ORANGE if h == quiet else BLUE for h in x])
    for h in x:
        ax.text(h, per[h] + 0.4, f"{float(np.round(per, 2)[h]):.2f}", ha="center", fontsize=8)
    ax.axhline(cap, color=INK, lw=1, ls="--"); ax.text(11.5, cap + 0.4, f"休みなく受け続けたとき {cap:g}人", ha="right", fontsize=9)
    ax.set_xticks(x, LABEL, fontsize=9); ax.set_ylim(0, cap + 4)
    ax.set_ylabel("記録の1人1時間あたり受けた客（人）")
    ax.set_title("記録の「1人1時間あたり」は、空いた時間帯ほど少なく出た")
    save(fig, "a1532_per_person.png", SRC)

    # 図2：見込み方ごとの1日の人・時間
    lab = [f"記録：手が\n空いた{LABEL[quiet]}", f"記録：客の\n少ない{LABEL[int(np.argmin(RATES))]}", "記録：\n1日の合計",
           f"記録：混む\n{LABEL[int(np.argmax(RATES))]}", "受ける時間\nから", "待ち3分以内\nになる人数"]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    v = ways_df.staff_hours.values
    ax.bar(np.arange(len(v)), v, color=[ORANGE, ORANGE, LIGHT, LIGHT, GRAY, BLUE])
    for i, val in enumerate(v):
        ax.text(i, val + 0.8, f"{val}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(v)), lab, fontsize=8)
    ax.set_ylabel("1日に置く人・時間"); ax.set_ylim(0, v.max() + 8)
    ax.set_title(f"空いた時間帯の記録で割ると、要る{need.sum()}人・時間より多く見込んだ")
    save(fig, "a1532_ways.png", SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    lab3 = [f"{r.service_mean_min:g}分・{'人数どおり' if r.record_staff == '要る人数どおり' else '1人多め'}" for r in robust.itertuples()]
    xx = np.arange(len(robust))
    ax.bar(xx - 0.2, robust.quiet_over_pct, 0.4, color=ORANGE, label="いちばん手が空いた時間帯の記録から")
    ax.bar(xx + 0.2, robust.day_over_pct, 0.4, color=LIGHT, label="1日の合計の記録から")
    for i, (p1, p2) in enumerate(zip(robust.quiet_over_pct, robust.day_over_pct)):
        ax.text(i - 0.2, p1 + 2, f"{p1:.2f}", ha="center", fontsize=7); ax.text(i + 0.2, max(p2, 0) + 2, f"{p2:.2f}", ha="center", fontsize=7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx, lab3, fontsize=8); ax.set_xlabel("1人の客を受ける時間の平均・記録した日の人数")
    ax.set_ylabel("要る人・時間より多く見込んだ割合（%）")
    lo = min(0, robust.day_over_pct.min(), robust.quiet_over_pct.min())
    ax.set_ylim(lo - (5 if lo < 0 else 0), robust.quiet_over_pct.max() + 15)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("6通りのどれでも、空いた時間帯の記録から割ると多く見込んだ")
    save(fig, "a1532_robust.png", SRC, y=-0.08)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(tab.to_string()); print(ways_df.to_string()); print(each_df.to_string()); print(robust.to_string())


if __name__ == "__main__":
    main()
