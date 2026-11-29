"""1531 混んだ時間帯に並ばずに帰った客が記録に残らないと、記録の客数から決めた人数は、混む時間帯ほどどれだけ足りなくなるのか？（架空のデータ）

架空の店のレジ（9時〜21時の12の時間帯）。時間帯ごとに本当に来る客の数、1人の客を受ける時間、
並んでいる人数を見て帰る決まりを作成者が置き、乱数で300日分の客を作る。
記録した期間は1日じゅう同じ人数を置き、記録に残るのは会計した客だけとする。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from shiftsim import make_days, run_day, slot_of, greedy

SEED = 1531
SRC = "出典：架空の店のレジ（作成者が置いた客の来方・受ける時間・帰る決まりからの乱数、seed 1531）"
RATES = np.array([40, 60, 90, 120, 140, 100, 70, 80, 110, 130, 90, 50], dtype=float)
LABEL = [f"{9 + h}時" for h in range(12)]
N_DAYS, SVC_MEAN, SVC_SD = 300, 2.5, 1.5
Q0, BALK_Q, REC_STAFF = 3, 10.0, 4
PLAN_DAYS = 600


def pseed(bq, st, k=0):
    return SEED * 1000 + int(bq) * 100 + st * 10 + k
OK = lambda w: w.mean() <= 3.0


def recorded(left, sl, R, H=12):
    return np.array([(left[sl == h] == 0).sum() / R for h in range(H)])


def plan_from(rates, seed):
    """1時間あたりの客の数 rates で、でたらめな間隔で来ると見て、平均の待ち3分以内になる人数を決める（帰る客はいないと見る）"""
    r = np.random.default_rng(seed)
    a, s, o = make_days(r, rates, PLAN_DAYS, SVC_MEAN, SVC_SD)
    return greedy(a, s, o, OK)


def deploy(a, s, o, u, sl, plan, balk_q=BALK_Q):
    w, left = run_day(a, s, o, plan, balk_q=balk_q, u=u, q0=Q0)
    return {"left_pct": [round(float(left[sl == h].mean() * 100), 2) for h in range(12)],
            "mean_wait": [round(float(np.nanmean(w[sl == h])), 3) for h in range(12)],
            "left_all_pct": round(float(left.mean() * 100), 2), "mean_wait_all": round(float(np.nanmean(w)), 3)}, left


def case(a, s, o, u, sl, rec_staff, balk_q, seed):
    R = o.shape[0]
    _, left0 = run_day(a, s, o, [rec_staff] * 12, balk_q=balk_q, u=u, q0=Q0)
    rec = recorded(left0, sl, R)
    rp = plan_from(rec, seed)
    dep, _ = deploy(a, s, o, u, sl, rp, balk_q)
    return rec, rp, dep, left0


def main():
    rng = np.random.default_rng(SEED)
    a, s, o = make_days(rng, RATES, N_DAYS, SVC_MEAN, SVC_SD)
    u = rng.uniform(size=len(a)); sl = slot_of(o); R = N_DAYS
    true_plan = plan_from(RATES, SEED)  # 本当に来る客の数から決めた人数（帰る客はいないと見る）
    rec, rp, dep, left0 = case(a, s, o, u, sl, REC_STAFF, BALK_Q, pseed(BALK_Q, REC_STAFF))
    dep_true, _ = deploy(a, s, o, u, sl, true_plan)
    true_mean = np.array([(sl == h).sum() / R for h in range(12)])
    tab = pd.DataFrame({"slot": LABEL, "customers_per_hour_set": RATES, "came_per_day": np.round(true_mean, 2),
                        "recorded_per_day": np.round(rec, 2), "recorded_share_pct": np.round(rec / true_mean * 100, 2),
                        "left_pct_recording": [round(float(left0[sl == h].mean() * 100), 2) for h in range(12)],
                        "staff_from_came": true_plan, "staff_from_record": rp, "short": true_plan - rp,
                        "record_plan_left_pct": dep["left_pct"], "record_plan_mean_wait": dep["mean_wait"],
                        "came_plan_left_pct": dep_true["left_pct"], "came_plan_mean_wait": dep_true["mean_wait"]})
    tab.to_csv(RES / "by_slot.csv", index=False)

    d0 = slice(o[0, 0], o[0, -1])
    pd.DataFrame({"slot": sl[d0] + 9, "arrive_min": np.round(a[d0], 3), "service_min": np.round(s[d0], 3),
                  "left_in_recording": left0[d0]}).to_csv(DATA / "customers_day1.csv", index=False)

    # 記録から決めた人数で動かし、また記録して決め直す（3回）
    it_rows, plan, staff_rec = [], None, [REC_STAFF] * 12
    for k in range(4):
        _, lk = run_day(a, s, o, staff_rec, balk_q=BALK_Q, u=u, q0=Q0)
        rk = recorded(lk, sl, R)
        pk = plan_from(rk, pseed(BALK_Q, REC_STAFF, k))
        dk, _ = deploy(a, s, o, u, sl, pk)
        it_rows.append({"round": k + 1, "recorded_by": "1日じゅう4人" if k == 0 else f"{k}回目に決めた人数",
                        "recorded_total": round(float(rk.sum()), 1), "staff_hours": int(pk.sum()),
                        "short_staff_hours": int(np.clip(true_plan - pk, 0, None).sum()),
                        "short_slots": int((pk < true_plan).sum()), "left_all_pct": dk["left_all_pct"],
                        "mean_wait_all": dk["mean_wait_all"], "plan": " ".join(map(str, pk))})
        staff_rec = pk
    iters = pd.DataFrame(it_rows)
    iters.to_csv(RES / "rounds.csv", index=False)

    # 確かめ：帰りやすさ×記録した期間の人数
    rrows = []
    for i, bq in enumerate([5.0, 10.0, 20.0]):
        for j, st in enumerate([3, 4, 5]):
            rc, pk, dk, _ = case(a, s, o, u, sl, st, bq, pseed(bq, st))
            tp_dep, _ = deploy(a, s, o, u, sl, true_plan, bq)
            share = rc / true_mean
            rrows.append({"balk_q": bq, "recording_staff": st,
                          "peak_recorded_share_pct": round(float(share[4] * 100), 2),
                          "quiet_recorded_share_pct": round(float(share[0] * 100), 2),
                          "staff_hours_record": int(pk.sum()), "staff_hours_came": int(true_plan.sum()),
                          "short_staff_hours": int(np.clip(true_plan - pk, 0, None).sum()),
                          "over_staff_hours": int(np.clip(pk - true_plan, 0, None).sum()),
                          "short_slots": int((pk < true_plan).sum()),
                          "record_plan_left_pct": dk["left_all_pct"], "came_plan_left_pct": tp_dep["left_all_pct"]})
    robust = pd.DataFrame(rrows)
    robust.to_csv(RES / "robust.csv", index=False)

    share = rec / true_mean
    out = {"setup": {"customers_per_hour": RATES.tolist(), "service_mean_min": SVC_MEAN, "service_sd_min": SVC_SD,
                     "days": N_DAYS, "customers": int(len(a)), "leave_rule": f"並んでいる人が{Q0}人以上なら（並んでいる人数−{Q0-1}）÷{BALK_Q:g} の確率で帰る",
                     "recording_staff": REC_STAFF, "target": "その時間帯に来た客の平均の待ち3分以内（帰る客がいないとして決める）"},
           "base": {"came_total": round(float(true_mean.sum()), 1), "recorded_total": round(float(rec.sum()), 1),
                    "recorded_share_all_pct": round(float(rec.sum() / true_mean.sum() * 100), 2),
                    "peak_slot": LABEL[int(np.argmax(RATES))], "peak_recorded_share_pct": round(float(share[4] * 100), 2),
                    "min_recorded_share_pct": round(float(share.min() * 100), 2),
                    "corr_rate_vs_share": round(float(np.corrcoef(RATES, share)[0, 1]), 3),
                    "staff_hours_came": int(true_plan.sum()), "staff_hours_record": int(rp.sum()),
                    "short_staff_hours": int(np.clip(true_plan - rp, 0, None).sum()), "short_slots": int((rp < true_plan).sum()),
                    "short_slots_names": [LABEL[h] for h in range(12) if rp[h] < true_plan[h]],
                    "record_plan_left_all_pct": dep["left_all_pct"], "came_plan_left_all_pct": dep_true["left_all_pct"],
                    "record_plan_mean_wait_all": dep["mean_wait_all"], "came_plan_mean_wait_all": dep_true["mean_wait_all"],
                    "record_plan_peak_left_pct": dep["left_pct"][4], "came_plan_peak_left_pct": dep_true["left_pct"][4]},
           "rounds": iters.to_dict("records"),
           "robust_summary": {"short_staff_hours_min": int(robust.short_staff_hours.min()),
                              "short_staff_hours_max": int(robust.short_staff_hours.max()),
                              "cases_short": int((robust.short_staff_hours > 0).sum()),
                              "peak_share_min": float(robust.peak_recorded_share_pct.min()),
                              "peak_share_max": float(robust.peak_recorded_share_pct.max())}}
    json.dump(out, open(RES / "a1531_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    x = np.arange(12)
    # 図1：来た客と記録の客
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(x - 0.2, true_mean, 0.4, color=GRAY, label="本当に来た客（帰った客も入れる）")
    ax.bar(x + 0.2, rec, 0.4, color=BLUE, label="記録に残った客（会計した客）")
    for i in x:
        ax.text(i, max(rec[i], true_mean[i]) + 3, f"{share[i]*100:.2f}%", ha="center", fontsize=7, color=BLUE)
    ax.set_xticks(x, LABEL, fontsize=9); ax.set_ylabel("1日あたりの客（人、300日の平均）"); ax.set_ylim(0, 175)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1日じゅう4人で記録すると、混む時間帯ほど記録の客が少なく出た")
    save(fig, "a1531_recorded.png", SRC)

    # 図2：決めた人数
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(x - 0.2, true_plan, 0.4, color=GRAY, label=f"本当に来た客から（1日{true_plan.sum()}人・時間）")
    ax.bar(x + 0.2, rp, 0.4, color=BLUE, label=f"記録の客から（1日{rp.sum()}人・時間）")
    ax.set_xticks(x, LABEL, fontsize=9); ax.set_ylabel("置く人数（人）"); ax.set_ylim(0, true_plan.max() + 2.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"記録の客から決めると、{len(out['base']['short_slots_names'])}つの時間帯で1人ずつ足りなかった")
    save(fig, "a1531_plan.png", SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    lab = [f"{'高' if r.balk_q == 5 else ('中' if r.balk_q == 10 else '低')}・{r.recording_staff}人" for r in robust.itertuples()]
    ax.bar(np.arange(len(robust)), robust.short_staff_hours, color=[BLUE if v > 0 else GRAY for v in robust.short_staff_hours])
    for i, v in enumerate(robust.short_staff_hours):
        ax.text(i, v + 0.1, f"{v}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(robust)), lab, fontsize=9); ax.set_xlabel("帰りやすさ（高・中・低）・記録した期間に1日じゅう置いた人数")
    ax.set_ylabel("足りなかった人・時間（1日）"); ax.set_ylim(0, max(robust.short_staff_hours.max(), 1) + 2)
    ax.set_title("9通りすべてで足りず、記録した期間の人数が少ないほど足りない分が増えた", fontsize=12)
    save(fig, "a1531_robust.png", SRC, y=-0.08)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(tab.to_string()); print(iters.to_string()); print(robust.to_string())


if __name__ == "__main__":
    main()
