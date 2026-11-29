"""1454 不在率が2割の時期は、訪問の数が荷物の数の何倍になり、荷物の数から立てた1台の回れる数の見込みはどれだけ外れるか（架空の配送、seed 1454）"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN, LIGHT

T0 = time.time()
SEED = 1454
SRC = "出典：架空の配送の記録（作成者が置いた不在のしやすさ・1回の訪問の時間からの乱数、seed 1454）"
rng = np.random.default_rng(SEED)

WORK_MIN = 480.0        # 1台が1日に訪問に使える時間（分）
DRIVE = 4.0             # 1回の訪問の移動（分）
HAND = 2.0              # 手渡し（分）
NOTICE = 1.5            # 不在のとき（知らせを入れて戻る、分）
REQ = 0.6               # 不在のあと、時間を決めた再配達の依頼が来る割合
REQ_ABS = 0.03          # 依頼を受けて回ったときの不在の割合
SPREAD = 4.0            # 届け先ごとの不在のしやすさの散らばり（山形の乱数の集まり具合）
MAX_VISITS = 3          # 1つの荷物に回るのは3回まで（そのあとは預かる）
PLAN_P = 0.05           # 見込みを立てた時期の1回目の不在率
TARGET_P = 0.20
N = 400_000


def per_parcel(p, req=REQ, notice=NOTICE, spread=SPREAD, n=N, raw=False):
    """1回目の不在率 p の時期の、荷物1つあたりの訪問の数・時間（期待値は乱数の平均）"""
    if p <= 0:
        pi = np.zeros(n)
    elif spread is None:
        pi = np.full(n, p)
    else:
        pi = rng.beta(p * spread, (1 - p) * spread, n)
    visits = np.zeros(n); absent = np.zeros(n); done = np.zeros(n, bool)
    requested = np.zeros(n, bool)
    for k in range(MAX_VISITS):
        active = ~done
        if k == 0:
            pa = pi
        else:
            pa = np.where(requested, REQ_ABS, pi)
        a = active & (rng.random(n) < pa)
        visits += active
        absent += a
        done |= active & ~a
        requested = a & (rng.random(n) < req)
    delivered = done
    minutes = visits * DRIVE + delivered * HAND + absent * notice
    out = dict(visits_per_parcel=visits.mean(), absent_per_parcel=absent.mean(), delivered_share=delivered.mean(),
               minutes_per_parcel=minutes.mean(), capacity=WORK_MIN / minutes.mean())
    if raw:
        return out, visits, absent, delivered
    return out


r3 = lambda x: round(float(x), 3)

# 不在率ごとの曲線
curve_rows = []
for p in np.round(np.arange(0, 0.301, 0.025), 3):
    o = per_parcel(p)
    curve_rows.append(dict(first_absence_pct=round(100 * p, 1), visits_per_parcel=r3(o["visits_per_parcel"]),
                           formula_no_cap=r3(1 / (1 - p)), minutes_per_parcel=r3(o["minutes_per_parcel"]),
                           capacity_parcels=round(o["capacity"], 2), delivered_within_3_pct=round(100 * o["delivered_share"], 2)))
curve = pd.DataFrame(curve_rows)
c_plan = float(curve.loc[curve.first_absence_pct == 100 * PLAN_P, "capacity_parcels"].iloc[0])
c0 = float(curve.loc[curve.first_absence_pct == 0, "capacity_parcels"].iloc[0])
curve["overestimate_from_plan_pct"] = (100 * (c_plan / curve.capacity_parcels - 1)).round(2)
curve["overestimate_from_zero_pct"] = (100 * (c0 / curve.capacity_parcels - 1)).round(2)
curve.to_csv(RES / "by_absence_rate.csv", index=False)
row20 = curve[curve.first_absence_pct == 20.0].iloc[0]

# 不在のしやすさを散らさない・依頼なし・回数の上限なしの対照（式 1/(1−p) との照らし）
def plain(p, n=N):
    vis = rng.geometric(1 - p, n)
    return vis.mean()


plain20 = plain(TARGET_P)
same20 = per_parcel(TARGET_P, spread=None)

# 日ごとに流す：2割の時期に、5%の時期の見込みの数を毎日積む
DAYS = 200
load_plan = int(np.floor(c_plan))
load_true = int(np.floor(row20.capacity_parcels))


def run_days(load, p, days=DAYS):
    queue = []  # (届け先の不在のしやすさ, 何回目, 依頼ありか)
    rows = []
    for d in range(days):
        pi_new = rng.beta(p * SPREAD, (1 - p) * SPREAD, load)
        if queue:
            q = np.array(queue)
            pi_all = np.concatenate([pi_new, q[:, 0]]); k_all = np.concatenate([np.zeros(load), q[:, 1]]); rq = np.concatenate([np.zeros(load, bool), q[:, 2].astype(bool)])
        else:
            pi_all, k_all, rq = pi_new, np.zeros(load), np.zeros(load, bool)
        pa = np.where(rq, REQ_ABS, pi_all)
        a = rng.random(len(pa)) < pa
        minutes = len(pa) * DRIVE + (~a).sum() * HAND + a.sum() * NOTICE
        nxt = a & (k_all + 1 < MAX_VISITS)
        req = rng.random(len(pa)) < REQ
        queue = [(pi_all[i], k_all[i] + 1, req[i]) for i in np.flatnonzero(nxt)]
        rows.append(dict(day=d + 1, new_parcels=load, visits=len(pa), revisits=int(len(pa) - load), absent_visits=int(a.sum()),
                         first_absent=int(a[:load].sum()), minutes=round(minutes, 1), over_minutes=round(max(0.0, minutes - WORK_MIN), 1)))
    return pd.DataFrame(rows)


days_plan = run_days(load_plan, TARGET_P)
days_true = run_days(load_true, TARGET_P)
days_base = run_days(load_plan, PLAN_P)
days_plan.to_csv(DATA / "days_plan_load_at_20pct.csv", index=False)
burn = 10
dp, dt, db = days_plan.iloc[burn:], days_true.iloc[burn:], days_base.iloc[burn:]

# 確かめ：27通り（2割の時期、見込みは同じ置き方の5%の時期から）
rows = []
for req in (0.3, 0.6, 0.9):
    for nt in (0.5, 1.5, 3.0):
        for sp_lab, sp in (("none", None), ("base", 4.0), ("large", 1.5)):
            a5 = per_parcel(PLAN_P, req, nt, sp, n=200_000)
            a20 = per_parcel(TARGET_P, req, nt, sp, n=200_000)
            rows.append(dict(request_share=req, notice_minutes=nt, spread=sp_lab,
                             visits_per_parcel_20=r3(a20["visits_per_parcel"]), capacity_5=round(a5["capacity"], 2),
                             capacity_20=round(a20["capacity"], 2),
                             overestimate_pct=round(100 * (a5["capacity"] / a20["capacity"] - 1), 2)))
grid = pd.DataFrame(rows)
grid.to_csv(RES / "grid.csv", index=False)

res = dict(
    setting=dict(work_minutes=WORK_MIN, drive_minutes=DRIVE, handover_minutes=HAND, notice_minutes=NOTICE,
                 request_share=REQ, requested_visit_absence=REQ_ABS, spread=SPREAD, max_visits=MAX_VISITS,
                 plan_first_absence=PLAN_P, target_first_absence=TARGET_P, parcels=N, days=DAYS, burn_in_days=burn),
    at_20pct=dict(visits_per_parcel=float(row20.visits_per_parcel), formula_no_cap=float(row20.formula_no_cap),
                  minutes_per_parcel=float(row20.minutes_per_parcel), capacity=float(row20.capacity_parcels),
                  delivered_within_3_pct=float(row20.delivered_within_3_pct)),
    at_5pct=dict(capacity=c_plan, visits_per_parcel=float(curve.loc[curve.first_absence_pct == 5.0, "visits_per_parcel"].iloc[0])),
    at_0pct=dict(capacity=c0),
    overestimate_from_5pct_at_20pct=float(row20.overestimate_from_plan_pct),
    overestimate_from_0pct_at_20pct=float(row20.overestimate_from_zero_pct),
    control_20pct=dict(no_spread_no_request_no_cap_visits=r3(plain20),
                       no_spread_with_request_and_cap_visits=r3(same20["visits_per_parcel"])),
    daily=dict(load_plan=load_plan, load_true=load_true,
               days_counted=int(len(dp)),
               plan_load_at_20=dict(visits_per_new_parcel=r3(dp.visits.sum() / dp.new_parcels.sum()),
                                    mean_minutes=round(float(dp.minutes.mean()), 1),
                                    over_days_pct=round(100 * float((dp.over_minutes > 0).mean()), 2),
                                    mean_over_minutes=round(float(dp.over_minutes.mean()), 1),
                                    over_minutes_p10_p90=[round(float(np.percentile(dp.over_minutes, 10)), 1), round(float(np.percentile(dp.over_minutes, 90)), 1)],
                                    first_absence_pct=round(100 * float(dp.first_absent.sum() / dp.new_parcels.sum()), 2)),
               true_load_at_20=dict(mean_minutes=round(float(dt.minutes.mean()), 1),
                                    over_days_pct=round(100 * float((dt.over_minutes > 0).mean()), 2),
                                    mean_over_minutes=round(float(dt.over_minutes.mean()), 1)),
               plan_load_at_5=dict(mean_minutes=round(float(db.minutes.mean()), 1),
                                   over_days_pct=round(100 * float((db.over_minutes > 0).mean()), 2),
                                   visits_per_new_parcel=r3(db.visits.sum() / db.new_parcels.sum()))),
    grid=dict(n=len(grid), overestimate_pct_range=[float(grid.overestimate_pct.min()), float(grid.overestimate_pct.max())],
              visits_per_parcel_20_range=[float(grid.visits_per_parcel_20.min()), float(grid.visits_per_parcel_20.max())]),
    curve_overestimate_from_5pct=dict(zip(curve.first_absence_pct.astype(str), curve.overestimate_from_plan_pct.astype(float))),
)
for col, others in (("request_share", ["notice_minutes", "spread"]), ("notice_minutes", ["request_share", "spread"]), ("spread", ["request_share", "notice_minutes"])):
    rng_in = grid.groupby(others).overestimate_pct.agg(lambda x: x.max() - x.min())
    res["grid"][f"max_change_by_{col}_pt"] = round(float(rng_in.max()), 2)
for col in ("request_share", "notice_minutes", "spread"):
    gg = grid.groupby(col).overestimate_pct.agg(["min", "max"])
    res["grid"][f"overestimate_by_{col}"] = {str(k): [float(v["min"]), float(v["max"])] for k, v in gg.iterrows()}

# 図1：不在率ごとの、荷物1つあたりの訪問の数
fig, ax = plt.subplots(figsize=(7.4, 4.2))
ax.plot(curve.first_absence_pct, curve.formula_no_cap, color=GRAY, ls="--", marker="o", ms=3.5, label="1÷(1−不在率)（毎回同じ不在率で、回数の上限なし）")
ax.plot(curve.first_absence_pct, curve.visits_per_parcel, color=BLUE, marker="o", ms=4, label="置いた配送（依頼・散らばり・3回まで）")
ax.scatter([20], [row20.visits_per_parcel], color=ORANGE, zorder=5, s=40)
ax.annotate(f"2割の時期：{row20.visits_per_parcel:.3f}倍", (20, row20.visits_per_parcel), xytext=(14, -34), textcoords="offset points",
            fontsize=9, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE))
ax.set_ylim(0.95, max(curve.formula_no_cap) * 1.05)
ax.set_xlabel("1回目の不在率（%）")
ax.set_ylabel("荷物1つあたりの訪問の数（倍）")
ax.set_title("1回目の不在率と、訪問の数÷荷物の数")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "a1454_visits_per_parcel.png", SRC)

# 図2：1台が1日に配れる荷物の数
fig, ax = plt.subplots(figsize=(7.4, 4.2))
labs = ["不在0%の\n見込み", "5%の時期の\n見込み", "2割の時期\n（置いた配送）"]
vals = [c0, c_plan, float(row20.capacity_parcels)]
bb = ax.bar(labs, vals, color=[GRAY, LIGHT, ORANGE], width=0.55)
for b_, v in zip(bb, vals):
    ax.text(b_.get_x() + b_.get_width() / 2, v + 1.2, f"{v:.2f}個", ha="center", fontsize=10)
ax.set_ylim(0, max(vals) * 1.18)
ax.set_ylabel("1台が1日に配れる新しい荷物の数（個）")
ax.set_title(f"5%の時期の見込みは、2割の時期に{row20.overestimate_from_plan_pct:.2f}%多すぎた")
save(fig, "a1454_capacity.png", SRC)

# 図3：27通りの見込みの多すぎ
fig, ax = plt.subplots(figsize=(7.4, 4.2))
cl = {"none": GRAY, "base": BLUE, "large": ORANGE}
lab = {"none": "不在のしやすさを散らさない", "base": "散らばり 基本", "large": "散らばり 大"}
mk = {0.5: "o", 1.5: "s", 3.0: "^"}
for sp in ("none", "base", "large"):
    for nt in (0.5, 1.5, 3.0):
        s = grid[(grid.spread == sp) & (grid.notice_minutes == nt)]
        ax.plot(s.request_share * 100, s.overestimate_pct, color=cl[sp], marker=mk[nt], ms=5, lw=1,
                label=f"{lab[sp]}・不在のときの戸口の時間{nt}分")
ax.set_ylim(0, grid.overestimate_pct.max() * 1.55)
ax.set_xlabel("不在のあと、時間を決めた再配達の依頼が来る割合（%）")
ax.set_ylabel("5%の時期の見込みの多すぎ（%）")
ax.set_title("27通り：2割の時期に、5%の時期の見込みはどれだけ多すぎたか")
ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="upper right")
save(fig, "a1454_grid.png", SRC)

run_sec = round(time.time() - T0, 1)
(RES / "a1454_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
print(curve.to_string())
print("sec", run_sec)
