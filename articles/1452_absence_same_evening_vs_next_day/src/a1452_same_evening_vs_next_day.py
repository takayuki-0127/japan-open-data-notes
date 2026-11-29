"""1452 不在で持ち帰った荷物を、同じ日の夕方にもう一度回るのと次の日に回るのとで、2回目の不在率はどれだけ違うか（架空の配送、seed 1452）"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN, LIGHT

T0 = time.time()
SEED = 1452
SRC = "出典：架空の配送の記録（作成者が置いた家にいる割合からの乱数、seed 1452）"
rng = np.random.default_rng(SEED)

# 置いたもの（基本）
BASE = dict(away_mean=0.08, persist=0.3, out_share=0.2)
HOME_DAY, HOME_EVE = 0.93, 0.93      # 日中も家にいることの多い届け先（1日いない日でない日の、その時間に家にいる割合の平均）
OUT_DAY, OUT_EVE = 0.50, 0.88        # 日中は出かけていることの多い届け先
CONC = 10.0                          # 届け先ごとの散らばり（山形の乱数の集まり具合）
AWAY_CONC = 5.0
N_MAIN = 1_000_000
N_GRID = 300_000


def bshape(m, c, n):
    m = np.clip(m, 1e-6, 1 - 1e-6)
    return rng.beta(m * c, (1 - m) * c, n)


def simulate(n, away_mean, persist, out_share, keep=False):
    out = rng.random(n) < out_share
    pday = np.where(out, bshape(OUT_DAY, CONC, n), bshape(HOME_DAY, CONC, n))
    peve = np.where(out, bshape(OUT_EVE, CONC, n), bshape(HOME_EVE, CONC, n))
    d = bshape(away_mean, AWAY_CONC, n) if away_mean > 0 else np.zeros(n)
    away1 = rng.random(n) < d
    # 次の日も1日いない割合：d + persist×(1−d)。どの日でも1日いない割合が d になるように、いた日の次は b
    a = d + persist * (1 - d)
    b = np.where(d < 1, d * (1 - a) / np.maximum(1 - d, 1e-9), 0)
    away2 = rng.random(n) < np.where(away1, a, b)
    first_abs = away1 | (rng.random(n) >= pday)          # 1回目：日中
    same_eve = away1 | (rng.random(n) >= peve)           # ①同じ日の夕方
    next_eve = away2 | (rng.random(n) >= peve)           # ②次の日の夕方
    next_day = away2 | (rng.random(n) >= pday)           # ③次の日の日中
    eve_first = away1 | (rng.random(n) >= peve)          # 夕方に初めて回ったとき（別の乱数）
    r = dict(first_absence=first_abs.mean(), evening_first_visit_absence=eve_first.mean())
    f = first_abs
    r["second_same_evening"] = same_eve[f].mean()
    r["second_next_evening"] = next_eve[f].mean()
    r["second_next_daytime"] = next_day[f].mean()
    r["share_away_all_day_among_first_absent"] = away1[f].mean()
    r["share_away_all_day_all"] = away1.mean()
    r["share_other_among_first_absent"] = 1 - away1[f].mean()
    for nm, m in (("away_day", f & away1), ("other", f & ~away1)):
        r[f"{nm}_same_evening"] = same_eve[m].mean() if m.any() else np.nan
        r[f"{nm}_next_evening"] = next_eve[m].mean() if m.any() else np.nan
        r[f"{nm}_next_daytime"] = next_day[m].mean() if m.any() else np.nan
    r["share_out_type_among_first_absent"] = out[f].mean()
    r["share_out_type_all"] = out.mean()
    if keep:
        return r, dict(out=out, pday=pday, peve=peve, d=d, away1=away1, away2=away2, first=first_abs,
                       same_eve=same_eve, next_eve=next_eve, next_day=next_day)
    return r


# 基本
main, raw = simulate(N_MAIN, **BASE, keep=True)
pct = {k: round(100 * v, 2) for k, v in main.items()}

# 1日いない日を置かない対照（基本のほかは同じ）
ctrl = simulate(N_MAIN, 0.0, BASE["persist"], BASE["out_share"])
pct_ctrl = {k: round(100 * v, 2) for k, v in ctrl.items() if not np.isnan(v)}

# 確かめ：36通り
rows = []
for am in (0.0, 0.04, 0.08, 0.16):
    for ps in (0.0, 0.3, 0.6):
        for os_ in (0.1, 0.2, 0.4):
            g = simulate(N_GRID, am, ps, os_)
            rows.append(dict(away_mean=am, persist=ps, out_share=os_,
                             first_absence_pct=round(100 * g["first_absence"], 2),
                             same_evening_pct=round(100 * g["second_same_evening"], 2),
                             next_evening_pct=round(100 * g["second_next_evening"], 2),
                             next_daytime_pct=round(100 * g["second_next_daytime"], 2),
                             evening_first_visit_pct=round(100 * g["evening_first_visit_absence"], 2)))
grid = pd.DataFrame(rows)
grid["same_minus_next_evening_pt"] = (grid.same_evening_pct - grid.next_evening_pct).round(2)
grid["same_evening_minus_next_daytime_pt"] = (grid.same_evening_pct - grid.next_daytime_pct).round(2)
grid.to_csv(RES / "grid.csv", index=False)

# データ：基本の最初の2,000件の1回目の不在
idx = np.flatnonzero(raw["first"])[:2000]
pd.DataFrame(dict(parcel_id=idx + 1,
                  recipient_type=np.where(raw["out"][idx], "daytime_out", "daytime_home"),
                  home_daytime_rate=raw["pday"][idx].round(4), home_evening_rate=raw["peve"][idx].round(4),
                  away_all_day_rate=raw["d"][idx].round(4),
                  away_all_day_first_day=raw["away1"][idx].astype(int), away_all_day_next_day=raw["away2"][idx].astype(int),
                  absent_same_evening=raw["same_eve"][idx].astype(int), absent_next_evening=raw["next_eve"][idx].astype(int),
                  absent_next_daytime=raw["next_day"][idx].astype(int))).to_csv(DATA / "first_absent_parcels.csv", index=False)

g0 = grid[grid.away_mean == 0]
gp = grid[grid.away_mean > 0]
res = dict(
    setting=dict(parcels=N_MAIN, first_visit="daytime", away_all_day_mean=BASE["away_mean"], away_persist=BASE["persist"],
                 daytime_out_share=BASE["out_share"], home_type=dict(daytime=HOME_DAY, evening=HOME_EVE),
                 out_type=dict(daytime=OUT_DAY, evening=OUT_EVE), spread=CONC, away_spread=AWAY_CONC, grid_parcels=N_GRID),
    base_pct=pct,
    base_same_minus_next_evening_pt=round(pct["second_same_evening"] - pct["second_next_evening"], 2),
    base_same_evening_minus_next_daytime_pt=round(pct["second_same_evening"] - pct["second_next_daytime"], 2),
    base_same_over_next_evening_ratio=round(main["second_same_evening"] / main["second_next_evening"], 3),
    base_same_evening_over_evening_first_visit_ratio=round(main["second_same_evening"] / main["evening_first_visit_absence"], 3),
    base_delivered_within_two_pct=dict(same_evening=round(100 * (1 - main["first_absence"] * main["second_same_evening"]), 2),
                                       next_evening=round(100 * (1 - main["first_absence"] * main["second_next_evening"]), 2),
                                       next_daytime=round(100 * (1 - main["first_absence"] * main["second_next_daytime"]), 2)),
    control_no_away_day_pct=pct_ctrl,
    control_same_minus_next_evening_pt=round(pct_ctrl["second_same_evening"] - pct_ctrl["second_next_evening"], 2),
    grid=dict(n=len(grid),
              same_minus_next_evening_pt_range_with_away=[float(gp.same_minus_next_evening_pt.min()), float(gp.same_minus_next_evening_pt.max())],
              same_minus_next_evening_pt_range_no_away=[float(g0.same_minus_next_evening_pt.min()), float(g0.same_minus_next_evening_pt.max())],
              same_evening_minus_next_daytime_pt_range=[float(grid.same_evening_minus_next_daytime_pt.min()), float(grid.same_evening_minus_next_daytime_pt.max())],
              n_same_evening_higher_than_next_daytime=int((grid.same_evening_minus_next_daytime_pt > 0).sum()),
              n_same_evening_higher_than_next_evening_with_away=int((gp.same_minus_next_evening_pt > 0).sum()),
              n_with_away=len(gp),
              same_evening_pct_range=[float(grid.same_evening_pct.min()), float(grid.same_evening_pct.max())],
              next_evening_pct_range=[float(grid.next_evening_pct.min()), float(grid.next_evening_pct.max())]),
)
by_persist = gp.groupby("persist").same_minus_next_evening_pt.agg(["min", "max"]).round(2)
res["grid"]["same_minus_next_evening_by_persist"] = {str(k): [float(v["min"]), float(v["max"])] for k, v in by_persist.iterrows()}
by_away = grid.groupby("away_mean").same_minus_next_evening_pt.agg(["min", "max"]).round(2)
res["grid"]["same_minus_next_evening_by_away_mean"] = {str(k): [float(v["min"]), float(v["max"])] for k, v in by_away.iterrows()}

# 図1：2回目の不在率
fig, ax = plt.subplots(figsize=(7.4, 4.2))
labels = ["①同じ日の夕方", "②次の日の夕方", "③次の日の日中", "（参考）夕方に\n初めて回ったとき"]
vals = [pct["second_same_evening"], pct["second_next_evening"], pct["second_next_daytime"], pct["evening_first_visit_absence"]]
cols = [ORANGE, BLUE, LIGHT, GRAY]
bars = ax.bar(labels, vals, color=cols)
for bb, v in zip(bars, vals):
    ax.text(bb.get_x() + bb.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", fontsize=10)
ax.set_ylim(0, max(vals) * 1.2)
ax.set_ylabel("2回目の不在率（%）")
ax.set_title(f"1回目（日中）に不在だった荷物の、2回目の不在率\n（1回目の不在率 {pct['first_absence']:.2f}%、基本の置き方）")
save(fig, "a1452_second_absence.png", SRC)

# 図2：1回目の不在の中身ごと
fig, ax = plt.subplots(figsize=(7.4, 4.2))
x = np.arange(2)
w = 0.26
for i, (k, lab, c) in enumerate((("same_evening", "①同じ日の夕方", ORANGE), ("next_evening", "②次の日の夕方", BLUE), ("next_daytime", "③次の日の日中", LIGHT))):
    v = [pct[f"away_day_{k}"], pct[f"other_{k}"]]
    bb = ax.bar(x + (i - 1) * w, v, w, color=c, label=lab)
    for b_, vv in zip(bb, v):
        ax.text(b_.get_x() + b_.get_width() / 2, vv + 1, f"{vv:.2f}", ha="center", fontsize=8.5)
ax.set_xticks(x, [f"その日は1日いなかった\n（1回目の不在の {pct['share_away_all_day_among_first_absent']:.2f}%）",
                  f"その時間だけいなかった\n（{pct['share_other_among_first_absent']:.2f}%）"])
ax.set_ylim(0, 115)
ax.set_ylabel("2回目の不在率（%）")
ax.set_title("1回目の不在の中身ごとの、2回目の不在率")
ax.legend(frameon=False, fontsize=9, loc="upper right")
save(fig, "a1452_by_reason.png", SRC)

# 図3：36通りの ①−②
fig, ax = plt.subplots(figsize=(9.6, 4.4))
mk = {0.1: "o", 0.2: "s", 0.4: "^"}
cl = {0.0: GRAY, 0.3: BLUE, 0.6: ORANGE}
for ps in (0.0, 0.3, 0.6):
    for os_ in (0.1, 0.2, 0.4):
        s = grid[(grid.persist == ps) & (grid.out_share == os_)]
        ax.plot(s.away_mean * 100, s.same_minus_next_evening_pt, marker=mk[os_], color=cl[ps], lw=1, ms=5,
                label=f"1日いない日の続きやすさ{ps}・日中は出かける届け先{int(os_ * 100)}%")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xlabel("1日いない日の割合の平均（%）")
ax.set_ylabel("差（ポイント）")
ax.set_title("36通り：2回目の不在率の差（①同じ日の夕方 − ②次の日の夕方）")
ax.legend(frameon=False, fontsize=7.5, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0))
save(fig, "a1452_grid.png", SRC)

res["run_sec"] = round(time.time() - T0, 1)
run_sec = res.pop("run_sec")
(RES / "a1452_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
print("sec", run_sec)
