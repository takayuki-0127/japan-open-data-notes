"""1723 昼に上と下の両方のボタンを押す人が1割いると、止まる回数と全員の待ちはどれだけ増えるのか？"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import make_field, simulate_noon, save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, TOP

SEED = 1723
N_MASKS = 20
SHARES = [0.0, 0.05, 0.10, 0.20, 0.30]
SRC = "出典：架空の事務所の建物（作成者が置いた値。共通の場 seed 1713、押す人の印 seed 1723）"
t0 = time.time()


def summ(o):
    w = o["wait"] / 10
    up = o["org"] == 1; dn = o["dest"] == 1; it = ~(up | dn)
    return {"wait_mean": float(w.mean()), "share_wait_ge30_pct": float((w >= 30).mean() * 100),
            "arr_mean": float(o["arr"].mean() / 10),
            "stops_per_day": float(o["stops"].mean()), "empty_stops_per_day": float(o["empty_stops"].mean()),
            "empty_at_open_per_day": float(o["empty_at_open"].mean()),
            "both_press_per_day": float(o["both_press"].mean()), "both_new_call_per_day": float(o["both_new_call"].mean()),
            "wait_up_from1": float(w[up].mean()), "wait_down_to1": float(w[dn].mean()), "wait_between": float(w[it].mean())}


F = make_field(peak=False)
noon = F["noon"]
# 押す人の印：場面の乱数（種1723）で、1日目から順に、来た順に1人1つずつ一様のでたらめを引く
rng = np.random.default_rng(SEED)
masks_u = []
for m in range(N_MASKS):
    masks_u.append([rng.random(len(t)) for (t, _, _) in noon])
u0 = masks_u[0]

base_o = simulate_noon(noon)
base = summ(base_o)
rows = []
res_by_share = {}
for sh in SHARES:
    if sh == 0:
        s = dict(base); o = base_o
    else:
        o = simulate_noon(noon, both_list=[u < sh for u in u0]); s = summ(o)
    s["share"] = sh
    s["marked_per_day"] = float(np.mean([(u < sh).sum() for u in u0]))
    rows.append(s); res_by_share[sh] = o
share_df = pd.DataFrame(rows)[["share", "marked_per_day", "both_press_per_day", "both_new_call_per_day", "stops_per_day",
                               "empty_at_open_per_day", "empty_stops_per_day", "wait_mean", "share_wait_ge30_pct", "arr_mean",
                               "wait_up_from1", "wait_down_to1", "wait_between"]]
share_df.to_csv(RES / "shares.csv", index=False)
s10 = rows[SHARES.index(0.10)]

# 印の引き直し（1割、20通り。1通り目が本文の値）
mrows = []
for m in range(N_MASKS):
    if m == 0:
        s = s10
    else:
        s = summ(simulate_noon(noon, both_list=[u < 0.10 for u in masks_u[m]]))
    mrows.append({"mask": m + 1, "wait_mean": s["wait_mean"], "stops_per_day": s["stops_per_day"],
                  "empty_stops_per_day": s["empty_stops_per_day"], "empty_at_open_per_day": s["empty_at_open_per_day"],
                  "both_press_per_day": s["both_press_per_day"],
                  "wait_up": s["wait_mean"] - base["wait_mean"], "stops_up": s["stops_per_day"] - base["stops_per_day"]})
mask_df = pd.DataFrame(mrows)
mask_df.to_csv(RES / "mask_redraw.csv", index=False)

main = {
    "base": base, "both10": s10,
    "diff10": {"wait_s": s10["wait_mean"] - base["wait_mean"],
               "wait_pct": (s10["wait_mean"] / base["wait_mean"] - 1) * 100,
               "stops_per_day": s10["stops_per_day"] - base["stops_per_day"],
               "stops_pct": (s10["stops_per_day"] / base["stops_per_day"] - 1) * 100,
               "empty_stops_per_day": s10["empty_stops_per_day"] - base["empty_stops_per_day"],
               "empty_at_open_per_day": s10["empty_at_open_per_day"] - base["empty_at_open_per_day"],
               "arr_s": s10["arr_mean"] - base["arr_mean"],
               "wait_up_from1_s": s10["wait_up_from1"] - base["wait_up_from1"],
               "wait_down_to1_s": s10["wait_down_to1"] - base["wait_down_to1"],
               "wait_between_s": s10["wait_between"] - base["wait_between"],
               "empty_at_open_per_new_call": s10["empty_at_open_per_day"] / s10["both_new_call_per_day"],
               "net_stops_per_empty_at_open": (s10["stops_per_day"] - base["stops_per_day"]) / s10["empty_at_open_per_day"]},
    "mask_redraw": {"n": N_MASKS, "wait_up_min": float(mask_df.wait_up.min()), "wait_up_max": float(mask_df.wait_up.max()),
                    "stops_up_min": float(mask_df.stops_up.min()), "stops_up_max": float(mask_df.stops_up.max()),
                    "empty_at_open_min": float(mask_df.empty_at_open_per_day.min()), "empty_at_open_max": float(mask_df.empty_at_open_per_day.max()),
                    "n_wait_up_positive": int((mask_df.wait_up > 0).sum())},
    "author_check": {"base_wait": 12.638, "base_stops": 919.5, "both10_wait": 13.014, "both10_stops": 933.1, "both10_empty": 28.0,
                     "wait_up_s": 13.014 - 12.638, "stops_up": 933.1 - 919.5},
}

# data：1割のときの人ごとの記録
recs = []; k = 0; o = res_by_share[0.10]
for d, (t, og, de) in enumerate(noon):
    n = len(t)
    recs.append(pd.DataFrame({"day": d + 1, "time_s": t / 10, "from_floor": og, "to_floor": de,
                              "press_both": ((u0[d] < 0.10) & (og > 1) & (og < TOP)).astype(int),
                              "wait_s_base": base_o["wait"][k:k + n] / 10, "wait_s_both10": o["wait"][k:k + n] / 10}))
    k += n
pd.concat(recs).to_csv(DATA / "field_noon_both10.csv", index=False, float_format="%.1f")

# 図1：止まる回数（中身つき）
fig, ax = plt.subplots(figsize=(7.0, 4.2))
x = np.arange(len(share_df))
occ = share_df.stops_per_day - share_df.empty_at_open_per_day
ax.bar(x, occ, color=LIGHT, edgecolor=BLUE, linewidth=0.6, label="扉を開けたときに乗り降りがあった回")
ax.bar(x, share_df.empty_at_open_per_day, bottom=occ, color=ORANGE, label="扉を開けたときにだれも乗り降りしない回")
for i, v in enumerate(share_df.stops_per_day):
    ax.text(i, v + 8, f"{v:.1f}回", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([f"{int(s*100)}%" for s in share_df.share])
ax.set_xlabel("両方のボタンを押す人の割合（昼に来た人の中で）"); ax.set_ylabel("止まる回数（1日平均、4台の合計）")
ax.set_ylim(0, share_df.stops_per_day.max() * 1.25); ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=1)
ax.set_title("両方のボタンを押す人の割合と、かごが止まる回数（30日）")
save(fig, "a1723_stops.png", SRC)

# 図2：待ちの平均（分け方ごと）
fig, ax = plt.subplots(figsize=(7.2, 4.2))
lab = ["昼の全員", "1階から上る人", "上の階から\n1階へ下る人", "階どうしの人"]
v0 = [base["wait_mean"], base["wait_up_from1"], base["wait_down_to1"], base["wait_between"]]
v1 = [s10["wait_mean"], s10["wait_up_from1"], s10["wait_down_to1"], s10["wait_between"]]
xx = np.arange(4); wd = 0.36
b0 = ax.bar(xx - wd / 2, v0, wd, color=GRAY, label="押す人なし")
b1 = ax.bar(xx + wd / 2, v1, wd, color=ORANGE, label="1割が両方を押す")
for bb, vv in ((b0, v0), (b1, v1)):
    for b_, v in zip(bb, vv):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.2, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylabel("平均の待ち（秒）")
ax.set_ylim(0, max(v1 + v0) * 1.18); ax.legend(frameon=False, fontsize=9)
ax.set_title("1割が両方のボタンを押したときの待ちの平均（30日）")
save(fig, "a1723_wait_groups.png", SRC)

# 図3：印の引き直し20通り
fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.scatter(mask_df.stops_up, mask_df.wait_up, color=BLUE, s=26)
ax.scatter(mask_df.stops_up[:1], mask_df.wait_up[:1], color=ORANGE, s=46)
ax.annotate("本文の印（1通り目）", (mask_df.stops_up[0], mask_df.wait_up[0]), xytext=(5.0, 0.72),
            textcoords="data", fontsize=9, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xlabel("止まる回数の増え（1日平均の回）"); ax.set_ylabel("待ちの平均の増え（秒）")
ax.set_xlim(0, mask_df.stops_up.max() * 1.15)
ax.set_title("押す人の印を20通りに引き直したときの増え（1割、30日）")
save(fig, "a1723_mask_redraw.png", SRC)

print("run_sec", round(time.time() - t0, 1))
with open(RES / "a1723_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps({k: main[k] for k in ("diff10", "mask_redraw")}, ensure_ascii=False, indent=0))
print(share_df.to_string())
