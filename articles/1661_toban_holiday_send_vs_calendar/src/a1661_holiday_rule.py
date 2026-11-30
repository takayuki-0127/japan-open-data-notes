"""A1661 休業日に当たった番を次の営業日に送るか、暦の上で飛ばすかで、曜日ごとの回数と1年の回数の偏りはどう変わるのか。
企画72の共通の場（架空の職場の当番、A〜I の9人、休業日10日）。共通の場の乱数は seed 1653、くり返しは seed 1661"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED_FIELD, SEED = 1653, 1661
SRC = "出典：架空の職場の当番（作成者が置いた決まりと乱数、共通の場 seed 1653、くり返し seed 1661）"
NAMES = list("ABCDEFGHIJ")
WD = ["月", "火", "水", "木", "金"]
N_YEARS = 10_000
P_ABS = 0.04


def holidays(mondays=(10, 20, 30, 40, 50)):
    return sorted([5 * (w - 1) + 1 for w in mondays] + [129, 130] + [258, 259, 260])


HOL = holidays()
assert len(HOL) == 10
# 確かめ用の休業日の置き方（この記事だけ）：月曜の休業日を別の週へ動かす
HOL_ALT = {"base": HOL, "mon_w5_15": holidays((5, 15, 25, 35, 45)), "mon_w8_19": holidays((8, 19, 27, 38, 49))}


def qlow(x, q):
    s = np.sort(np.asarray(x))
    k = int(np.ceil(q * len(s) - 1e-9)) - 1
    return s[max(k, 0)].item()


def run_year(mask, n, rule, hol):
    """rule='send'：札は営業日にだけ進む（休業日は次の営業日に送る、既定）
    rule='cal' ：休業日にも札が1人分進み、その日に当たるはずだった札の人は番をなくす
    返り値：人×曜日の回数、休業日で番をなくした回数（人ごと）、当番なしの日数"""
    hs = set(hol)
    tok = 0
    cnt = np.zeros((n, 5), int)
    lost = np.zeros(n, int)
    none = 0
    for d in range(1, 261):
        if d in hs:
            if rule == "cal":
                lost[tok] += 1
                tok = (tok + 1) % n
            continue
        a = mask[d - 1]
        for k in range(n):
            p = (tok + k) % n
            if not (a >> p) & 1:
                break
        else:
            none += 1
            continue
        tok = (p + 1) % n
        cnt[p, (d - 1) % 5] += 1
    return cnt, lost, none


def summarize(cnts, n, hol):
    """cnts：年×人×曜日"""
    full = cnts.sum(2)
    gap = full.max(1) - full.min(1)
    tot = cnts.sum(2)
    share = (cnts.max(2) / tot).mean()                  # 人ごとの、いちばん多い曜日の割合（人と年で平均）
    wgap = (cnts.max(2) - cnts.min(2))                  # 人ごとの、いちばん多い曜日−いちばん少ない曜日
    mon = cnts[:, :, 0]
    hs = set(hol)
    open_wd = [sum(1 for d in range(1, 261) if d not in hs and (d - 1) % 5 == w) for w in range(5)]
    return {"n": n, "mean_count": {NAMES[i]: float(full[:, i].mean()) for i in range(n)},
            "gap_mean": float(gap.mean()), "gap_q10_50_90": [qlow(gap, q) for q in (.1, .5, .9)],
            "share_gap_ge3_pct": float((gap >= 3).mean() * 100),
            "max_over_mean_mean": float((full.max(1) / (full.sum(1) / n)).mean()),
            "weekday_maxshare_mean_pct": float(share * 100),
            "weekday_gap_mean": float(wgap.mean()),
            "zero_weekday_person_share_pct": float((cnts.min(2) == 0).mean() * 100),
            "monday_mean_by_person": {NAMES[i]: float(mon[:, i].mean()) for i in range(n)},
            "monday_gap_mean": float((mon.max(1) - mon.min(1)).mean()),
            "open_days_by_weekday": open_wd}


# ---- 共通の場の例の1年（seed 1653）----
rng0 = np.random.default_rng(SEED_FIELD)
absent0 = rng0.random((260, 10)) < 0.04
bidx = np.array([d for d in range(1, 261) if d not in HOL]) - 1
field_check = {"absent_total_260x10": int(absent0.sum()), "absent_business_AtoI": int(absent0[bidx, :9].sum()),
               "expected": [132, 118], "rng_lib_version": np.__version__, "holidays": HOL}
mask0 = (absent0[:, :9] @ (1 << np.arange(9))).tolist()
example = {}
for rule in ("send", "cal"):
    c, l, _ = run_year(mask0, 9, rule, HOL)
    example[rule] = {"count": {NAMES[i]: int(c[i].sum()) for i in range(9)},
                     "lost_on_holiday": {NAMES[i]: int(l[i]) for i in range(9)},
                     "weekday": {NAMES[i]: c[i].tolist() for i in range(9)}}
rows = []
for rule in ("send", "cal"):
    for i in range(9):
        rows.append({"rule": rule, "person": NAMES[i], "count": example[rule]["count"][NAMES[i]],
                     "lost_on_holiday": example[rule]["lost_on_holiday"][NAMES[i]],
                     **{WD[w]: example[rule]["weekday"][NAMES[i]][w] for w in range(5)}})
pd.DataFrame(rows).to_csv(DATA / "example_year_counts.csv", index=False)

# ---- 休みなし（作りどおり）：人数 7・9・10、休業日の置き方3通り ----
det = {}
det_rows = []
for hname, hol in HOL_ALT.items():
    for n in (7, 9, 10):
        for rule in ("send", "cal"):
            c, l, _ = run_year([0] * 260, n, rule, hol)
            s = summarize(c[None], n, hol)
            s["lost_on_holiday"] = {NAMES[i]: int(l[i]) for i in range(n)}
            s["weekday"] = {NAMES[i]: c[i].tolist() for i in range(n)}
            det[f"{hname}_n{n}_{rule}"] = s
            for i in range(n):
                det_rows.append({"holidays": hname, "n": n, "rule": rule, "person": NAMES[i], "count": int(c[i].sum()),
                                 "lost_on_holiday": int(l[i]), **{WD[w]: int(c[i, w]) for w in range(5)}})
pd.DataFrame(det_rows).to_csv(RES / "no_absence_by_person.csv", index=False)

# ---- くり返し：10,000年（seed 1661）。人数ごとに乱数を作り直し、2つの決まりは同じ休みの表で回す ----
sim = {}
keep = {}
for n in (9, 7, 10):
    rng = np.random.default_rng(SEED)
    bits = 1 << np.arange(n)
    store = {r: np.zeros((N_YEARS, n, 5), np.int16) for r in ("send", "cal")}
    none = {"send": 0, "cal": 0}
    for y in range(N_YEARS):
        mask = ((rng.random((260, n)) < P_ABS) @ bits).tolist()
        for rule in ("send", "cal"):
            c, _, nn = run_year(mask, n, rule, HOL)
            store[rule][y] = c
            none[rule] += nn
    for rule in ("send", "cal"):
        s = summarize(store[rule].astype(int), n, HOL)
        s["no_duty_days_total"] = none[rule]
        sim[f"n{n}_{rule}"] = s
    keep[n] = {r: store[r].astype(int) for r in store}
    if n == 9:
        g = pd.DataFrame({"year": np.arange(1, N_YEARS + 1),
                          "gap_send": keep[9]["send"].sum(2).max(1) - keep[9]["send"].sum(2).min(1),
                          "gap_cal": keep[9]["cal"].sum(2).max(1) - keep[9]["cal"].sum(2).min(1)})
        g.to_csv(DATA / "sim_years_n9_gap.csv", index=False)

rob = []
for k, s in list(det.items()):
    rob.append({"kind": "no_absence", "config": k, "n": s["n"], "gap": s["gap_mean"], "max_over_mean": s["max_over_mean_mean"],
                "weekday_maxshare_pct": s["weekday_maxshare_mean_pct"], "weekday_gap": s["weekday_gap_mean"],
                "monday_gap": s["monday_gap_mean"], "zero_weekday_person_share_pct": s["zero_weekday_person_share_pct"]})
for k, s in sim.items():
    rob.append({"kind": "absent_4pct_10000y", "config": k, "n": s["n"], "gap": s["gap_mean"], "max_over_mean": s["max_over_mean_mean"],
                "weekday_maxshare_pct": s["weekday_maxshare_mean_pct"], "weekday_gap": s["weekday_gap_mean"],
                "monday_gap": s["monday_gap_mean"], "zero_weekday_person_share_pct": s["zero_weekday_person_share_pct"]})
pd.DataFrame(rob).to_csv(RES / "summary.csv", index=False)

main = {"field_check": field_check, "holidays": HOL, "holidays_alt": HOL_ALT, "n_years": N_YEARS,
        "example_year_seed1653": example, "no_absence": det, "sim": sim}
(RES / "a1661_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1))

# ---- 図1：休みなしの1年の回数（9人・10人、2つの決まり）----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [9, 10]})
for ax, n in zip(axes, (9, 10)):
    x = np.arange(n)
    vs = [det[f"base_n{n}_send"]["mean_count"][NAMES[i]] for i in range(n)]
    vc = [det[f"base_n{n}_cal"]["mean_count"][NAMES[i]] for i in range(n)]
    ax.bar(x - 0.2, vs, 0.4, color=BLUE, label="次の営業日に送る（既定）")
    ax.bar(x + 0.2, vc, 0.4, color=ORANGE, label="暦の上で札を進める")
    for xi, v in zip(x - 0.2, vs):
        ax.text(xi, v + 0.4, f"{v:.0f}", ha="center", fontsize=7)
    for xi, v in zip(x + 0.2, vc):
        ax.text(xi, v + 0.4, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x, NAMES[:n])
    ax.set_ylim(0, 36)
    ax.set_title(f"{n}人で回す（休みなし、作りどおり）")
axes[0].set_ylabel("1年の当番の回数")
axes[0].legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
save(fig, "a1661_counts_no_absence.png", SRC)

# ---- 図2：10人・休みなしの人×曜日（2つの決まり）----
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, rule, ttl in ((axes[0], "send", "次の営業日に送る（既定）"), (axes[1], "cal", "暦の上で札を進める")):
    m = np.array([det[f"base_n10_{rule}"]["weekday"][NAMES[i]] for i in range(10)])
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=26, aspect="auto")
    for i in range(10):
        for w in range(5):
            ax.text(w, i, str(m[i, w]), ha="center", va="center", fontsize=8, color="white" if m[i, w] > 15 else INK)
    ax.set_xticks(range(5), WD)
    ax.set_yticks(range(10), NAMES[:10])
    ax.set_title(ttl)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
fig.colorbar(im, ax=axes, shrink=0.8, label="1年の回数")
fig.suptitle("10人で回したときの、人ごと・曜日ごとの回数（休みなし、作りどおり）", y=1.0)
save(fig, "a1661_weekday_n10.png", SRC)

# ---- 図3：休み4% での回数の差（いちばん多い人−少ない人）と曜日の固まり ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ns = [7, 9, 10]
x = np.arange(3)
for ax, key, ylab, ylim, fmt in ((axes[0], "gap_mean", "1年の回数の差（回、10,000年の平均）", 9, "{:.3f}"),
                                 (axes[1], "weekday_maxshare_mean_pct", "いちばん多い曜日の割合（%、平均）", 100, "{:.2f}")):
    vs = [sim[f"n{n}_send"][key] for n in ns]
    vc = [sim[f"n{n}_cal"][key] for n in ns]
    ax.bar(x - 0.2, vs, 0.4, color=BLUE, label="次の営業日に送る（既定）")
    ax.bar(x + 0.2, vc, 0.4, color=ORANGE, label="暦の上で札を進める")
    for xi, v in zip(x - 0.2, vs):
        ax.text(xi, v + ylim * 0.012, fmt.format(v), ha="center", fontsize=7.5)
    for xi, v in zip(x + 0.2, vc):
        ax.text(xi, v + ylim * 0.012, fmt.format(v), ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"{n}人" for n in ns])
    ax.set_ylim(0, ylim)
    ax.set_ylabel(ylab)
axes[0].set_title("1年の回数の差")
axes[1].set_title("人ごとの曜日の固まり")
axes[1].axhline(20, color=INK, lw=0.8, ls=":", label="5曜日に均等なら20%")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("休み4%（10,000年）で、休業日の扱いを比べる", y=1.02)
save(fig, "a1661_gap_weekday_absent.png", SRC)

print(json.dumps({"field_check": {k: v for k, v in field_check.items() if k != "holidays"}, "time": round(time.time() - T0, 1)}, ensure_ascii=False))
