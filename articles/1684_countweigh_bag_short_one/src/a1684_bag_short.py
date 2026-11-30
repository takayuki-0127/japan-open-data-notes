"""1684 1袋100個の袋で1個足りない袋を重さで見分けられるか。見逃しと空振りは容器のあるなしでどれだけ違うか（重さで数える個数）"""
import json, time
from math import erf, sqrt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, read, metrics, save,
                    DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, SD_A, U_TOTAL, U_SAMPLE)

NO = 1684
BAGS = 10_000
SHORT = 500            # 1〜500番目の袋を99個にする（乱数で選ばない）
FULL_N, M = 100, 10
BAG_LABEL, BAG_SD = 3.0, 0.3
TARE_LABEL = 500.0
SRC = "出典：架空の工場の部品A（作成者が置いた共通の場 種1677、場面の乱数 種1684・袋10,000袋）"
t0 = time.time()

field = make_field()
check = field_check(field)
assert check == FIELD_EXPECTED, check
lots, tares = field["lots_a"], field["tares"]


def r4(x):
    return float(np.round(x, 4))


def rhu(x):
    """小数第1位で四捨五入した整数（ちょうど半分は上へ）"""
    return np.floor(np.asarray(x) + 0.5).astype(np.int64)


# ---- 袋10,000袋を1袋ずつ：ロット → n個の重さ → 見本10個の位置 → 袋の重さ → 容器（この順に引く） ----
rng = np.random.default_rng(NO)
rec = {k: [] for k in ["bag", "lot", "n_true", "mu", "items_g", "sample_true_g", "bag_z", "container"]}
for i in range(BAGS):
    k = int(rng.integers(0, 20))
    n = FULL_N - 1 if i < SHORT else FULL_N
    w = rng.normal(lots[k], SD_A, n)
    idx = rng.choice(n, M, replace=False)
    z = float(rng.standard_normal())          # 袋の重さ＝3.0＋0.3×z
    c = int(rng.integers(0, 100))
    for key, v in zip(rec, [i + 1, k + 1, n, float(lots[k]), float(w.sum()), float(w[idx].sum()), z, c + 1]):
        rec[key].append(v)
df = pd.DataFrame(rec)
mu = df["mu"].values
n_true = df["n_true"].values
is_short = n_true < FULL_N
samp_unit = read(df["sample_true_g"].values, U_SAMPLE) / M


def judge(bag_sd=BAG_SD, container="none", unit="mu"):
    """container: none（容器なし）・label（表示500gを引く）・each（容器ごとに1gで量った重さを引く）
    ・label_mean500（レビューで足した確かめ：容器100個の重さを、散らばりはそのままに平均が500gになるようずらし、表示500gを引く）"""
    bag = BAG_LABEL + bag_sd * df["bag_z"].values
    gross = df["items_g"].values + bag
    if container == "none":
        tare_sub = 0.0
    else:
        tw = tares[df["container"].values - 1]
        if container == "label_mean500":
            tw = tw + (TARE_LABEL - float(tares.mean()))
        gross = gross + tw
        tare_sub = TARE_LABEL if container in ("label", "label_mean500") else read(tw, U_TOTAL)
    tr = read(gross, U_TOTAL)
    u = mu if unit == "mu" else samp_unit
    est = (tr - tare_sub - BAG_LABEL) / u
    cnt = rhu(est)
    flag = cnt <= FULL_N - 1
    miss = float((~flag[is_short]).mean())
    fa = float(flag[~is_short].mean())
    prec = float(is_short[flag].mean()) if flag.any() else float("nan")
    return {"container": container, "unit": unit, "bag_sd": bag_sd,
            "miss_rate": r4(miss), "missed_bags": int((~flag[is_short]).sum()),
            "false_alarm_rate": r4(fa), "false_alarm_bags": int(flag[~is_short].sum()),
            "flagged_bags": int(flag.sum()), "share_true_short_among_flagged": r4(prec),
            "full_exact100_rate": r4(float((cnt[~is_short] == 100).mean())),
            "short_exact99_rate": r4(float((cnt[is_short] == 99).mean())),
            "est_mean_full": r4(est[~is_short].mean()), "est_sd_full": r4(est[~is_short].std(ddof=1)),
            "est_mean_short": r4(est[is_short].mean()), "est_sd_short": r4(est[is_short].std(ddof=1)),
            "dev_full_q05": r4(np.quantile(cnt[~is_short] - 100, 0.05)), "dev_full_q95": r4(np.quantile(cnt[~is_short] - 100, 0.95))}, est, cnt


conds = []
keep = {}
for cont in ["none", "label"]:
    for unit in ["mu", "sample10"]:
        res, est, cnt = judge(container=cont, unit=unit)
        conds.append({"kind": "main", **res})
        keep[(cont, unit)] = (est, cnt)
for cont in ["each"]:
    for unit in ["mu", "sample10"]:
        res, _, _ = judge(container=cont, unit=unit)
        conds.append({"kind": "check_container_each", **res})
for cont in ["none", "label"]:
    res, _, _ = judge(bag_sd=0.6, container=cont, unit="mu")
    conds.append({"kind": "check_bag_sd_0.6", **res})
    res, _, _ = judge(bag_sd=0.0, container=cont, unit="mu")
    conds.append({"kind": "check_bag_sd_0", **res})
# レビューで足した確かめ：容器の平均を表示の500gにそろえたとき（同じ袋・同じ容器の番号）
for unit in ["mu", "sample10"]:
    res, _, _ = judge(container="label_mean500", unit=unit)
    conds.append({"kind": "check_container_mean500", **res})
conds = pd.DataFrame(conds)
conds.to_csv(RES / "conditions.csv", index=False)

# 式からの目安（μ を使うとき、1個分＝μ。袋の中身の個体差・袋の重さ・1gの丸め・容器の差を二乗で足す）
mbar = float(lots.mean())
sd_none = sqrt(FULL_N * SD_A ** 2 + BAG_SD ** 2 + 1 / 12) / mbar
sd_cont = sqrt(FULL_N * SD_A ** 2 + BAG_SD ** 2 + 1 / 12 + float(tares.std(ddof=1)) ** 2) / mbar
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
tare_bias = (float(tares.mean()) - TARE_LABEL) / mbar
formula = {"sd_pieces_no_container": r4(sd_none), "sd_pieces_with_container": r4(sd_cont),
           "tare_mean_minus_label_in_pieces": r4(tare_bias),
           "miss_approx_no_container": r4(1 - Phi((99.5 - 99) / sd_none)),
           "false_alarm_approx_no_container": r4(Phi((99.5 - 100) / sd_none)),
           "miss_approx_with_container": r4(1 - Phi((99.5 - 99 - tare_bias) / sd_cont)),
           "false_alarm_approx_with_container": r4(Phi((99.5 - 100 - tare_bias) / sd_cont)),
           "miss_approx_with_container_mean500": r4(1 - Phi((99.5 - 99) / sd_cont)),
           "false_alarm_approx_with_container_mean500": r4(Phi((99.5 - 100) / sd_cont))}

# 出した個数の分布（主な4通り）
rows = []
for (cont, unit), (est, cnt) in keep.items():
    for grp, msk in [("full100", ~is_short), ("short99", is_short)]:
        vals, cts = np.unique(cnt[msk], return_counts=True)
        for v, ct in zip(vals, cts):
            rows.append({"container": cont, "unit": unit, "group": grp, "count": int(v), "bags": int(ct)})
pd.DataFrame(rows).to_csv(RES / "count_dist.csv", index=False)

# data：袋ごと
e_n, c_n = keep[("none", "mu")]
e_l, c_l = keep[("label", "mu")]
dout = df.copy()
dout["count_no_container_mu"] = c_n
dout["count_container_label_mu"] = c_l
dout.drop(columns=["mu"]).round(6).to_csv(DATA / "bags.csv", index=False)
pd.DataFrame({"container": np.arange(1, 101), "true_g": tares.round(6)}).to_csv(DATA / "field_containers.csv", index=False)

cm = conds[conds["kind"] == "main"].set_index(["container", "unit"])
out = {"no": NO, "field_check": check, "field_check_ok": True,
       "settings": {"bags": BAGS, "short_bags": SHORT, "short_bags_rule": "1〜500番目の袋を99個", "full_n": FULL_N,
                    "sample_m": M, "sd_individual": SD_A, "bag_label_g": BAG_LABEL, "bag_sd_g": BAG_SD,
                    "tare_label_g": TARE_LABEL, "total_unit_g": U_TOTAL, "sample_unit_g": U_SAMPLE,
                    "short_rule": "出した個数が99以下", "field_seed": 1677, "scene_seed": NO},
       "main": {f"{c}_{u}": cm.loc[(c, u)].drop("kind").to_dict() for c, u in cm.index},
       "formula_approx": formula,
       "tares_mean_g": round(float(tares.mean()), 4), "tares_sd_ddof1_g": round(float(tares.std(ddof=1)), 4),
       "checks": conds[conds["kind"] != "main"].to_dict(orient="records")}

# ---- 図 ----
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=False)
for ax, cont, ttl in [(axes[0], "none", "容器なし"), (axes[1], "label", "容器あり（表示500gを引く）")]:
    est = keep[(cont, "mu")][0]
    bins = np.arange(84, 116.01, 0.5) if cont == "label" else np.arange(96, 103.01, 0.25)
    hf, _ = np.histogram(est[~is_short], bins=bins)
    hs, _ = np.histogram(est[is_short], bins=bins)
    hf = hf / (~is_short).sum() * 100
    hs = hs / is_short.sum() * 100
    w = bins[1] - bins[0]
    ax.bar(bins[:-1] + w / 2, hf, width=w * 0.95, color=BLUE, alpha=0.7, label="100個の袋（9,500袋）")
    ax.bar(bins[:-1] + w / 2, hs, width=w * 0.95, color=ORANGE, alpha=0.7, label="99個の袋（500袋）")
    ax.axvline(99.5, color=INK, lw=1, ls="--")
    ax.set_xlabel("重さから出した個数（丸める前）")
    ax.set_title(ttl, fontsize=11)
    ax.set_ylim(0, max(hf.max(), hs.max()) * 1.12)
axes[0].set_ylabel("袋の割合（それぞれの袋の中で、%）")
axes[0].legend(fontsize=8, frameon=False, loc="upper left")
axes[1].text(99.7, axes[1].get_ylim()[1] * 0.92, "99.5未満を\n「足りない」", fontsize=8)
fig.suptitle("1個の重さにロットの本当の平均を使ったときの、袋ごとの個数（10,000袋）", fontsize=12, y=1.05)
save(fig, "a1684_est_hist.png", SRC)

labs = ["容器なし\n本当の平均", "容器なし\n見本10個", "容器あり\n本当の平均", "容器あり\n見本10個"]
keys = [("none", "mu"), ("none", "sample10"), ("label", "mu"), ("label", "sample10")]
miss = [cm.loc[k, "miss_rate"] * 100 for k in keys]
fa = [cm.loc[k, "false_alarm_rate"] * 100 for k in keys]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
xx = np.arange(4)
ax.bar(xx - 0.2, miss, 0.4, color=ORANGE, label="見逃し（99個の袋のうち）")
ax.bar(xx + 0.2, fa, 0.4, color=BLUE, label="空振り（100個の袋のうち）")
for i in range(4):
    ax.text(i - 0.2, miss[i] + 1, f"{miss[i]:.4g}%", ha="center", fontsize=8)
    ax.text(i + 0.2, fa[i] + 1, f"{fa[i]:.4g}%", ha="center", fontsize=8)
ax.set_xticks(xx, labs, fontsize=9)
ax.set_ylim(0, max(max(miss), max(fa)) * 1.18 + 2)
ax.set_ylabel("割合（%）")
ax.set_title("1個足りない袋の見逃しと空振り（1個の重さの決め方×容器）")
ax.legend(fontsize=8.5, frameon=False)
save(fig, "a1684_miss_fa.png", SRC)

chk = [("容器なし\n（主）", conds[(conds.kind == "main") & (conds.container == "none") & (conds.unit == "mu")].iloc[0]),
       ("容器あり\n表示500g（主）", conds[(conds.kind == "main") & (conds.container == "label") & (conds.unit == "mu")].iloc[0]),
       ("容器あり\n容器ごとに量る", conds[(conds.kind == "check_container_each") & (conds.unit == "mu")].iloc[0]),
       ("容器なし\n袋の差0.6g", conds[(conds.kind == "check_bag_sd_0.6") & (conds.container == "none")].iloc[0]),
       ("容器なし\n袋の差0g", conds[(conds.kind == "check_bag_sd_0") & (conds.container == "none")].iloc[0])]
fig, ax = plt.subplots(figsize=(8.2, 4.2))
xx = np.arange(len(chk))
mv = [r["miss_rate"] * 100 for _, r in chk]
fv = [r["false_alarm_rate"] * 100 for _, r in chk]
ax.bar(xx - 0.2, mv, 0.4, color=ORANGE, label="見逃し")
ax.bar(xx + 0.2, fv, 0.4, color=BLUE, label="空振り")
for i in range(len(chk)):
    ax.text(i - 0.2, mv[i] + 1, f"{mv[i]:.4g}%", ha="center", fontsize=8)
    ax.text(i + 0.2, fv[i] + 1, f"{fv[i]:.4g}%", ha="center", fontsize=8)
ax.set_xticks(xx, [c for c, _ in chk], fontsize=8.5)
ax.set_ylim(0, max(max(mv), max(fv)) * 1.18 + 2)
ax.set_ylabel("割合（%）")
ax.set_title("確かめ：容器の引き方と袋の重さの差を変える（1個の重さは本当の平均）")
ax.legend(fontsize=8.5, frameon=False)
save(fig, "a1684_check.png", SRC)

with open(RES / "a1684_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(conds.drop(columns=["dev_full_q05"]).to_string())
print(json.dumps(formula, ensure_ascii=False, indent=1))
print(f"{time.time() - t0:.1f}s")
