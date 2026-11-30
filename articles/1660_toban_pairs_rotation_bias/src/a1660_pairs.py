"""A1660 9人を2人1組で順に回すと、同じ2人が組む回数はどれだけ偏り、一度も組まない2人はどれだけいるのか。
企画72の共通の場（架空の職場の当番、A〜I の9人、1日2人）。共通の場の乱数は seed 1653、くり返しは seed 1660"""
import time, json
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED_FIELD, SEED = 1653, 1660
SRC = "出典：架空の職場の当番（作成者が置いた決まりと乱数、共通の場 seed 1653、くり返し seed 1660）"
NAMES = list("ABCDEFGHIJ")
N_YEARS = 10_000

HOL = sorted([5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)] + [129, 130] + [258, 259, 260])
BUS = [d for d in range(1, 261) if d not in HOL]
BIDX = np.array(BUS) - 1
assert len(BUS) == 250


def qlow(x, q):
    s = np.sort(np.asarray(x))
    k = int(np.ceil(q * len(s) - 1e-9)) - 1
    return s[max(k, 0)].item()


def rotate_pairs(mask, n):
    """札の人から順に、休んでいない最初の2人を組にし、札は2人目の次へ。返り値：組の一覧（営業日ごと、組めない日は None）"""
    tok = 0
    out = []
    for d in BUS:
        a = mask[d - 1]
        got = []
        for k in range(n):
            p = (tok + k) % n
            if not (a >> p) & 1:
                got.append(p)
                if len(got) == 2:
                    break
        if len(got) < 2:
            out.append(None)          # 2人そろわない日：組なし（札は動かさない）
            continue
        tok = (got[1] + 1) % n
        out.append((min(got), max(got)))
    return out


def lottery_pairs(absent, keys, n):
    """休んでいない人から2人を同じ割合で選ぶ：休んでいない人のうち、乱数の小さい2人"""
    k = np.where(absent[BIDX], np.inf, keys[BIDX])
    o = np.argsort(k, axis=1, kind="stable")[:, :2]
    ok = np.isfinite(np.take_along_axis(k, o, 1)).all(1)
    i, j = o.min(1), o.max(1)
    return i, j, ok


def dist(i, j, n):
    d = abs(i - j)
    return min(d, n - d)


def pair_matrix_from_list(lst, n):
    m = np.zeros((n, n), int)
    for pr in lst:
        if pr is not None:
            m[pr] += 1
    return m


def summarize(mats, n, nodays):
    """mats：年×n×n（上三角に組の回数）"""
    iu = np.triu_indices(n, 1)
    pc = mats[:, iu[0], iu[1]]                      # 年×組
    person = mats.sum(2) + mats.sum(1)              # 年×人
    dd = np.array([dist(i, j, n) for i, j in zip(*iu)])
    zero = (pc == 0).sum(1)
    out = {"n": n, "pairs": int(len(dd)), "mean_per_pair": float(pc.sum(1).mean() / len(dd)),
           "never_pairs_mean": float(zero.mean()), "never_pairs_q10_50_90": [qlow(zero, q) for q in (.1, .5, .9)],
           "never_share_mean_pct": float(zero.mean() / len(dd) * 100),
           "max_pair_mean": float(pc.max(1).mean()), "max_pair_q10_50_90": [qlow(pc.max(1), q) for q in (.1, .5, .9)],
           "max_over_meanpair_mean": float((pc.max(1) / (pc.sum(1) / len(dd))).mean()),
           "pair_gap_mean": float((pc.max(1) - pc.min(1)).mean()),
           "person_count_mean": float(person.mean()), "person_gap_mean": float((person.max(1) - person.min(1)).mean()),
           "no_pair_days_total": int(nodays),
           "by_distance": {}}
    for d in sorted(set(dd)):
        sel = dd == d
        out["by_distance"][int(d)] = {"pairs": int(sel.sum()), "mean_count": float(pc[:, sel].mean()),
                                      "share_of_days_pct": float(pc[:, sel].sum(1).mean() / pc.sum(1).mean() * 100),
                                      "never_mean": float((pc[:, sel] == 0).sum(1).mean())}
    return out


# ---- 共通の場の例の1年（seed 1653、A〜I の列）----
rng0 = np.random.default_rng(SEED_FIELD)
absent0 = rng0.random((260, 10)) < 0.04
field_check = {"absent_total_260x10": int(absent0.sum()), "absent_business_AtoI": int(absent0[BIDX, :9].sum()),
               "expected": [132, 118], "rng_lib_version": np.__version__}
mask0 = (absent0[:, :9] @ (1 << np.arange(9))).tolist()
ex_list = rotate_pairs(mask0, 9)
pd.DataFrame([{"day": d, "week": (d - 1) // 5 + 1, "pair": (NAMES[p[0]] + NAMES[p[1]]) if p else "",
               "absent": "".join(NAMES[i] for i in range(9) if absent0[d - 1, i])} for d, p in zip(BUS, ex_list)]
             ).to_csv(DATA / "example_year_pairs.csv", index=False)
ex_m = pair_matrix_from_list(ex_list, 9)
ex_sum = summarize(ex_m[None], 9, sum(p is None for p in ex_list))
ex_pairs = {NAMES[i] + NAMES[j]: int(ex_m[i, j]) for i, j in combinations(range(9), 2)}

# ---- 休みなし（作りどおり）----
det = {}
for n in (7, 9, 10):
    lst = rotate_pairs([0] * 260, n)
    m = pair_matrix_from_list(lst, n)
    det[n] = summarize(m[None], n, 0)
    det[n]["pairs_nonzero"] = {NAMES[i] + NAMES[j]: int(m[i, j]) for i, j in combinations(range(n), 2) if m[i, j]}

# ---- くり返し：10,000年（seed 1660）。人数ごとに乱数を作り直す。年ごとに休みの表→くじの順に引く ----
sim = {}
mats_keep = {}
for n, rates in ((9, (0.02, 0.04, 0.08)), (7, (0.04,)), (10, (0.04,))):
    rng = np.random.default_rng(SEED)
    bits = 1 << np.arange(n)
    rot = {r: np.zeros((N_YEARS, n, n), np.int16) for r in rates}
    lot = {r: np.zeros((N_YEARS, n, n), np.int16) for r in rates}
    nd_rot = {r: 0 for r in rates}
    nd_lot = {r: 0 for r in rates}
    for y in range(N_YEARS):
        u = rng.random((260, n))
        keys = rng.random((260, n))
        for r in rates:
            ab = u < r
            lst = rotate_pairs((ab @ bits).tolist(), n)
            for pr in lst:
                if pr is None:
                    nd_rot[r] += 1
                else:
                    rot[r][y][pr] += 1
            i, j, ok = lottery_pairs(ab, keys, n)
            nd_lot[r] += int((~ok).sum())
            np.add.at(lot[r][y], (i[ok], j[ok]), 1)
    for r in rates:
        sim[f"n{n}_abs{int(r * 100)}_rotation"] = summarize(rot[r].astype(int), n, nd_rot[r])
        sim[f"n{n}_abs{int(r * 100)}_lottery"] = summarize(lot[r].astype(int), n, nd_lot[r])
    mats_keep[n] = (rot[0.04].astype(int), lot[0.04].astype(int))

# 組ごとの平均（9人・休み4%）
rot9, lot9 = mats_keep[9]
rows = []
for i, j in combinations(range(9), 2):
    rows.append({"pair": NAMES[i] + NAMES[j], "distance": dist(i, j, 9),
                 "rotation_no_absence": int(det[9]["pairs_nonzero"].get(NAMES[i] + NAMES[j], 0)),
                 "rotation_mean": rot9[:, i, j].mean(), "rotation_zero_share_pct": (rot9[:, i, j] == 0).mean() * 100,
                 "lottery_mean": lot9[:, i, j].mean(), "lottery_zero_share_pct": (lot9[:, i, j] == 0).mean() * 100})
pd.DataFrame(rows).to_csv(RES / "by_pair_n9.csv", index=False)
iu = np.triu_indices(9, 1)
yr = pd.DataFrame({"year": np.arange(1, N_YEARS + 1),
                   "rotation_never_pairs": (rot9[:, iu[0], iu[1]] == 0).sum(1),
                   "rotation_max_pair": rot9[:, iu[0], iu[1]].max(1),
                   "lottery_never_pairs": (lot9[:, iu[0], iu[1]] == 0).sum(1),
                   "lottery_max_pair": lot9[:, iu[0], iu[1]].max(1)})
yr.to_csv(DATA / "sim_years_n9.csv", index=False)

rob = []
for k, s in sim.items():
    rob.append({"config": k, "n": s["n"], "pairs": s["pairs"], "mean_per_pair": s["mean_per_pair"],
                "never_pairs_mean": s["never_pairs_mean"], "never_share_mean_pct": s["never_share_mean_pct"],
                "max_pair_mean": s["max_pair_mean"], "max_over_meanpair_mean": s["max_over_meanpair_mean"],
                "adjacent_share_of_days_pct": s["by_distance"][1]["share_of_days_pct"],
                "person_gap_mean": s["person_gap_mean"], "no_pair_days_total": s["no_pair_days_total"]})
pd.DataFrame(rob).to_csv(RES / "robust.csv", index=False)

main = {"field_check": field_check, "holidays": HOL, "n_years": N_YEARS,
        "example_year_seed1653": {"summary": ex_sum, "pairs": ex_pairs}, "no_absence": det, "sim": sim}
(RES / "a1660_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1))

# ---- 図1：9人・休み4% の組ごとの回数（平均）----
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, mats, ttl in ((axes[0], rot9, "順に回す（札の順に2人ずつ）"), (axes[1], lot9, "くじ（休んでいない人から2人）")):
    mm = mats.mean(0)
    full = np.full((9, 9), np.nan)
    for i, j in combinations(range(9), 2):
        full[j, i] = mm[i, j]
    im = ax.imshow(full, cmap="Blues", vmin=0, vmax=30)
    for i, j in combinations(range(9), 2):
        v = mm[i, j]
        ax.text(i, j, f"{v:.3f}", ha="center", va="center", fontsize=5.8, color="white" if v > 18 else INK)
    ax.set_xticks(range(9), NAMES[:9])
    ax.set_yticks(range(9), NAMES[:9])
    ax.set_title(ttl)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
fig.colorbar(im, ax=axes, shrink=0.75, label="1年に同じ2人が組む回数（10,000年の平均）")
fig.suptitle("9人を1日2人で回した1年（休み4%）：組ごとの回数", y=0.98)
save(fig, "a1660_pair_heatmap.png", SRC)

# ---- 図2：札の順で何人離れた2人か（距離）ごとの1組あたりの回数 ----
s_r, s_l, s_d = sim["n9_abs4_rotation"], sim["n9_abs4_lottery"], det[9]
ds = [1, 2, 3, 4]
x = np.arange(4)
w = 0.26
fig, ax = plt.subplots(figsize=(8, 4.2))
for off, s, c, lab in ((-w, s_d, LIGHT, "順に回す・休みなし（作りどおり）"), (0, s_r, BLUE, "順に回す・休み4%"), (w, s_l, ORANGE, "くじ・休み4%")):
    v = [s["by_distance"][d]["mean_count"] for d in ds]
    ax.bar(x + off, v, w, color=c, label=lab)
    for xi, vi in zip(x + off, v):
        ax.text(xi, vi + 0.4, f"{vi:.3f}", ha="center", fontsize=7)
ax.set_xticks(x, ["隣どうし\n（AとB など9組）", "1人あいだ\n（AとC など9組）", "2人あいだ\n（AとD など9組）", "3人あいだ\n（AとE など9組）"])
ax.set_ylim(0, 32)
ax.set_ylabel("1組が1年に組む回数（平均）")
ax.set_title("順に回すと、組むのはほぼ札の順で隣どうしだけ（9人）")
ax.legend(frameon=False, fontsize=8.5)
save(fig, "a1660_by_distance.png", SRC)

# ---- 図3：一度も組まない2人の割合（人数・決まりごと）----
fig, ax = plt.subplots(figsize=(8, 4.2))
ns = [7, 9, 10]
x = np.arange(3)
vd = [det[n]["never_share_mean_pct"] for n in ns]
vr = [sim[f"n{n}_abs4_rotation"]["never_share_mean_pct"] for n in ns]
vl = [sim[f"n{n}_abs4_lottery"]["never_share_mean_pct"] for n in ns]
for off, v, c, lab in ((-w, vd, LIGHT, "順に回す・休みなし（作りどおり）"), (0, vr, BLUE, "順に回す・休み4%"), (w, vl, ORANGE, "くじ・休み4%")):
    ax.bar(x + off, v, w, color=c, label=lab)
    for xi, vi in zip(x + off, v):
        ax.text(xi, vi + 1.2, f"{vi:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(x, [f"{n}人（組は{n * (n - 1) // 2}通り）" for n in ns])
ax.set_ylim(0, 100)
ax.set_ylabel("1年に一度も組まない2人の割合（%）")
ax.set_title("1年に一度も組まない2人の割合（10,000年の平均）")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "a1660_never_paired.png", SRC)

print(json.dumps({"field_check": field_check, "time": round(time.time() - T0, 1)}, ensure_ascii=False))
