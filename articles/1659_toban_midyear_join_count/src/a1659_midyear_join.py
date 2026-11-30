"""A1659 年の途中から入った人を入った日から順番に入れると、1年の回数を人どうしで比べたとき何がずれ、
入ってからの日数で割ると何が残るのか。企画72の共通の場（架空の職場の当番、A〜I の9人、第27週の月曜から J）。
共通の場の乱数は seed 1653、くり返しは seed 1659"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED_FIELD, SEED = 1653, 1659
SRC = "出典：架空の職場の当番（作成者が置いた決まりと乱数、共通の場 seed 1653、くり返し seed 1659）"
NAMES = list("ABCDEFGHIJ")
WD = ["月", "火", "水", "木", "金"]
N_YEARS = 10_000
P_ABS = 0.04

# ---- 共通の場：暦（52週×月〜金＝260日）と休業日10日 ----
HOL = sorted([5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)] + [5 * 25 + 4, 5 * 25 + 5] + [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5])
BUS = [d for d in range(1, 261) if d not in HOL]
BUS_WD = [(d, (d - 1) % 5) for d in BUS]
assert len(HOL) == 10 and len(BUS) == 250
JOIN = 5 * 26 + 1                       # 第27週の月曜＝日131
BITS = 1 << np.arange(10)


def qlow(x, q):
    """小さい順に並べて、累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x))
    k = int(np.ceil(q * len(s) - 1e-9)) - 1
    return s[max(k, 0)].item()


def run_year(mask, join, mode):
    """「飛ばす」決まりで1年回す。join=None なら A〜I の9人のまま。
    mode='after'：J を札の順番の I の次に入れる（札は今の人を指したまま）
    mode='now'  ：入った日に J をまず当てる（輪の中では札の人の前に入れ、J のあとは札を持っていた人に戻る）
    返り値：人×曜日の回数（入る日より前／入った日から）、当番なしの日数"""
    order = list(range(9))
    tok = 0
    pre = np.zeros((10, 5), int)
    post = np.zeros((10, 5), int)
    none = 0
    jd = join if join is not None else JOIN   # 9人のままでも、比べるために同じ日で前後を分ける
    for d, wd in BUS_WD:
        if join is not None and d == join:
            if mode == "after":
                order.insert(9, 9)
            else:
                order.insert(tok, 9)
        m = len(order)
        a = mask[d - 1]
        for k in range(m):
            p = order[(tok + k) % m]
            if not (a >> p) & 1:
                break
        else:
            none += 1
            continue
        tok = (tok + k + 1) % m
        (pre if d < jd else post)[p, wd] += 1
    return pre, post, none


CONFIGS = [  # 名前, 休む割合, 入る日, 入れ方
    ("base", 0.04, JOIN, "after"),
    ("now", 0.04, JOIN, "now"),
    ("join_w14", 0.04, 5 * 13 + 1, "after"),
    ("join_w39", 0.04, 5 * 38 + 1, "after"),
    ("abs_2pct", 0.02, JOIN, "after"),
    ("abs_8pct", 0.08, JOIN, "after"),
    ("nojoin9", 0.04, None, "after"),
]


def summarize(pre, post, none, join):
    """pre・post：年×人×曜日。指標をまとめる"""
    jd = join if join is not None else JOIN
    full = pre.sum(2) + post.sum(2)                 # 年×人
    dj = sum(1 for d in BUS if d >= jd)             # J が入ってからの営業日
    others = full[:, :9].mean(1)
    others_post = post[:, :9].sum(2).mean(1)
    out = {"join_day": join, "j_business_days": dj, "no_duty_days_total": int(none),
           "mean_count": {NAMES[i]: float(full[:, i].mean()) for i in range(10)},
           "others_mean_count": float(others.mean()),
           "others_post_mean_count": float(others_post.mean())}
    if join is not None:
        J = full[:, 9]
        out.update({
            "j_count_mean": float(J.mean()),
            "j_count_q10_50_90": [qlow(J, .1), qlow(J, .5), qlow(J, .9)],
            "ratio_j_to_others_count_mean": float((J / others).mean()),
            "j_rate_per_day": float((J / dj).mean()),
            "others_rate_per_day_fullyear": float((others / 250).mean()),
            "ratio_j_rate_to_others_rate_mean": float(((J / dj) / (others / 250)).mean()),
            "ratio_j_rate_to_others_rate_q10_50_90": [float(qlow((J / dj) / (others / 250), q)) for q in (.1, .5, .9)],
            "others_rate_per_day_sameperiod": float((others_post / dj).mean()),
            "ratio_j_to_others_sameperiod_mean": float((J / others_post).mean()),
            "ratio_j_to_others_sameperiod_q10_50_90": [float(qlow(J / others_post, q)) for q in (.1, .5, .9)],
            "gap_all10_mean": float((full.max(1) - full.min(1)).mean()),
            "gap_all10_q10_50_90": [qlow(full.max(1) - full.min(1), q) for q in (.1, .5, .9)],
            "max_over_total_div10_mean": float((full.max(1) / (full.sum(1) / 10)).mean()),
        })
    g9 = full[:, :9].max(1) - full[:, :9].min(1)
    out["gap_AtoI_mean"] = float(g9.mean())
    out["gap_AtoI_q10_50_90"] = [qlow(g9, q) for q in (.1, .5, .9)]
    # 曜日の固まり：人ごとに、いちばん多い曜日の回数÷その期間の回数（人と年で平均）
    def share(arr, people):
        s = arr[:, people, :]
        tot = s.sum(2)
        ok = tot > 0
        return float((s.max(2)[ok] / tot[ok]).mean())
    out["weekday_maxshare_pre_AtoI"] = share(pre, list(range(9)))
    out["weekday_maxshare_post_AtoI"] = share(post, list(range(9)))
    if join is not None:
        out["weekday_maxshare_post_J"] = share(post, [9])
        out["weekday_maxshare_post_all10"] = share(post, list(range(10)))
    return out


# ---- 共通の場の例の1年（seed 1653）----
rng0 = np.random.default_rng(SEED_FIELD)
absent0 = rng0.random((260, 10)) < 0.04
bus_idx = np.array(BUS) - 1
field_check = {"absent_total_260x10": int(absent0.sum()), "absent_business_AtoI": int(absent0[bus_idx, :9].sum()),
               "expected": [132, 118], "rng_lib_version": np.__version__}
mask0 = (absent0 @ BITS).tolist()

# 例の1年の当番を1日ずつ書き出す（base の決まり）
rows = []
order, tok = list(range(9)), 0
for d, wd in BUS_WD:
    if d == JOIN:
        order.insert(9, 9)
    m = len(order)
    a = mask0[d - 1]
    for k in range(m):
        p = order[(tok + k) % m]
        if not (a >> p) & 1:
            break
    skipped = "".join(NAMES[order[(tok + j) % m]] for j in range(k))
    tok = (tok + k + 1) % m
    rows.append({"day": d, "week": (d - 1) // 5 + 1, "weekday": WD[wd], "people": m, "duty": NAMES[p], "skipped_absent": skipped})
ex = pd.DataFrame(rows)
ex.to_csv(DATA / "example_year_duty.csv", index=False)
pd.DataFrame(absent0[bus_idx].astype(int), columns=NAMES).assign(day=BUS)[["day"] + NAMES].to_csv(DATA / "example_year_absent.csv", index=False)
pre0, post0, _ = run_year(mask0, JOIN, "after")
example = {"count": {NAMES[i]: int(pre0[i].sum() + post0[i].sum()) for i in range(10)},
           "count_post": {NAMES[i]: int(post0[i].sum()) for i in range(10)}}

# ---- 休みなし（作りどおり）----
det = {}
for name, _, join, mode in CONFIGS:
    if name.startswith("abs_"):
        continue
    pr, po, nn = run_year([0] * 260, join, mode)
    det[name] = summarize(pr[None], po[None], nn, join)
    det[name]["count"] = {NAMES[i]: int(pr[i].sum() + po[i].sum()) for i in range(10)}
    det[name]["count_post"] = {NAMES[i]: int(po[i].sum()) for i in range(10)}
    det[name]["weekday_post"] = {NAMES[i]: po[i].tolist() for i in range(10)}

# ---- くり返し：10,000年（seed 1659）。年ごとにまず休みの表を引く（10人分）。7通りは同じ表で回す ----
rng = np.random.default_rng(SEED)
store = {c[0]: (np.zeros((N_YEARS, 10, 5), np.int16), np.zeros((N_YEARS, 10, 5), np.int16), [0]) for c in CONFIGS}
per_year = []
for y in range(N_YEARS):
    u = rng.random((260, 10))
    masks = {r: ((u < r) @ BITS).tolist() for r in (0.02, 0.04, 0.08)}
    for name, r, join, mode in CONFIGS:
        pr, po, nn = run_year(masks[r], join, mode)
        store[name][0][y] = pr
        store[name][1][y] = po
        store[name][2][0] += nn
sim = {name: summarize(store[name][0].astype(int), store[name][1].astype(int), store[name][2][0], join)
       for name, _, join, _ in CONFIGS}

b_pre, b_post = store["base"][0].astype(int), store["base"][1].astype(int)
b_full = b_pre.sum(2) + b_post.sum(2)
yr = pd.DataFrame(b_full, columns=[f"count_{n}" for n in NAMES])
for i, n in enumerate(NAMES):
    yr[f"post_{n}"] = b_post[:, i].sum(1)
yr.insert(0, "year", np.arange(1, N_YEARS + 1))
yr.to_csv(DATA / "sim_years_base.csv", index=False)

# 人ごとの平均（base・now・nojoin9）
pp = []
for name in ("base", "now", "nojoin9"):
    pr, po = store[name][0].astype(int), store[name][1].astype(int)
    for i in range(10):
        pp.append({"config": name, "person": NAMES[i], "count_mean": (pr[:, i].sum(1) + po[:, i].sum(1)).mean(),
                   "count_post_mean": po[:, i].sum(1).mean(), "count_pre_mean": pr[:, i].sum(1).mean(),
                   **{f"post_{WD[w]}": po[:, i, w].mean() for w in range(5)}})
pd.DataFrame(pp).to_csv(RES / "by_person.csv", index=False)

rob = []
for name, r, join, mode in CONFIGS:
    s = sim[name]
    rob.append({"config": name, "absent_rate": r, "join_day": join if join else "", "insert": mode if join else "",
                "j_business_days": s["j_business_days"] if join else "",
                "j_count_mean": s.get("j_count_mean", ""), "others_mean_count": s["others_mean_count"],
                "ratio_j_to_others_count": s.get("ratio_j_to_others_count_mean", ""),
                "ratio_j_rate_to_others_rate": s.get("ratio_j_rate_to_others_rate_mean", ""),
                "ratio_j_to_others_sameperiod": s.get("ratio_j_to_others_sameperiod_mean", ""),
                "gap_all10_mean": s.get("gap_all10_mean", ""), "gap_AtoI_mean": s["gap_AtoI_mean"],
                "weekday_maxshare_pre_AtoI": s["weekday_maxshare_pre_AtoI"],
                "weekday_maxshare_post_AtoI": s["weekday_maxshare_post_AtoI"],
                "weekday_maxshare_post_J": s.get("weekday_maxshare_post_J", ""),
                "weekday_maxshare_post_all10": s.get("weekday_maxshare_post_all10", ""),
                "no_duty_days_total": s["no_duty_days_total"]})
pd.DataFrame(rob).to_csv(RES / "robust.csv", index=False)

main = {"field_check": field_check, "holidays": HOL, "join_day": JOIN, "n_years": N_YEARS,
        "example_year_seed1653": example, "no_absence": det, "sim": sim}
(RES / "a1659_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1))

# ---- 図1：1年の回数（人ごとの平均、base）と、入ってからの日数で割った回数 ----
bp = pd.DataFrame(pp).query("config=='base'")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
cols = [BLUE] * 9 + [ORANGE]
ax.bar(bp.person, bp.count_mean, color=cols)
for x, v in zip(bp.person, bp.count_mean):
    ax.text(x, v + 0.3, f"{v:.3f}", ha="center", fontsize=7.5)
ax.set_ylim(0, 32)
ax.set_ylabel("1年の当番の回数（10,000年の平均）")
ax.set_title("1年の回数をそのまま並べる")
ax = axes[1]
s = sim["base"]
vals = [s["others_rate_per_day_fullyear"] * 100, s["j_rate_per_day"] * 100, s["others_rate_per_day_sameperiod"] * 100]
labs = ["A〜I\n1年÷250日", "J\n入ってから÷124日", "A〜I\nJ と同じ124日"]
ax.bar(labs, vals, color=[BLUE, ORANGE, LIGHT])
for i, v in enumerate(vals):
    ax.text(i, v + 0.15, f"{v:.2f}", ha="center", fontsize=9)
ax.set_ylim(0, 13)
ax.set_ylabel("営業日100日あたりの回数")
ax.set_title("日数で割る・同じ期間で比べる")
fig.suptitle("第27週から J が入った1年（休み4%、10,000年の平均）", y=1.02)
save(fig, "a1659_counts.png", SRC)

# ---- 図2：入った日と、J の回数÷A〜I の平均（3つの比べ方）----
fig, ax = plt.subplots(figsize=(8, 4.2))
names = [("join_w14", "第14週"), ("base", "第27週"), ("join_w39", "第39週")]
x = np.arange(3)
w = 0.26
k1 = [sim[n]["ratio_j_to_others_count_mean"] for n, _ in names]
k2 = [sim[n]["ratio_j_rate_to_others_rate_mean"] for n, _ in names]
k3 = [sim[n]["ratio_j_to_others_sameperiod_mean"] for n, _ in names]
for off, k, c, lab in ((-w, k1, GRAY, "1年の回数のまま"), (0, k2, ORANGE, "入ってからの日数で割る"), (w, k3, BLUE, "同じ期間の回数で比べる")):
    ax.bar(x + off, k, w, color=c, label=lab)
    for xi, v in zip(x + off, k):
        ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=7.5)
ax.axhline(1, color=INK, lw=0.8, ls=":")
ax.set_xticks(x, [f"{lab}から入る" for _, lab in names])
ax.set_ylim(0, 1.25)
ax.set_ylabel("J ÷ A〜I の平均（10,000年の平均）")
ax.set_title("途中から入った人の回数を、どの物差しで比べるか")
ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
save(fig, "a1659_ratio_by_join.png", SRC)

# ---- 図3：曜日の固まり（いちばん多い曜日の割合）----
fig, ax = plt.subplots(figsize=(8, 4.2))
labs = ["入る前\n（9人で回す）", "入ったあと\n（10人で回す）", "比べ：入らない\n（9人のまま、同じ期間）"]
vd = [sim["base"]["weekday_maxshare_pre_AtoI"] * 100, sim["base"]["weekday_maxshare_post_all10"] * 100,
      sim["nojoin9"]["weekday_maxshare_post_AtoI"] * 100]
vn = [det["base"]["weekday_maxshare_pre_AtoI"] * 100, det["base"]["weekday_maxshare_post_all10"] * 100,
      det["nojoin9"]["weekday_maxshare_post_AtoI"] * 100]
x = np.arange(3)
ax.bar(x - 0.18, vn, 0.36, color=LIGHT, label="休みなし（作りどおり）")
ax.bar(x + 0.18, vd, 0.36, color=BLUE, label="休み4%（10,000年の平均）")
for xi, v in zip(x - 0.18, vn):
    ax.text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=8)
for xi, v in zip(x + 0.18, vd):
    ax.text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=8)
ax.axhline(20, color=INK, lw=0.8, ls=":", label="5曜日に均等なら20%")
ax.set_xticks(x, labs)
ax.set_ylim(0, 100)
ax.set_ylabel("人ごとの、いちばん多い曜日の割合（%）")
ax.set_title("10人になると、同じ人が同じ曜日に当たりやすくなる")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1659_weekday.png", SRC)

print(json.dumps({"field_check": field_check, "time": round(time.time() - T0, 1)}, ensure_ascii=False))
