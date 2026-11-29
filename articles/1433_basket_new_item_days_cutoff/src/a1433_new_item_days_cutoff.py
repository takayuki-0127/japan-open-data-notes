"""1433 売り始めて日の浅い商品の組は、同じ期間の件数の足切りでどれだけ上位から消えるか（架空のかご、seed 1433）"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN

T0 = time.time()
SEED = 1433
SRC = "出典：架空のスーパーの買い物のかご1年分（作成者が置いた売れやすさ・結びつき・売り始めの日からの乱数、seed 1433）"
DAYS = 365
N_OLD, N_NEW = 160, 40
N_PAIR = 12        # 種類ごとの本当の組（前からある商品どうし／売り始めた商品と前からある商品）
MIN_CO = 10        # 1年分で数えるときの一緒に買われた件数の足切り
TOP = 20


def draw_matrix(N, p, rng):
    X = np.zeros((N, p.size), bool)
    for i, pi in enumerate(p):
        m = int(N * pi * 1.3 + 6 * np.sqrt(N * pi) + 20)
        idx = np.cumsum(rng.geometric(pi, m)) - 1
        while idx[-1] < N:
            idx = np.concatenate([idx, idx[-1] + np.cumsum(rng.geometric(pi, m))])
        X[idx[idx < N], i] = True
    return X


def simulate(per_day, dmin, dmax, L, rng):
    nI = N_OLD + N_NEW
    p = np.exp(rng.uniform(np.log(0.003), np.log(0.05), nI))
    sold = np.concatenate([np.full(N_OLD, DAYS), rng.integers(dmin, dmax + 1, N_NEW)])  # 売っていた日数
    start = DAYS - sold                                                                    # 売り始めの日
    N = DAYS * per_day
    day = np.arange(N) // per_day
    X = draw_matrix(N, p, rng)
    X &= day[:, None] >= start[None, :]
    old = rng.permutation(N_OLD)
    src_o, tgt_o = old[:N_PAIR], old[N_PAIR:2 * N_PAIR]
    tgt_n = old[2 * N_PAIR:3 * N_PAIR]
    src_n = N_OLD + rng.permutation(N_NEW)[:N_PAIR]
    for a, b in list(zip(src_o, tgt_o)) + list(zip(src_n, tgt_n)):
        rows = np.where(X[:, a])[0]
        r = np.clip(p[b] * (L - 1) / (1 - p[b]), 0, 1)
        X[rows[rng.random(rows.size) < r], b] = True
    keep = X.any(1)
    X, day = X[keep], day[keep]
    return dict(X=X, day=day, p=p, sold=sold, start=start,
                true=[(min(a, b), max(a, b)) for a, b in zip(src_o, tgt_o)] + [(min(a, b), max(a, b)) for a, b in zip(src_n, tgt_n)])


def analyse(sim):
    X, day, sold, start = sim["X"], sim["day"], sim["sold"], sim["start"]
    nI = X.shape[1]
    Xf = X.astype(np.float32)
    co = (Xf.T @ Xf).astype(np.int64)
    n = np.diag(co).astype(float)
    N = X.shape[0]
    iu, ju = np.triu_indices(nI, 1)
    c_year = co[iu, ju]
    boost_year = c_year * N / np.maximum(n[iu] * n[ju], 1)
    # 売っていた日でそろえる：2つとも売っていた日のかごだけで数える
    c_w = c_year.astype(float).copy(); boost_w = boost_year.copy()
    days_both = np.minimum(sold[iu], sold[ju]).astype(float)
    for i in range(N_OLD, nI):
        R = day >= start[i]
        Xr = Xf[R]
        cv = Xr.T @ Xr[:, i]
        nv = Xr.sum(0)
        Nr = R.sum()
        later = np.where((start[i] > start) | ((start[i] == start) & (np.arange(nI) < i)))[0]  # i のほうが遅く売り始めた相手
        a, b = np.minimum(i, later), np.maximum(i, later)
        t = a * nI - a * (a + 1) // 2 + (b - a - 1)
        c_w[t] = cv[later]
        boost_w[t] = cv[later] * Nr / np.maximum(nv[i] * nv[later], 1)
    th_w = MIN_CO * days_both / DAYS
    t_year = np.where(c_year >= MIN_CO)[0]
    t_year = t_year[np.lexsort((-c_year[t_year], -boost_year[t_year]))][:TOP]
    t_f = np.where(c_w >= MIN_CO)[0]
    t_f = t_f[np.lexsort((-c_w[t_f], -boost_w[t_f]))][:TOP]
    t_w = np.where(c_w >= th_w)[0]
    t_w = t_w[np.lexsort((-c_w[t_w], -boost_w[t_w]))][:TOP]
    tidx = np.array([a * nI - a * (a + 1) // 2 + (b - a - 1) for a, b in sim["true"]])
    assert all((iu[t], ju[t]) == pr for t, pr in zip(tidx, sim["true"]))
    old_t, new_t = tidx[:N_PAIR], tidx[N_PAIR:]
    is_new = (iu >= N_OLD) | (ju >= N_OLD)
    def kinds(tt):
        return dict(true_old=int(np.isin(tt, old_t).sum()), true_new=int(np.isin(tt, new_t).sum()),
                    false_new=int((~np.isin(tt, tidx) & is_new[tt]).sum()),
                    false_old=int((~np.isin(tt, tidx) & ~is_new[tt]).sum()))
    new_days = days_both[new_t]
    newnew = (iu >= N_OLD) & (ju >= N_OLD)
    chk = newnew & (c_w >= MIN_CO)
    infl = (boost_year[chk] / boost_w[chk]) / (DAYS / np.maximum(sold[iu[chk]], sold[ju[chk]]))
    return dict(year=kinds(t_year), fixed=kinds(t_f), window=kinds(t_w),
                newnew_infl=infl, newnew_year=int(newnew[t_year].sum()), newnew_fixed=int(newnew[t_f].sum()),
                pass_old=float((c_year[old_t] >= MIN_CO).mean()), pass_new=float((c_year[new_t] >= MIN_CO).mean()),
                pass_new_window=float((c_w[new_t] >= th_w[new_t]).mean()),
                boost_new_year=boost_year[new_t], boost_new_window=boost_w[new_t], boost_old=boost_year[old_t],
                new_days=new_days, new_pass=(c_year[new_t] >= MIN_CO), new_co=c_year[new_t],
                top_window_days=days_both[t_w], top_window_c=c_w[t_w], top_window_true=np.isin(t_w, tidx),
                N=N), (iu, ju, c_year, boost_year, c_w, boost_w, t_year, t_f, t_w, tidx, days_both)


def run(per_day, dmin, dmax, L, reps, rng, keep_arrays=False):
    outs = [analyse(simulate(per_day, dmin, dmax, L, rng))[0] for _ in range(reps)]
    m = lambda f: float(np.mean([f(o) for o in outs]))
    agg = dict(**{f"year_{k}": m(lambda o: o["year"][k]) for k in ["true_old", "true_new", "false_new", "false_old"]},
               **{f"fixed_{k}": m(lambda o: o["fixed"][k]) for k in ["true_old", "true_new", "false_new", "false_old"]},
               **{f"window_{k}": m(lambda o: o["window"][k]) for k in ["true_old", "true_new", "false_new", "false_old"]},
               newnew_year=m(lambda o: o["newnew_year"]), newnew_fixed=m(lambda o: o["newnew_fixed"]),
               pass_old=m(lambda o: o["pass_old"]), pass_new=m(lambda o: o["pass_new"]),
               pass_new_window=m(lambda o: o["pass_new_window"]))
    return agg, outs


rng = np.random.default_rng(SEED)
PER_DAY, DMIN, DMAX, L, REPS = 100, 15, 180, 3.0, 40
main, outs = run(PER_DAY, DMIN, DMAX, L, REPS, rng)
nd = np.concatenate([o["new_days"] for o in outs]); npass = np.concatenate([o["new_pass"] for o in outs])
lny = np.concatenate([o["boost_new_year"] for o in outs]); lnw = np.concatenate([o["boost_new_window"] for o in outs])
lo = np.concatenate([o["boost_old"] for o in outs])
infl = np.concatenate([o["newnew_infl"] for o in outs])
twd = np.concatenate([o["top_window_days"] for o in outs]); twc = np.concatenate([o["top_window_c"] for o in outs])
twt = np.concatenate([o["top_window_true"] for o in outs])
BINS = [(15, 60), (61, 120), (121, 180)]
by_days = {f"{a}-{b}日": dict(n=int(((nd >= a) & (nd <= b)).sum()), pass_share=round(float(npass[(nd >= a) & (nd <= b)].mean()), 4))
           for a, b in BINS}
short = twd < DAYS
pd.DataFrame(dict(days_on_sale=nd.astype(int), passes_cutoff_year=npass, boost_year=np.round(lny, 3),
                  boost_window=np.round(lnw, 3))).to_csv(DATA / "true_new_pairs_all_runs.csv", index=False)

# 1回分のデータ
rng1 = np.random.default_rng(SEED + 1)
sim1 = simulate(PER_DAY, DMIN, DMAX, L, rng1)
o1, (iu, ju, cy, ly, cw, lw, ty, tf, tw, tidx, db) = analyse(sim1)
nm = np.array([f"前からの商品{i + 1:03d}" for i in range(N_OLD)] + [f"新商品{i + 1:02d}" for i in range(N_NEW)])
rows = []
for lab, tt, cc, ll in [("1年分で数え一緒に10件以上", ty, cy, ly), ("売っていた日でそろえ一緒に10件以上", tf, cw, lw),
                        ("売っていた日でそろえ足切りも日数に合わせる", tw, cw, lw)]:
    for r, t in enumerate(tt):
        rows.append(dict(counting=lab, rank=r + 1, item_a=nm[iu[t]], item_b=nm[ju[t]], days_both_on_sale=int(db[t]),
                         together=int(cc[t]), boost=round(float(ll[t]), 3), true_pair=bool(t in set(tidx))))
pd.DataFrame(rows).to_csv(DATA / "one_run_top20.csv", index=False)
pd.DataFrame(dict(item=nm, base_prob=np.round(sim1["p"], 5), days_on_sale=sim1["sold"])).to_csv(DATA / "one_run_items.csv", index=False)

# 確かめ：売っていた日数の幅×1日のかごの数×置いた持ち上げ（27通り）
grid = []
for dmin, dmax in [(15, 60), (15, 180), (90, 300)]:
    for pdg in [50, 100, 200]:
        for Lg in [2.0, 3.0, 5.0]:
            a, _ = run(pdg, dmin, dmax, Lg, 3, rng)
            grid.append(dict(days_on_sale=f"{dmin}-{dmax}", baskets_per_day=pdg, boost_set=Lg, **a))
grid = pd.DataFrame(grid).round(3)
grid.to_csv(RES / "grid.csv", index=False)

r2 = lambda x: round(float(x), 2)
r3 = lambda x: round(float(x), 3)
res = dict(
    setting=dict(days=DAYS, baskets_per_day=PER_DAY, old_items=N_OLD, new_items=N_NEW, new_days_on_sale=[DMIN, DMAX],
                 true_pairs_old=N_PAIR, true_pairs_new=N_PAIR, boost_set=L, min_together_year=MIN_CO, top=TOP, reps=REPS,
                 window_cutoff="10×（2つとも売っていた日数÷365）件以上"),
    newnew_year_boost_check=dict(pairs=int(infl.size), ratio_to_formula_median=r3(np.median(infl)),
                                ratio_to_formula_p10_p90=[r3(np.percentile(infl, 10)), r3(np.percentile(infl, 90))]),
    newnew_year_boost_note="2つとも売り始めた商品の組を1年分のかごで数えると、持ち上げは365÷（長く売っていたほうの日数）倍に出る（式どおり）",
    pass_cutoff=dict(true_old=r3(main["pass_old"]), true_new=r3(main["pass_new"]), true_new_window=r3(main["pass_new_window"]),
                     true_new_by_days=by_days),
    top20_year={k: r2(main[f"year_{k}"]) for k in ["true_old", "true_new", "false_new", "false_old"]},
    top20_fixed={k: r2(main[f"fixed_{k}"]) for k in ["true_old", "true_new", "false_new", "false_old"]},
    top20_new_new_pairs=dict(year=r2(main["newnew_year"]), fixed=r2(main["newnew_fixed"])),
    top20_window={k: r2(main[f"window_{k}"]) for k in ["true_old", "true_new", "false_new", "false_old"]},
    boost_median=dict(true_old=r3(np.median(lo)), true_new_year=r3(np.median(lny)), true_new_window=r3(np.median(lnw)),
                     ),
    window_top20_short_sale=dict(share_of_slots=r3(short.mean()), together_median_short=r2(np.median(twc[short])) if short.any() else None,
                                 true_share_short=r3(twt[short].mean()) if short.any() else None,
                                 ),
    grid=dict(year_true_new_range=[r2(grid.year_true_new.min()), r2(grid.year_true_new.max())],
              year_true_old_range=[r2(grid.year_true_old.min()), r2(grid.year_true_old.max())],
              window_true_new_range=[r2(grid.window_true_new.min()), r2(grid.window_true_new.max())],
              fixed_true_new_range=[r2(grid.fixed_true_new.min()), r2(grid.fixed_true_new.max())],
              fixed_false_new_range=[r2(grid.fixed_false_new.min()), r2(grid.fixed_false_new.max())],
              newnew_year_range=[r2(grid.newnew_year.min()), r2(grid.newnew_year.max())],
              window_false_new_range=[r2(grid.window_false_new.min()), r2(grid.window_false_new.max())],
              year_false_new_range=[r2(grid.year_false_new.min()), r2(grid.year_false_new.max())],
              pass_new_range=[r3(grid.pass_new.min()), r3(grid.pass_new.max())],
              pass_old_range=[r3(grid.pass_old.min()), r3(grid.pass_old.max())],
              cells_pass_new_lt_pass_old=int((grid.pass_new < grid.pass_old).sum()),
              pass_new_by_days={d: r3(grid[grid.days_on_sale == d].pass_new.mean()) for d in ["15-60", "15-180", "90-300"]},
              pass_old_by_days={d: r3(grid[grid.days_on_sale == d].pass_old.mean()) for d in ["15-60", "15-180", "90-300"]},
              window_false_new_by_days={d: r2(grid[grid.days_on_sale == d].window_false_new.mean()) for d in ["15-60", "15-180", "90-300"]},
              window_true_new_by_days={d: r2(grid[grid.days_on_sale == d].window_true_new.mean()) for d in ["15-60", "15-180", "90-300"]},
              year_true_new_by_days={d: r2(grid[grid.days_on_sale == d].year_true_new.mean()) for d in ["15-60", "15-180", "90-300"]}),
    one_run=dict(year=o1["year"], fixed=o1["fixed"], window=o1["window"]),
)
with open(RES / "a1433_main.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)

# 図1：足切りを越えた割合（売っていた日数ごと）
fig, ax = plt.subplots(figsize=(7.0, 4.2))
labs = ["前からある商品\nどうし（365日）"] + [f"売り始めた商品\n{a}〜{b}日" for a, b in BINS]
vals = [main["pass_old"] * 100] + [by_days[f"{a}-{b}日"]["pass_share"] * 100 for a, b in BINS]
cols = [GRAY, ORANGE, ORANGE, ORANGE]
ax.bar(range(4), vals, color=cols, width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9.5)
ax.set_xticks(range(4), labs)
ax.set_ylim(0, 100)
ax.set_ylabel("1年分で一緒に10件以上あった割合（%）")
ax.set_title("本当に結びついた組でも、売っていた日数が短いと足切りで落ちる")
save(fig, "a1433_pass_by_days.png", SRC + "\n1日100かご、本当の組は種類ごとに12組（置いた持ち上げ3）、40回")

# 図2：上位20組の中身
fig, ax = plt.subplots(figsize=(8.4, 4.4))
ks = ["true_old", "true_new", "false_new", "false_old"]
kl = ["前からある商品\nどうしの本当の組", "売り始めた商品\nの本当の組", "売り始めた商品\nの本当でない組", "前からある商品\nどうしの本当でない組"]
x = np.arange(4)
ser = [("year", BLUE, "1年分で数え、一緒に10件以上"), ("fixed", GREEN, "売っていた日でそろえ、一緒に10件以上"),
       ("window", ORANGE, "売っていた日でそろえ、足切りも日数に合わせる")]
for j, (key, col, lab) in enumerate(ser):
    v = [main[f"{key}_{k}"] for k in ks]
    ax.bar(x + (j - 1) * 0.27, v, 0.27, color=col, label=lab)
    for i in range(4):
        ax.text(x[i] + (j - 1) * 0.27, v[i] + 0.2, f"{v[i]:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(x, kl, fontsize=9)
ax.set_ylim(0, 27)
ax.set_ylabel("持ち上げの度合いの上位20組のうちの数（40回の平均）", fontsize=9.5)
ax.set_title("3つの数え方で、上位20組の中身")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "a1433_top20_kinds.png", SRC + "。本当の組は種類ごとに12組")

# 図3：確かめ
fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.2), sharey=True)
dlab = ["15-60", "15-180", "90-300"]
for ax, (key, ttl) in zip(axs, [("true_new", "売り始めた商品の本当の組（12組のうち）"), ("false_new", "売り始めた商品の本当でない組")]):
    xx = np.arange(3)
    for j, (sk, col, lab) in enumerate([("year", BLUE, "1年分・10件以上"), ("fixed", GREEN, "日でそろえ・10件以上"),
                                         ("window", ORANGE, "日でそろえ・足切りも合わせる")]):
        y = [grid[grid.days_on_sale == d][f"{sk}_{key}"].mean() for d in dlab]
        ax.bar(xx + (j - 1) * 0.27, y, 0.27, color=col, label=lab)
        for i in range(3):
            ax.text(xx[i] + (j - 1) * 0.27, y[i] + 0.2, f"{y[i]:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xx, [f"{d.replace('-', '〜')}日" for d in dlab])
    ax.set_xlabel("売り始めた商品を売っていた日数")
    ax.set_title(ttl, fontsize=11)
axs[0].set_ylabel("上位20組のうちの数（9通りの平均）")
axs[0].set_ylim(0, 22)
axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "a1433_grid.png", SRC + "\n確かめの27通り（日数の幅3×1日のかご50・100・200×置いた持ち上げ2・3・5、各3回）を日数の幅ごとに平均")
print(json.dumps(res, ensure_ascii=False, indent=1))
print("sec", round(time.time() - T0, 1))
