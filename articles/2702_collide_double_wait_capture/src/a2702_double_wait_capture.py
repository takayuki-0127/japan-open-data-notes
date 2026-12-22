"""2702 待つ時間を2倍にする決まりで、1回目で届いた台と何度も失敗した台の、次の知らせが届くまでの時間（企画159 場面6）"""
import json, csv, time
import numpy as np
from common import *

T0 = time.time()
R = lambda x, nd=3: round_half_up(x, nd)
SRC = "出典：作成者が置いた架空のデータ（記事2702）"
SEED = 2702
F = make_field()
fc = field_check(F)
LAB = "ABCDEFGHIJKLMNOPQRST"


def capture(nd, seed=SEED, ready=DOUBLE_FIRST_MS, first=DOUBLE_FIRST_MS, cap=DOUBLE_CAP_MS, t_end=HOUR_MS, keep=False):
    r = sim_backlog(nd, np.random.default_rng(seed), t_end, ready_ms=ready, dbl_first=first, dbl_cap=cap)
    dv, tt, ff = r["dev"], r["t"], r["fails"]
    nxt = np.full(len(tt), np.nan); nxf = np.full(len(tt), -1)
    for d in range(nd):
        ix = np.flatnonzero(dv == d)
        nxt[ix[:-1]] = tt[ix[1:]] - tt[ix[:-1]]; nxf[ix[:-1]] = ff[ix[1:]]
    has = ~np.isnan(nxt)
    a = nxt[(ff == 0) & has]; b = nxt[(ff >= 3) & has]
    per_dev = np.bincount(dv, minlength=nd)
    st = {"devices": nd, "ready_ms": ready, "double_first_ms": first, "double_cap_ms": cap, "seed": seed,
          "n_deliv": int(len(tt)), "n_sends": int(r["sends"]), "ok_per_send_pct": R(len(tt) / r["sends"] * 100),
          "share_f0_pct": R((ff == 0).mean() * 100), "share_f3_pct": R((ff >= 3).mean() * 100),
          "f0_n": int(len(a)), "f0_mean_ms": R(a.mean()), "f0_med_ms": R(np.median(a)), "f0_q90_ms": R(q_inv(a, .9)),
          "f0_q99_ms": R(q_inv(a, .99)),
          "f3_n": int(len(b)), "f3_mean_ms": R(b.mean()) if len(b) else None, "f3_med_ms": R(np.median(b)) if len(b) else None,
          "f3_q90_ms": R(q_inv(b, .9)) if len(b) else None, "f3_q99_ms": R(q_inv(b, .99)) if len(b) else None,
          "ratio_mean": R(b.mean() / a.mean()) if len(b) else None,
          "ratio_med": R(np.median(b) / np.median(a)) if len(b) else None,
          "f0_gt100_pct": R((a > 100).mean() * 100), "f3_gt100_pct": R((b > 100).mean() * 100) if len(b) else None,
          "f0_gt1s_pct": R((a > 1000).mean() * 100), "f3_gt1s_pct": R((b > 1000).mean() * 100) if len(b) else None,
          "f0_max_ms": R(a.max()), "f3_max_ms": R(b.max()) if len(b) else None, "max_fails": int(ff.max()),
          "next_f0_after_f0_pct": R((nxf[(ff == 0) & has] == 0).mean() * 100),
          "next_f0_after_f3_pct": R((nxf[(ff >= 3) & has] == 0).mean() * 100) if len(b) else None,
          "per_dev_min": int(per_dev.min()), "per_dev_max": int(per_dev.max()),
          "per_dev_max_over_min": R(per_dev.max() / per_dev.min())}
    if keep:
        return st, {"dev": dv, "t": tt, "fails": ff, "next": nxt, "per_dev": per_dev}
    return st


# ---- 主な値：5台・1時間 ----
main, raw = capture(5, keep=True)
ff, nx = raw["fails"], raw["next"]; has = ~np.isnan(nx)
by_fails = []
for k in range(0, 6):
    m = (ff == k) if k < 5 else (ff >= 5)
    m = m & has
    v = nx[m]
    by_fails.append({"fails": f"{k}回" if k < 5 else "5回以上", "n": int(m.sum()), "share_pct": R(m.sum() / has.sum() * 100),
                     "next_mean_ms": R(v.mean()), "next_med_ms": R(np.median(v)), "next_q90_ms": R(q_inv(v, .9))})
main["per_dev"] = {f"台{LAB[d]}": int(c) for d, c in enumerate(raw["per_dev"])}
# 台ごと：1回目で届いた割合と、次まで（すべての届いた知らせ）の平均
per_dev_tab = []
for d in range(5):
    m = raw["dev"] == d; mh = m & has
    per_dev_tab.append({"device": f"台{LAB[d]}", "n_deliv": int(m.sum()), "share_f0_pct": R((ff[m] == 0).mean() * 100),
                        "next_mean_ms": R(nx[mh].mean()), "next_max_ms": R(nx[mh].max())})
# 1時間でいちばん長い「次まで」：どの台か、その前の知らせと次の知らせの失敗の回数
best = None
for d in range(5):
    ix = np.flatnonzero(raw["dev"] == d); g = np.diff(raw["t"][ix]); j = int(g.argmax())
    if best is None or g[j] > best["gap_ms"]:
        best = {"device": f"台{LAB[d]}", "gap_ms": float(g[j]), "fails_before": int(ff[ix[j]]), "fails_of_next": int(ff[ix[j + 1]])}
best["gap_ms"] = R(best["gap_ms"]); main["longest_gap"] = best
print("main", round(time.time() - T0, 1), flush=True)

# ---- 確かめ：幅・台数・2倍の決まりの数・作り直し（どれも1時間） ----
checks = []
def add(group, label, **kw):
    s = capture(**kw); checks.append({"group": group, "setting": label, **s})

for rd in [1.0, 5.0, 10.0, 20.0, 50.0]:
    add("次の知らせまでの待ち（5台）", f"待ち0〜{rd:g}ms" + ("（主）" if rd == 10 else ""), nd=5, ready=rd)
for nd in [2, 3, 5, 10, 20]:
    add("台数（待ち0〜10ms）", f"{nd}台" + ("（主）" if nd == 5 else ""), nd=nd)
for fi, ca in [(5.0, 640.0), (10.0, 640.0), (10.0, 1280.0), (10.0, 2560.0), (20.0, 2560.0)]:
    add("2倍の決まりの数（5台）", f"最初{fi:g}ms・上限{ca:,.0f}ms" + ("（主）" if (fi, ca) == (10.0, 1280.0) else ""),
        nd=5, first=fi, cap=ca)
for k in range(1, 6):
    add("乱数の作り直し（5台）", f"種{SEED * 100 + k}", nd=5, seed=SEED * 100 + k)
print("checks", round(time.time() - T0, 1), flush=True)

out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED},
       "setting": {"devices": 5, "hour_ms": HOUR_MS, "ready_ms": DOUBLE_FIRST_MS, "double_first_ms": DOUBLE_FIRST_MS,
                   "double_cap_ms": DOUBLE_CAP_MS, "seed": SEED},
       "main": main, "by_fails": by_fails, "per_device": per_dev_tab, "checks": checks}


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


wcsv(RES / "by_fails.csv", by_fails); wcsv(RES / "per_device.csv", per_dev_tab); wcsv(RES / "checks.csv", checks)
a = np.sort(nx[(ff == 0) & has]); b = np.sort(nx[(ff >= 3) & has])
qs = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
wcsv(DATA / "next_quantiles.csv", [{"quantile": q, "f0_ms": R(q_inv(a, q)), "f3_ms": R(q_inv(b, q))} for q in qs])

# ---- 図 ----
# 図1：次の知らせが届くまでの時間の分かれ方
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for v, c, lab in [(a, BLUE, f"1回目で届いた（{len(a):,}件、平均{main['f0_mean_ms']:,.1f}ms）"),
                  (b, ORANGE, f"3回以上失敗して届いた（{len(b):,}件、平均{main['f3_mean_ms']:,.1f}ms）")]:
    y = np.arange(1, len(v) + 1) / len(v) * 100; step = max(1, len(v) // 4000)
    ax.plot(v[::step], y[::step], color=c, lw=2, label=lab)
ax.set_xscale("log"); ax.set_ylim(0, 100.5)
ax.set_xlabel("同じ台の次の知らせが届くまで（ms、対数の目盛り）"); ax.set_ylabel("この時間以内の割合（%）")
ax.set_title("5台・1時間：届いたあと、次が届くまで")
ax.legend(loc="lower right", fontsize=9, frameon=False)
save(fig, "a2702_next_cdf.png", SRC)

# 図2：失敗の回数ごとの、次までの平均と中央値
fig, ax = plt.subplots(figsize=(7.4, 4.4))
xx = np.arange(len(by_fails)); wbar = 0.38
ax.bar(xx - wbar / 2, [r["next_mean_ms"] for r in by_fails], wbar, color=ORANGE, label="平均")
ax.bar(xx + wbar / 2, [r["next_med_ms"] for r in by_fails], wbar, color=BLUE, label="中央値")
for x, r in zip(xx, by_fails):
    ax.text(x - wbar / 2, r["next_mean_ms"] + 8, f"{r['next_mean_ms']:,.0f}", ha="center", fontsize=8.5)
    ax.text(x + wbar / 2, r["next_med_ms"] + 8, f"{r['next_med_ms']:,.0f}", ha="center", fontsize=8.5)
ax.set_xticks(xx); ax.set_xticklabels([f"{r['fails']}\n({r['n']:,}件)" for r in by_fails])
ax.set_xlabel("届いた知らせの、それまでの失敗の回数（かっこは件数）"); ax.set_ylabel("同じ台の次が届くまで（ms）")
ax.set_ylim(0, max(r["next_mean_ms"] for r in by_fails) * 1.15)
ax.set_title("5台・1時間：失敗の回数ごとの、次が届くまで")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a2702_by_fails.png", SRC, y=-0.07)

# 図3：置き方を変えたときの平均の比
cs = [c for c in checks if c["ratio_mean"] is not None]
fig, ax = plt.subplots(figsize=(8.6, 6.6))
yy = np.arange(len(cs))[::-1]
gcol = {"次の知らせまでの待ち（5台）": BLUE, "台数（待ち0〜10ms）": ORANGE, "2倍の決まりの数（5台）": GREEN, "乱数の作り直し（5台）": GRAY}
ax.barh(yy, [c["ratio_mean"] for c in cs], color=[gcol[c["group"]] for c in cs])
for y, c in zip(yy, cs):
    ax.text(max(c["ratio_mean"], 1.0) * 1.08, y, f"{c['ratio_mean']:.2f}倍（{c['f3_n']:,}件）", va="center", fontsize=8.5)
ax.set_yticks(yy); ax.set_yticklabels([f"{c['setting']}" for c in cs], fontsize=9)
ax.axvline(1, color=INK, lw=0.8)
ax.set_xscale("log"); ax.set_xlim(0.2, max(c["ratio_mean"] for c in cs) * 8)
ax.set_xlabel("次が届くまでの平均の比（3回以上失敗÷1回目で届いた、対数の目盛り。かっこは3回以上失敗の件数）")
ax.set_title("置き方を変えたときの比（どれも1時間）")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=v, label=k) for k, v in gcol.items()], fontsize=8.5, frameon=False, loc="upper center",
          bbox_to_anchor=(0.45, -0.13), ncol=4)
save(fig, "a2702_ratio_by_setting.png", SRC, y=-0.1)

with open(RES / "a2702_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done", round(time.time() - T0, 1))
