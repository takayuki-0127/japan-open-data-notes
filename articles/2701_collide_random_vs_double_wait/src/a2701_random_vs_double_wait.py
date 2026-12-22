"""2701 でたらめに0〜100ms待つ決まりと、待つ時間を2倍にする決まり（上限1.28秒）の、届く割合と届くまでの時間（企画159 場面5）"""
import json, csv, time
import numpy as np
from common import *

T0 = time.time()
R = lambda x, nd=3: round_half_up(x, nd)
SRC = "出典：作成者が置いた架空のデータ（記事2701）"
MAX_RETRY = 15
MAIN_DEV = 750
HOURS_MAIN = 5        # 主な値：共通の場の最初の5時間
HOURS_ROB = 2         # 確かめ：最初の2時間（1,000台は詰まって重いので回数を抑える）

F = make_field()
fc = field_check(F)


def run_rule(Fs, wait, devmax, seed=2701, max_retry=MAX_RETRY, keep=False, **kw):
    """決まりごとに rng=default_rng(seed) を作り直し、Fs の時間を順に流す"""
    rng = np.random.default_rng(seed)
    sends = ok = nmsg = first = 0; dl = []; per_hour = []; nretry_msgs = 0
    for r in Fs:
        t0 = r["t"][r["dev"] < devmax]
        x = sim_retry(t0, rng, wait=wait, max_retry=max_retry, **kw)
        sends += len(x["start"]); ok += int(x["ok"].sum()); nmsg += len(t0)
        first += int(((x["k"] == 0) & x["ok"]).sum())
        d = x["done"] - t0; dl.append(d)
        per_hour.append((~np.isnan(d)).mean() * 100)
    dl = np.concatenate(dl); got = dl[~np.isnan(dl)]
    hours = len(Fs)
    st = {"devices": devmax, "hours": hours, "n_msg": int(nmsg), "n_sends": int(sends),
          "deliv_pct": R((~np.isnan(dl)).mean() * 100), "lost_pct": R(np.isnan(dl).mean() * 100),
          "first_ok_pct": R(first / nmsg * 100), "ok_per_send_pct": R(ok / sends * 100),
          "sends_per_msg": R(sends / nmsg), "use_set_pct": R(nmsg * MSG_MS / (hours * HOUR_MS) * 100),
          "use_with_retry_pct": R(sends * MSG_MS / (hours * HOUR_MS) * 100),
          "delay_mean_ms": R(got.mean()), "delay_med_ms": R(np.median(got)), "delay_q90_ms": R(q_inv(got, .9)),
          "delay_q99_ms": R(q_inv(got, .99)), "delay_max_ms": R(got.max()),
          "deliv_hour_min_pct": R(min(per_hour)), "deliv_hour_max_pct": R(max(per_hour))}
    if keep:
        return st, got
    return st


def no_retry(Fs, devmax):
    n = ok = 0
    for r in Fs:
        t0 = r["t"][r["dev"] < devmax]
        ok += int((~collide(t0)).sum()); n += len(t0)
    return R(ok / n * 100)


RULES = {"rand": "でたらめに0〜100ms待つ", "double": "待つ時間を2倍にする（10ms→上限1,280ms）"}

# ---- 主な値：750台・最初の5時間 ----
main = {}; delays = {}
for w in RULES:
    main[w], delays[w] = run_rule(F[:HOURS_MAIN], w, MAIN_DEV, keep=True)
main["no_retry_deliv_pct"] = no_retry(F[:HOURS_MAIN], MAIN_DEV)
main["q99_ratio_double_over_rand"] = R(main["double"]["delay_q99_ms"] / main["rand"]["delay_q99_ms"])
main["mean_ratio_double_over_rand"] = R(main["double"]["delay_mean_ms"] / main["rand"]["delay_mean_ms"])
main["deliv_diff_pt"] = R(main["double"]["deliv_pct"] - main["rand"]["deliv_pct"])
# 届くまでの時間の割合（10ms＝1回目で届いた、〜100ms、〜1秒、1秒超）
bins = [0, 10.0000001, 100, 1000, np.inf]
main["delay_bins"] = {w: [R(((delays[w] > bins[i]) & (delays[w] <= bins[i + 1])).mean() * 100) for i in range(4)] for w in RULES}
print("main", round(time.time() - T0, 1), flush=True)

# ---- 確かめ1：台数（最初の2時間） ----
by_dev = []
for nd in [500, 625, 750, 875, 1000]:
    row = {"devices": nd, "no_retry_deliv_pct": no_retry(F[:HOURS_ROB], nd)}
    for w in RULES:
        s = run_rule(F[:HOURS_ROB], w, nd)
        for k in ["deliv_pct", "sends_per_msg", "use_set_pct", "use_with_retry_pct", "delay_mean_ms", "delay_q99_ms"]:
            row[f"{w}_{k}"] = s[k]
    by_dev.append(row)
    print("dev", nd, round(time.time() - T0, 1), flush=True)

# ---- 確かめ2：待つ幅（750台・最初の2時間） ----
WIDTHS = [("rand", "でたらめ 0〜50ms", {"rand_ms": 50.0}), ("rand", "でたらめ 0〜100ms（主）", {}),
          ("rand", "でたらめ 0〜200ms", {"rand_ms": 200.0}), ("rand", "でたらめ 0〜400ms", {"rand_ms": 400.0}),
          ("double", "2倍 最初5ms・上限640ms", {"dbl_first": 5.0, "dbl_cap": 640.0}),
          ("double", "2倍 最初10ms・上限1,280ms（主）", {}),
          ("double", "2倍 最初10ms・上限640ms", {"dbl_cap": 640.0}),
          ("double", "2倍 最初10ms・上限2,560ms", {"dbl_cap": 2560.0}),
          ("double", "2倍 最初20ms・上限2,560ms", {"dbl_first": 20.0, "dbl_cap": 2560.0})]
by_width = []
for nd in [750, 1000]:
    for w, lab, kw in WIDTHS:
        s = run_rule(F[:HOURS_ROB], w, nd, **kw)
        by_width.append({"devices": nd, "rule": w, "setting": lab, **{k: s[k] for k in
                         ["deliv_pct", "sends_per_msg", "use_with_retry_pct", "delay_mean_ms", "delay_q90_ms", "delay_q99_ms"]}})
    print("width", nd, round(time.time() - T0, 1), flush=True)

# ---- 確かめ3：送り直しの上限（750台・最初の2時間） ----
by_limit = []
for mr in [3, 7, 15, 31]:
    row = {"max_retry": mr}
    for w in RULES:
        s = run_rule(F[:HOURS_ROB], w, MAIN_DEV, max_retry=mr)
        for k in ["deliv_pct", "sends_per_msg", "delay_mean_ms", "delay_q99_ms"]:
            row[f"{w}_{k}"] = s[k]
    by_limit.append(row)
print("limit", round(time.time() - T0, 1), flush=True)

# ---- 書き出し ----
out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED},
       "setting": {"devices": MAIN_DEV, "hours_main": HOURS_MAIN, "hours_check": HOURS_ROB, "max_retry": MAX_RETRY,
                   "rand_ms": RAND_WAIT_MS, "double_first_ms": DOUBLE_FIRST_MS, "double_cap_ms": DOUBLE_CAP_MS, "seed": 2701},
       "main": main, "by_devices": by_dev, "by_width": by_width, "by_limit": by_limit}


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


wcsv(RES / "by_devices.csv", by_dev); wcsv(RES / "by_width.csv", by_width); wcsv(RES / "by_limit.csv", by_limit)
# 図1のもと：届くまでの時間の分位点
qs = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]
rows = [{"quantile": q, "rand_ms": R(q_inv(delays["rand"], q)), "double_ms": R(q_inv(delays["double"], q))} for q in qs]
wcsv(DATA / "delay_quantiles.csv", rows)

# ---- 図 ----
# 図1：届くまでの時間の分かれ方（届いた知らせ、累積）
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for w, c in [("rand", BLUE), ("double", ORANGE)]:
    x = np.sort(delays[w]); y = np.arange(1, len(x) + 1) / len(x) * 100
    step = max(1, len(x) // 4000)
    ax.plot(x[::step], y[::step], color=c, lw=2, label=f"{RULES[w]}（99%点 {main[w]['delay_q99_ms']:,.1f}ms）")
ax.set_xscale("log"); ax.set_xlim(9, 20000); ax.set_ylim(40, 100.5)
ax.set_xlabel("最初の送り始めから届いた送り終わりまで（ms、対数の目盛り）"); ax.set_ylabel("届いた知らせのうち、この時間以内の割合（%）")
ax.axhline(99, color=GRAY, lw=0.8, ls=":")
ax.set_title("750台・5時間：届くまでの時間（届いた知らせだけ）")
ax.legend(loc="lower right", fontsize=9, frameon=False)
save(fig, "a2701_delay_cdf.png", SRC)

# 図2：台数ごとの届く割合
fig, ax = plt.subplots(figsize=(7.4, 4.4))
nds = [r["devices"] for r in by_dev]
ax.plot(nds, [r["rand_deliv_pct"] for r in by_dev], "o-", color=BLUE, lw=2, label=RULES["rand"])
ax.plot(nds, [r["double_deliv_pct"] for r in by_dev], "s-", color=ORANGE, lw=2, label=RULES["double"])
ax.plot(nds, [r["no_retry_deliv_pct"] for r in by_dev], "^--", color=GRAY, lw=1.5, label="送り直さない")
ax.axvline(MAIN_DEV, color=LIGHT, lw=6, alpha=0.5, zorder=0)
ax.text(MAIN_DEV, 4, "主な値\n750台", ha="center", fontsize=9, color=INK)
ax.set_xticks(nds); ax.set_ylim(0, 105)
ax.set_xlabel("台数（1台が1分に平均1回、送り直しは15回まで）"); ax.set_ylabel("届く割合（%）")
ax.set_title("台数ごとの届く割合（最初の2時間）")
ax.legend(loc="lower left", fontsize=9, frameon=False, bbox_to_anchor=(0.0, 0.12))
save(fig, "a2701_by_devices.png", SRC)

# 図3：待つ幅を変えたときの届く割合と99%点（750台）
wd = [r for r in by_width if r["devices"] == 750]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8))
labs = [r["setting"] for r in wd]; cols = [BLUE if r["rule"] == "rand" else ORANGE for r in wd]
yy = np.arange(len(wd))[::-1]
axs[0].barh(yy, [r["deliv_pct"] for r in wd], color=cols)
for y, r in zip(yy, wd):
    axs[0].text(r["deliv_pct"] + 0.5, y, f"{r['deliv_pct']:.2f}", va="center", fontsize=8.5)
axs[0].set_yticks(yy); axs[0].set_yticklabels(labs, fontsize=9); axs[0].set_xlim(0, 112)
axs[0].set_xlabel("届く割合（%）"); axs[0].set_title("届く割合")
axs[1].barh(yy, [r["delay_q99_ms"] for r in wd], color=cols)
mx = max(r["delay_q99_ms"] for r in wd)
for y, r in zip(yy, wd):
    axs[1].text(r["delay_q99_ms"] + mx * 0.01, y, f"{r['delay_q99_ms']:,.0f}", va="center", fontsize=8.5)
axs[1].set_yticks(yy); axs[1].set_yticklabels([]); axs[1].set_xlim(0, mx * 1.18)
axs[1].set_xlabel("届くまでの時間の99%点（ms）"); axs[1].set_title("遅い側（99%点）")
fig.suptitle("750台・最初の2時間：待つ幅を変える", y=1.0)
fig.tight_layout()
save(fig, "a2701_by_width.png", SRC)

out["run_sec"] = round(time.time() - T0, 1)
run_sec = out.pop("run_sec")
with open(RES / "a2701_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done", run_sec)
