"""1749 使用量の平均の2倍を台の上限にすると、1時間に断られる処理は何件出て、何回の山に分かれるのか"""
import json, time, heapq
import numpy as np
import pandas as pd
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, iter_field, release_time, usage_steps, step_window, step_stats,
                    FieldCheck, q_inv, q_hist, round_half_up, BASE_MB, COUNT_FROM)

t0 = time.time()
SRC = "出典：作成者が置いた架空のアプリと処理の列（企画80の共通の場、場の種1749）"
MULTS = [1.5, 2.0, 2.5, 3.0]
OVERALL_MEAN_FIELD = 860.941   # 共通の場に書かれた使用量の平均（上限の元。下でこの作りの値と照らす）
LIMITS = {m: int(round_half_up(OVERALL_MEAN_FIELD * m, 0)) for m in MULTS}
L2 = LIMITS[2.0]
GAPS = [5, 10, 60]   # 確かめ：断られた秒どうしの間がこの秒数以下ならひとつの山とまとめる


def sim_limit(t, s, d, L):
    """上限 L：始まるときに「その時刻の使用量＋量」が L を超える（＞）処理を断る。断った処理の番号を返す"""
    R = release_time(t, d)
    cs = np.cumsum(s)
    o = np.argsort(R, kind="stable")
    rc = np.concatenate([[0], np.cumsum(s[o])])
    rel = rc[np.searchsorted(R[o], t, side="right")]      # その時刻までに返った量（同じ時刻の片付けは始まりより先）
    V = BASE_MB + cs - rel                                  # 断らなければ、始まった直後の使用量
    rej = []
    for j in np.flatnonzero(V > L):                         # 断ると後の値は下がるだけなので、超える候補だけ見ればよい
        if V[j] > L:
            rej.append(j)
            k2 = np.searchsorted(t, R[j], side="left")
            V[j + 1:k2] -= s[j]
    return np.array(rej, dtype=np.int64)


def sim_events(t, s, d, L):
    """確かめ用：出来事を1つずつ進める素直な作り（終わり→片付け→始まり）"""
    R = release_time(t, d)
    u = BASE_MB; heap = []; rej = []
    for j in range(len(t)):
        while heap and heap[0][0] <= t[j]:
            _, sz = heapq.heappop(heap); u -= sz
        if u + s[j] > L:
            rej.append(j)
        else:
            u += s[j]; heapq.heappush(heap, (int(R[j]), int(s[j])))
    return np.array(rej, dtype=np.int64)


fc = FieldCheck()
verify = []
rows = []
per_sec_counts = {}
hist_usage = np.zeros(4000, dtype=np.int64)
for h, (t, s, d) in enumerate(iter_field()):
    R = release_time(t, d)
    tu, v = usage_steps(t, s, R)
    st, val, ln = step_window(tu, v)
    mx0, mn0 = float(val.max()), float((val * ln).sum() / ln.sum())
    fc.add(t, s, d, mx0, mn0)
    hist_usage += np.bincount(val, weights=ln, minlength=4000)[:4000].astype(np.int64)
    for m in MULTS:
        L = LIMITS[m]
        rj_all = sim_limit(t, s, d, L)
        if h < 5 and m == 2.0:    # 素直な作りとの照らし合わせ（最初の5時間）
            verify.append(bool(np.array_equal(rj_all, sim_events(t, s, d, L))))
        rj = rj_all[t[rj_all] >= COUNT_FROM]
        secs = t[rj] // 1000
        us = np.unique(secs)
        runs = int(np.sum(np.diff(us) > 1) + 1) if len(us) else 0
        gaps = {g: (int(np.sum(np.diff(us) > g) + 1) if len(us) else 0) for g in GAPS}
        keep = np.ones(len(t), bool); keep[rj_all] = False
        mxl, mnl = step_stats(*usage_steps(t[keep], s[keep], R[keep]))
        rows.append({"hour": h + 1, "mult": m, "limit_mb": L, "n_arrived": int((t >= COUNT_FROM).sum()),
                     "n_rejected": int(len(rj)), "n_rej_seconds": int(len(us)), "n_rej_runs": runs, **{f"n_peaks_gap{g}s": gaps[g] for g in GAPS},
                     "rejected_mb": int(s[rj].sum()), "true_max_nolimit_mb": int(mx0),
                     "true_mean_nolimit_mb": mn0, "max_with_limit_mb": int(mxl),
                     "mean_with_limit_mb": mnl, "ms_share_above_limit_nolimit": float(ln[val > L].sum() / ln.sum())})
        if m == 2.0 and len(secs):
            bc = np.bincount(secs)
            for cnt in bc[bc > 0]:
                per_sec_counts[int(cnt)] = per_sec_counts.get(int(cnt), 0) + 1
check, true_mean, true_max = fc.result()
overall_mean = float(np.mean(true_mean))

df = pd.DataFrame(rows)
df.to_csv(DATA / "hourly_by_limit.csv", index=False)

summ = {}
for m in MULTS:
    g = df[df.mult == m]
    nr, ns = g.n_rejected.to_numpy(), g.n_rej_seconds.to_numpy()
    summ[str(m)] = {
        "limit_mb": LIMITS[m], "rejected_per_hour_mean": float(nr.mean()), "rejected_per_hour_sd": float(nr.std(ddof=1)),
        "rejected_per_hour_min": int(nr.min()), "rejected_per_hour_q50": int(q_inv(nr, .5)),
        "rejected_per_hour_q90": int(q_inv(nr, .9)), "rejected_per_hour_max": int(nr.max()),
        "rej_seconds_per_hour_mean": float(ns.mean()), "rej_seconds_q50": int(q_inv(ns, .5)),
        "rej_seconds_q90": int(q_inv(ns, .9)), "rej_seconds_min": int(ns.min()), "rej_seconds_max": int(ns.max()),
        "rej_runs_per_hour_mean": float(g.n_rej_runs.mean()),
        **{f"peaks_gap{gg}s_per_hour_mean": float(g[f"n_peaks_gap{gg}s"].mean()) for gg in GAPS},
        "rejected_size_mean_mb": float(g.rejected_mb.sum() / max(nr.sum(), 1)),
        "rejected_per_rej_second": float(nr.sum() / max(ns.sum(), 1)),
        "hours_with_rejection": int((nr > 0).sum()), "hours_with_rejection_pct": float((nr > 0).mean() * 100),
        "rejected_share_pct": float(nr.sum() / g.n_arrived.sum() * 100),
        "rejected_mb_per_hour_mean": float(g.rejected_mb.mean()),
        "max_with_limit_mean_mb": float(g.max_with_limit_mb.mean()), "mean_with_limit_mean_mb": float(g.mean_with_limit_mb.mean()),
        "ms_share_above_limit_nolimit_pct": float(g.ms_share_above_limit_nolimit.mean() * 100),
        "hours_nolimit_max_above_limit": int((g.true_max_nolimit_mb > LIMITS[m]).sum()),
    }

nolimit = {"usage_mean_mb": overall_mean, "limit_base_mean_mb": OVERALL_MEAN_FIELD,
           "usage_q50_mb": q_hist(hist_usage, .5), "usage_q90_mb": q_hist(hist_usage, .9),
           "usage_q99_mb": q_hist(hist_usage, .99), "usage_q999_mb": q_hist(hist_usage, .999),
           "hourly_max_mean_mb": float(true_max.mean()), "hourly_max_q50_mb": float(q_inv(true_max, .5)),
           "hourly_max_q90_mb": float(q_inv(true_max, .9)), "hourly_max_min_mb": float(true_max.min()),
           "hourly_max_over_mean_ratio_mean": float(np.mean(true_max / true_mean))}
pc = dict(sorted(per_sec_counts.items()))
tot_secs = sum(pc.values())
per_sec = {"seconds_by_rejects": pc, "share_seconds_1_pct": pc.get(1, 0) / tot_secs * 100,
           "share_seconds_ge3_pct": sum(v for k, v in pc.items() if k >= 3) / tot_secs * 100}
main = {"field_check": check, "limit_2x_mb": L2, "limits": {str(m): LIMITS[m] for m in MULTS},
        "verify_event_by_event_first5h_match": verify, "nolimit": nolimit, "by_limit": summ,
        "limit2x_seconds_by_rejects": per_sec}
json.dump(main, open(RES / "a1749_main.json", "w"), ensure_ascii=False, indent=1)
pd.DataFrame([{"mult": m, **summ[str(m)]} for m in MULTS]).to_csv(RES / "by_limit.csv", index=False)
pd.DataFrame({"rejects_in_second": list(pc.keys()), "n_seconds": list(pc.values())}).to_csv(RES / "limit2x_seconds_by_rejects.csv", index=False)

# 図1：使用量の分かれ方
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(4000); share = hist_usage / hist_usage.sum() * 100
b = 20; xb = x[:3000].reshape(-1, b)[:, 0]; sb = share[:3000].reshape(-1, b).sum(1)
ax.bar(xb, sb, width=b, align="edge", color=LIGHT, edgecolor="none")
ax.axvline(overall_mean, color=INK, lw=1.2); ax.text(overall_mean + 15, sb.max() * 0.95, f"平均 {overall_mean:.3f}MB", fontsize=9)
ax.axvline(L2, color=ORANGE, lw=1.5); ax.text(L2 + 15, sb.max() * 0.6, f"上限 {L2:,}MB（平均の2倍）\nこれを超えていた時間 {summ['2.0']['ms_share_above_limit_nolimit_pct']:.2f}%", fontsize=9, color=ORANGE)
ax.set_xlim(0, 2800); ax.set_ylim(0, None)
ax.set_xlabel("使用量（MB、上限を置かないとき）"); ax.set_ylabel("ミリ秒の割合（%、20MBごと）")
ax.set_title("上限を置かないときの使用量の分かれ方と、平均の2倍の上限")
save(fig, "a1749_usage_dist.png", SRC + "。200時間の60秒以後の各ミリ秒")

# 図2：1時間ごとの断られた件数と秒の数（上限1,722MB）
g = df[df.mult == 2.0]
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, col, ttl, c in [(axs[0], "n_rejected", "断られた件数", ORANGE), (axs[1], "n_rej_seconds", "断られた処理のある秒の数（山）", BLUE)]:
    v = g[col].to_numpy(); wb = 10 if col == "n_rejected" else 2; bins = np.arange(0, v.max() + wb + 1, wb)
    ax.hist(v, bins=bins, color=c, edgecolor="white")
    ax.axvline(v.mean(), color=INK, lw=1.2); ax.text(v.mean(), ax.get_ylim()[1] * 1.0, f" 平均 {v.mean():.3f}", fontsize=9, va="bottom")
    ax.set_xlabel(f"1時間の{ttl}"); ax.set_ylabel("時間の数（200時間）"); ax.set_xlim(0, None)
fig.suptitle(f"上限 {L2:,}MB：断られた件数は1時間に平均{summ['2.0']['rejected_per_hour_mean']:.3f}件、山は平均{summ['2.0']['rej_seconds_per_hour_mean']:.3f}秒", fontsize=12)
save(fig, "a1749_rejects_per_hour.png", SRC + "。60秒以後に来た処理を数えた")

# 図3：上限の倍率ごと
fig, ax = plt.subplots(figsize=(8, 4.2))
xs = np.arange(len(MULTS)); w = 0.38
a1 = [summ[str(m)]["rejected_per_hour_mean"] for m in MULTS]; a2 = [summ[str(m)]["rej_seconds_per_hour_mean"] for m in MULTS]
ax.bar(xs - w / 2, a1, w, color=ORANGE, label="断られた件数")
ax.bar(xs + w / 2, a2, w, color=BLUE, label="断られた処理のある秒の数")
for i in range(len(MULTS)):
    ax.text(xs[i] - w / 2, a1[i], f"{a1[i]:.3f}", ha="center", va="bottom", fontsize=8)
    ax.text(xs[i] + w / 2, a2[i], f"{a2[i]:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(xs, [f"{m}倍\n{LIMITS[m]:,}MB" for m in MULTS]); ax.set_ylim(0, None)
ax.set_ylabel("1時間あたり（200時間の平均）"); ax.legend(frameon=False)
ax.set_title("上限を平均の何倍に置くかで、断られる件数と山の数")
save(fig, "a1749_limit_multiples.png", SRC)

print(json.dumps({"check": check["all_match"], "verify": verify, "2x": summ["2.0"]}, ensure_ascii=False, indent=0))
print("sec", round(time.time() - t0, 1))
