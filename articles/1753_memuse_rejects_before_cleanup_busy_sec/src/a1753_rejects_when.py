"""1753 上限を超えて断られる処理は、ばらばらに起きるのか、片付けの直前と来る件数の多い秒に集まるのか
企画80の共通の場（種1749）の200時間に台の上限2,048MB を置き、断られた処理の時刻を数える。場面の乱数は使わない。"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (field_hours, FieldCheck, usage_series, max_mean, q_inv, r_half_up, release_time,
                    H_MS, SKIP_MS, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

T0 = time.time()
SRC = "出典：架空のアプリと処理の列（作成者が乱数で作成、企画80の共通の場 seed 1749）"
CAP = 2048
CAPS_ROB = (1900, 2200)
N_SEC = 3540                      # 数える秒（60〜3,599秒）
TOP = 354                         # 上位10%の秒の数（3,540×0.1）


def run_cap(t, size, dur, u0, gend, cap):
    """上限 cap を置いて来た順に通すか断るかを決める。断られた処理の番号を返す。
    断ると使用量は下がるだけなので、上限なしの使用量で超えうる処理（候補）だけを順に確かめればよい"""
    u = u0.copy()
    rel = np.minimum(release_time(t + dur), H_MS)
    acc = np.ones(len(t), bool)
    w = size.astype(float)
    # 上限なしでの「始まる直前の使用量＋量」
    cs = np.cumsum(w)
    suffix = cs[gend] - cs + w                     # 同じ時刻のうち自分より後（自分を含む）の始まりの量
    cand = np.nonzero(u0[t] - suffix + w > cap)[0]
    rej = []
    for i in cand:
        j = gend[i]
        before = u[t[i]] - (w[i:j + 1] * acc[i:j + 1]).sum()
        if before + w[i] > cap:
            acc[i] = False; rej.append(i)
            u[t[i]:rel[i]] -= w[i]
    return np.array(rej, dtype=np.int64), u


fc = FieldCheck()
fails, hrs, robust = [], [], {c: [] for c in CAPS_ROB}
sec_rank_all = np.zeros(N_SEC + 1, dtype=np.int64)   # すべての秒の「件数がより多い秒の数」の分布
arr_rank_all = np.zeros(N_SEC + 1, dtype=np.int64)   # すべての処理（60秒以後）が来た秒の同じ分布
rem_all = np.zeros(1000, dtype=np.int64)            # すべての処理（60秒以後）の秒の中の時刻
pend_all_sum, pend_all_n = 0.0, 0
for h, (t, size, dur) in enumerate(field_hours(), start=1):
    u0 = usage_series(t, size, dur)
    mx, mn = max_mean(u0); fc.add(t, size, dur, mx, mn)
    gend = np.searchsorted(t, t, side="right") - 1
    sec = t // 1000
    cnt = np.bincount(sec, minlength=3600)
    c = cnt[60:]
    srt = np.sort(c)
    more = N_SEC - np.searchsorted(srt, c, side="right")     # その秒より件数の多い秒の数
    more_full = np.full(3600, -1); more_full[60:] = more
    sec_rank_all += np.bincount(more, minlength=N_SEC + 1)
    m60 = t >= SKIP_MS
    arr_rank_all += np.bincount(more_full[sec[m60]], minlength=N_SEC + 1)
    rem_all += np.bincount(t[m60] % 1000, minlength=1000)
    # 片付け待ちの量（上限なし）の平均
    end = t + dur; w = size.astype(float)
    pend = np.cumsum(np.bincount(np.minimum(end, H_MS), weights=w, minlength=H_MS + 1)[:H_MS]
                     - np.bincount(np.minimum(release_time(end), H_MS), weights=w, minlength=H_MS + 1)[:H_MS])
    pend_all_sum += pend[SKIP_MS:].sum(); pend_all_n += H_MS - SKIP_MS
    rej, u = run_cap(t, size, dur, u0, gend, CAP)
    rej = rej[t[rej] >= SKIP_MS]
    for i in rej:
        s = int(sec[i])
        fails.append({"hour": h, "t_ms": int(t[i]), "sec": s, "rem_ms": int(t[i] % 1000), "size_mb": int(size[i]),
                      "sec_count": int(cnt[s]), "sec_more": int(more_full[s]),
                      "usage_before_mb": float(u[t[i]] - (w[i:gend[i] + 1] * (np.isin(np.arange(i, gend[i] + 1), rej, invert=True))).sum()),
                      "pending_mb": float(pend[t[i]])})
    hrs.append({"hour": h, "n": len(t), "max_nocap_mb": mx, "mean_nocap_mb": mn, "rejected": len(rej),
                "rejected_secs": len(np.unique(sec[rej])), "max_cap_mb": float(u[SKIP_MS:].max())})
    for capr in CAPS_ROB:
        rj, _ = run_cap(t, size, dur, u0, gend, capr)
        rj = rj[t[rj] >= SKIP_MS]
        for i in rj:
            robust[capr].append((int(t[i] % 1000), int(more_full[sec[i]]), h, int(sec[i]), int(size[i])))

F = pd.DataFrame(fails); Hd = pd.DataFrame(hrs)
fchk = fc.result()


def stats(rem, more, hour, secv, sz):
    rem = np.asarray(rem); more = np.asarray(more)
    key = pd.DataFrame({"h": hour, "s": secv, "m": more}).drop_duplicates(["h", "s"])
    return {"rejected": int(len(rem)), "rejected_per_hour": len(rem) / 200,
            "share_rem_700_999_pct": float((rem >= 700).mean() * 100),
            "share_rem_0_299_pct": float((rem < 300).mean() * 100),
            "rejected_secs": int(len(key)),
            "secs_top10pct_share_pct": float((key.m < TOP).mean() * 100),
            "secs_top1pct_share_pct": float((key.m < 35).mean() * 100),
            "secs_more_median": float(q_inv(key.m.values, 0.5)),
            "size_median_mb": float(q_inv(np.asarray(sz), 0.5))}


main = stats(F.rem_ms, F.sec_more, F.hour, F.sec, F.size_mb)
main["hours_with_rejects"] = int((Hd.rejected > 0).sum())
main["rejected_secs_per_hour"] = float(Hd.rejected_secs.mean())
main["rejected_per_sec_mean"] = main["rejected"] / main["rejected_secs"]
main["sec_count_of_rejected_secs_mean"] = float(F.drop_duplicates(["hour", "sec"]).sec_count.mean())
main["sec_count_all_mean"] = None
main["pending_at_reject_mean_mb"] = float(F.pending_mb.mean())
main["pending_all_mean_mb"] = pend_all_sum / pend_all_n
main["usage_before_at_reject_mean_mb"] = float(F.usage_before_mb.mean())
main["size_rejected_mean_mb"] = float(F.size_mb.mean())
# 基準（ばらばらに起きたら）
tot_arr = arr_rank_all.sum()
base = {"arrivals_rem_700_999_pct": float(rem_all[700:].sum() / rem_all.sum() * 100),
        "arrivals_rem_0_299_pct": float(rem_all[:300].sum() / rem_all.sum() * 100),
        "arrivals_rem_900_999_pct": float(rem_all[900:].sum() / rem_all.sum() * 100),
        "secs_top10pct_share_pct": float(sec_rank_all[:TOP].sum() / sec_rank_all.sum() * 100),
        "secs_top1pct_share_pct": float(sec_rank_all[:35].sum() / sec_rank_all.sum() * 100),
        "arrivals_in_top10pct_secs_pct": float(arr_rank_all[:TOP].sum() / tot_arr * 100),
        "arrivals_in_top1pct_secs_pct": float(arr_rank_all[:35].sum() / tot_arr * 100),
        "sec_count_all_mean": float(rem_all.sum() / (200 * N_SEC))}
main["sec_count_all_mean"] = base["sec_count_all_mean"]
main["share_rem_900_999_pct"] = float((F.rem_ms >= 900).mean() * 100)
main["secs_more_median_share_pct"] = main["secs_more_median"] / N_SEC * 100
ratios = {"rem_700_999_vs_random": main["share_rem_700_999_pct"] / base["arrivals_rem_700_999_pct"],
          "pending_at_reject_vs_all": main["pending_at_reject_mean_mb"] / main["pending_all_mean_mb"],
          "top10_secs_vs_all_secs": main["secs_top10pct_share_pct"] / base["secs_top10pct_share_pct"],
          "top10_secs_vs_arrival_secs": main["secs_top10pct_share_pct"] / base["arrivals_in_top10pct_secs_pct"]}
rob = {}
for capr in CAPS_ROB:
    a = np.array(robust[capr])
    rob[str(capr)] = stats(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4])
rob[str(CAP)] = {k: main[k] for k in rob[str(CAPS_ROB[0])]}
ratios["rejected_1900_vs_2200"] = rob["1900"]["rejected"] / rob["2200"]["rejected"]

# 100ms ごと・件数の順位の10%ごと
bins_rem = pd.DataFrame({"rem_from_ms": np.arange(0, 1000, 100),
                         "rejected": np.bincount(F.rem_ms // 100, minlength=10),
                         "arrivals": rem_all.reshape(10, 100).sum(1)})
bins_rem["rejected_pct"] = bins_rem.rejected / bins_rem.rejected.sum() * 100
bins_rem["arrivals_pct"] = bins_rem.arrivals / bins_rem.arrivals.sum() * 100
bins_rem.to_csv(RES / "rejects_by_100ms.csv", index=False, float_format="%.6f")
S = F.drop_duplicates(["hour", "sec"])
edges = np.arange(0, N_SEC + 1, TOP)
lab = [f"{i * 10}〜{i * 10 + 10}%" for i in range(10)]
def by_dec(more_hist):
    return np.array([more_hist[edges[i]:edges[i + 1]].sum() for i in range(10)])
rsec = by_dec(np.bincount(S.sec_more, minlength=N_SEC + 1))
bins_rank = pd.DataFrame({"more_share": lab, "rejected_secs": rsec, "all_secs": by_dec(sec_rank_all),
                          "arrivals": by_dec(arr_rank_all)})
for c in ("rejected_secs", "all_secs", "arrivals"):
    bins_rank[c + "_pct"] = bins_rank[c] / bins_rank[c].sum() * 100
bins_rank.to_csv(RES / "rejected_secs_by_count_rank.csv", index=False, float_format="%.6f")
pd.DataFrame([{"cap_mb": int(k), **v} for k, v in sorted(rob.items())]).to_csv(RES / "robust_by_cap.csv", index=False, float_format="%.6f")
F.to_csv(DATA / "rejected_2048mb.csv", index=False, float_format="%.3f")
Hd.to_csv(DATA / "hourly_summary.csv", index=False, float_format="%.6f")

R = lambda x, k: r_half_up(x, k)
res = {"field_check": fchk, "cap_mb": CAP, "main": main, "baseline_if_random": base, "ratios": ratios, "robust_by_cap": rob,
       "rounded": {"share_rem_700_999_pct": R(main["share_rem_700_999_pct"], 2),
                   "arrivals_rem_700_999_pct": R(base["arrivals_rem_700_999_pct"], 2),
                   "secs_top10pct_share_pct": R(main["secs_top10pct_share_pct"], 2),
                   "base_secs_top10pct_share_pct": R(base["secs_top10pct_share_pct"], 2),
                   "base_arrivals_in_top10pct_secs_pct": R(base["arrivals_in_top10pct_secs_pct"], 2),
                   "rejected_per_hour": R(main["rejected_per_hour"], 3),
                   "pending_at_reject_mean_mb": R(main["pending_at_reject_mean_mb"], 3),
                   "pending_all_mean_mb": R(main["pending_all_mean_mb"], 3)},
       "notes": {"sec_more": "その秒より件数の多い秒の数（60〜3,599秒の3,540秒の中。同じ件数の秒は同じ位置）。上位10%＝この数が354未満",
                 "rejects_counted": "上限は1時間の初めから置き、数えるのは60,000ms 以後に来た処理"}}

# 図1：秒の中の時刻（100ms ごと）
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(10)
ax.bar(x - 0.2, bins_rem.rejected_pct, 0.4, color=ORANGE, label=f"断られた処理（{main['rejected']:,}件）")
ax.bar(x + 0.2, bins_rem.arrivals_pct, 0.4, color=LIGHT, label="来たすべての処理")
for xi, v in zip(x, bins_rem.rejected_pct):
    ax.text(xi - 0.2, v + 0.4, f"{R(v, 2):.2f}", ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels([f"{a}〜{a + 99}" for a in range(0, 1000, 100)], fontsize=8.5)
ax.set_xlabel("来た時刻の、直前の片付けからの経過（ms）"); ax.set_ylabel("割合（%）")
ax.set_ylim(0, bins_rem.rejected_pct.max() * 1.15)
ax.set_title("断られた処理は片付けの直前に集まる（上限2,048MB、200時間）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1753_by_100ms.png", SRC)

# 図2：件数の順位
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - 0.27, bins_rank.rejected_secs_pct, 0.27, color=ORANGE, label=f"断られた処理のある秒（{main['rejected_secs']:,}秒）")
ax.bar(x, bins_rank.arrivals_pct, 0.27, color=BLUE, label="来たすべての処理が入った秒")
ax.bar(x + 0.27, bins_rank.all_secs_pct, 0.27, color=LIGHT, label="すべての秒")
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.5)
ax.set_xlabel("その時間の中で、件数がその秒より多い秒の割合（左ほど件数の多い秒）"); ax.set_ylabel("割合（%）")
ax.set_ylim(0, max(bins_rank.rejected_secs_pct.max(), bins_rank.all_secs_pct.max()) * 1.15)
ax.set_title("断られた処理のある秒は、件数の多い秒に寄る")
ax.legend(frameon=False, fontsize=8.5)
save(fig, "a1753_by_count_rank.png", SRC)

# 図3：上限を変えた確かめ
fig, ax = plt.subplots(figsize=(7, 4))
ks = [str(c) for c in sorted([CAP, *CAPS_ROB])]
x = np.arange(len(ks))
v1 = [rob[k]["share_rem_700_999_pct"] for k in ks]; v2 = [rob[k]["secs_top10pct_share_pct"] for k in ks]
b1 = ax.bar(x - 0.2, v1, 0.4, color=ORANGE, label="片付けの前の3割の時間（700〜999ms）に来た失敗")
b2 = ax.bar(x + 0.2, v2, 0.4, color=BLUE, label="件数の上位10%の秒にある、失敗のある秒")
for b, v in list(zip(b1, v1)) + list(zip(b2, v2)):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{R(v, 2):.2f}%", ha="center", fontsize=8)
ax.axhline(base["arrivals_rem_700_999_pct"], color=INK, lw=0.9, ls="--", zorder=3)
ax.axhline(base["secs_top10pct_share_pct"], color=INK, lw=0.9, ls=":", zorder=3)
ax.text(len(ks) - 0.45, base["arrivals_rem_700_999_pct"] + 1.5, f"ばらばらなら {R(base['arrivals_rem_700_999_pct'], 2):.2f}%（来たすべての処理）",
        ha="right", fontsize=7.5, color=INK, zorder=4, bbox=dict(fc="white", ec="none", pad=1))
ax.text(len(ks) - 0.45, base["secs_top10pct_share_pct"] + 1.5, f"ばらばらなら {R(base['secs_top10pct_share_pct'], 2):.2f}%（すべての秒）",
        ha="right", fontsize=7.5, color=INK, zorder=4, bbox=dict(fc="white", ec="none", pad=1))
ax.set_xticks(x); ax.set_xticklabels([f"上限{int(k):,}MB\n（{rob[k]['rejected']:,}件）" for k in ks])
ax.set_ylabel("割合（%）"); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20))
ax.set_title("上限を変えても、集まり方はほぼ同じ")
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=1)
save(fig, "a1753_by_cap.png", SRC)

RUN_SEC = round(time.time() - T0, 1)  # 所要は results に書かない（流し直しで一致させるため）
with open(RES / "a1753_main.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(fchk["all_match"], json.dumps(res["rounded"], ensure_ascii=False), RUN_SEC)
