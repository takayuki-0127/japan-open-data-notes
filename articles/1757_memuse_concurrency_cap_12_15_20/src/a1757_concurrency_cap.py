"""1757 同時に動く件数に上限（12・15・20件）を置くと、使用量の最大はどれだけ下がり、待ちはどれだけ増えるのか（メモリの使用量）
共通の場（種1749）の200時間に、同時に動く件数の上限を当てる。場面の乱数は使わない。"""
import json, time, heapq
import numpy as np
import pandas as pd
from common import (plt, save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN,
                    make_field, field_check, usage_from_events, default_usage, max_mean, q_inv, r_half_up,
                    HOUR_MS, SKIP_MS, BASE_MB)

T0 = time.time()
SRC = "出典：架空のアプリと処理の列（作成者が乱数で作成、共通の場 seed 1749、企画80 場面9）"
CAPS = [12, 15, 20]          # 場面の値
CAPS_EXTRA = []              # 確かめは上限なしの同時の件数の最大で見る（25・30件は上限なしと同じ最大になったので外した）


def start_times(t, d, c):
    """同時に動く件数の上限 c。空きがなければ来た順に待ち、空きが出た時刻に始まる（同じ時刻に空いたら来た順）。
    終わった時刻にその枠は空き、同じ時刻に来た処理が使える（終わり→始まりの順）"""
    free = [0] * c
    out = [0] * t.size
    rep = heapq.heapreplace
    for i, (a, du) in enumerate(zip(t.tolist(), d.tolist())):
        f = free[0]
        s0 = a if a >= f else f
        out[i] = s0
        rep(free, s0 + du)
    return np.array(out, dtype=np.int64)


def concurrency_stats(st, d):
    """各ミリ秒に動いている件数（数える範囲）の最大と平均"""
    end = st + d
    k1 = st < HOUR_MS; k2 = end < HOUR_MS
    diff = np.bincount(st[k1], minlength=HOUR_MS) - np.bincount(end[k2], minlength=HOUR_MS)
    n = np.cumsum(diff)[SKIP_MS:]
    return int(n.max()), float(n.mean())


hours = make_field()
fc, _, _ = field_check(hours)

rows = []
waits_all = {c: [] for c in CAPS + CAPS_EXTRA}
for h, (t, s, d) in enumerate(hours):
    r = {"hour": h + 1}
    u = default_usage(t, s, d)
    r["none_max"], r["none_mean"] = max_mean(u)
    am = int(np.argmax(u[SKIP_MS:])) + SKIP_MS
    active = usage_from_events(t, s, t + d, s, base=0)
    r["none_at_max_active"] = float(active[am]); r["none_at_max_pend"] = float(u[am] - BASE_MB - active[am])
    r["none_conc_max"], r["none_conc_mean"] = concurrency_stats(t, d)
    del u, active
    for c in CAPS + CAPS_EXTRA:
        st = start_times(t, d, c)
        keep = st < HOUR_MS                       # 3,600,000ms 以後に始まる処理は数えない
        ts, ss, ds = st[keep], s[keep], d[keep]
        rel = -(-(ts + ds) // 1000) * 1000
        u = usage_from_events(ts, ss, rel, ss)
        r[f"c{c}_max"], r[f"c{c}_mean"] = max_mean(u)
        w = (st - t)[keep & (t >= SKIP_MS)]       # 待ちは60秒以後に来た処理で数える
        waits_all[c].append(w)
        r[f"c{c}_wait_mean"] = float(w.mean()); r[f"c{c}_wait_max"] = int(w.max())
        r[f"c{c}_waited_share"] = float((w > 0).mean())
        r[f"c{c}_dropped_after_hour"] = int((~keep).sum())
        del u
    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(RES / "per_hour.csv", index=False)


def summ(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "q50": q_inv(x, 0.5), "q90": q_inv(x, 0.9), "min": float(x.min()), "max": float(x.max())}


summary = {"none": {"max": summ(df["none_max"]), "mean": summ(df["none_mean"]),
                    "conc_max": summ(df["none_conc_max"]), "conc_mean": summ(df["none_conc_mean"]),
                    "at_max_active_mean": float(df["none_at_max_active"].mean()),
                    "at_max_pend_mean": float(df["none_at_max_pend"].mean()),
                    "at_max_pend_share_of_max": float((df["none_at_max_pend"] / df["none_max"]).mean()),
                    "at_max_active_share_of_max": float((df["none_at_max_active"] / df["none_max"]).mean()),
                    "hours_conc_max_ge": {str(c): int((df["none_conc_max"] >= c).sum()) for c in CAPS + CAPS_EXTRA}}}
for c in CAPS + CAPS_EXTRA:
    w = np.concatenate(waits_all[c])
    ww = w[w > 0]
    summary[str(c)] = {
        "max": summ(df[f"c{c}_max"]), "mean": summ(df[f"c{c}_mean"]),
        "max_ratio_to_none_mean": float((df[f"c{c}_max"] / df["none_max"]).mean()),
        "max_drop_mb_mean": float((df["none_max"] - df[f"c{c}_max"]).mean()),
        "mean_ratio_to_none_mean": float((df[f"c{c}_mean"] / df["none_mean"]).mean()),
        "hours_max_lower": int((df[f"c{c}_max"] < df["none_max"]).sum()),
        "hours_max_same": int((df[f"c{c}_max"] == df["none_max"]).sum()),
        "hours_max_higher": int((df[f"c{c}_max"] > df["none_max"]).sum()),
        "wait_n": int(w.size),
        "wait_mean_ms": float(w.mean()), "wait_q90_ms": q_inv(w, 0.9), "wait_q99_ms": q_inv(w, 0.99),
        "wait_max_ms": int(w.max()),
        "waited_share": float((w > 0).mean()),
        "wait_mean_of_waited_ms": float(ww.mean()) if ww.size else 0.0,
        "wait_q50_of_waited_ms": q_inv(ww, 0.5) if ww.size else 0.0,
        "wait_q90_of_waited_ms": q_inv(ww, 0.9) if ww.size else 0.0,
        "hour_wait_max_mean_ms": float(df[f"c{c}_wait_max"].mean()),
        "dropped_after_hour_total": int(df[f"c{c}_dropped_after_hour"].sum()),
    }

res = {"field_check": fc,
       "scene": "場面9：同時に動く件数の上限 c＝12・15・20。既定は上限なし",
       "wait_rule": "待ち＝始まった時刻−来た時刻。60秒以後に来て3,600,000ms より前に始まった処理で、200時間をまとめて数える",
       "summary": summary}
(RES / "a1757_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
df[["hour", "none_max", "none_mean", "none_conc_max"] + [f"c{c}_{k}" for c in CAPS for k in ["max", "mean", "wait_mean", "waited_share"]]].to_csv(
    DATA / "hour_summary.csv", index=False)

# ---- 図1：使用量の最大（200時間の平均）
keys = ["none"] + [str(c) for c in CAPS]
labs = ["上限なし", "12件まで", "15件まで", "20件まで"]
mx = [summary[k]["max"]["mean"] for k in keys]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.bar(range(4), mx, color=[GRAY, BLUE, BLUE, BLUE])
for i, v in enumerate(mx):
    lab = f"{r_half_up(v, 3):,.3f}MB"
    if i > 0:
        lab += f"\n（同じ時間の比 {r_half_up(summary[keys[i]]['max_ratio_to_none_mean'] * 100, 2):.2f}%）"
    ax.text(i, v + 25, lab, ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels(labs)
ax.set_ylim(0, max(mx) * 1.22)
ax.set_ylabel("1時間の使用量の最大（200時間の平均、MB）")
ax.set_title("同時に動く件数の上限と、使用量の最大")
save(fig, "a1757_max_by_cap.png", SRC)

# ---- 図2：待ち（平均と待った処理の割合）
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
cl = [str(c) for c in CAPS]
wm = [summary[k]["wait_mean_ms"] for k in cl]
ws = [summary[k]["waited_share"] * 100 for k in cl]
axs[0].bar(range(3), wm, color=ORANGE)
for i, v in enumerate(wm):
    axs[0].text(i, v, f"{r_half_up(v, 3):,.3f}ms", ha="center", va="bottom", fontsize=9)
axs[0].set_xticks(range(3)); axs[0].set_xticklabels(labs[1:]); axs[0].set_ylim(0, max(wm) * 1.18)
axs[0].set_ylabel("待ちの平均（ms）"); axs[0].set_title("待ちの平均（全部の処理で）")
axs[1].bar(range(3), ws, color=ORANGE)
for i, v in enumerate(ws):
    axs[1].text(i, v, f"{r_half_up(v, 2):.2f}%", ha="center", va="bottom", fontsize=9)
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(labs[1:]); axs[1].set_ylim(0, max(ws) * 1.18)
axs[1].set_ylabel("待った処理の割合（%）"); axs[1].set_title("待った処理の割合")
fig.suptitle("同時に動く件数の上限と待ち（60秒以後に来た処理、200時間）", y=1.02)
save(fig, "a1757_wait_by_cap.png", SRC)

# ---- 図3：1時間ごとの最大（上限なし vs 12件まで）
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.scatter(df["none_max"], df["c12_max"], s=12, color=BLUE, alpha=0.7)
lo2 = min(df["none_max"].min(), df["c12_max"].min()) - 50
hi2 = max(df["none_max"].max(), df["c12_max"].max()) + 50
ax.plot([lo2, hi2], [lo2, hi2], color=GRAY, lw=1, ls="--", label="同じ値の線")
ax.legend(frameon=False, loc="lower right", fontsize=9)
s12 = summary["12"]
ax.text(lo2 + 20, hi2 - 20, f"線より下（下がった）{s12['hours_max_lower']}時間\n線の上（同じ）{s12['hours_max_same']}時間\n線より上（上がった）{s12['hours_max_higher']}時間",
        ha="left", va="top", fontsize=9)
ax.set_xlim(lo2, hi2); ax.set_ylim(lo2, hi2)
ax.set_xlabel("上限なしの最大（MB）")
ax.set_ylabel("12件までにしたときの最大（MB）")
ax.set_title("1時間ごとの使用量の最大（200時間）")
save(fig, "a1757_hour_scatter_c12.png", SRC)

print("done", round(time.time() - T0, 1), "sec")
for k in ["none"] + [str(c) for c in CAPS + CAPS_EXTRA]:
    v = summary[k]
    print(k, v["max"]["mean"], v["mean"]["mean"], {kk: v[kk] for kk in v if kk.startswith("wait") or kk.startswith("waited") or kk.startswith("max_ratio") or kk.startswith("at_max") or kk.startswith("conc")})
