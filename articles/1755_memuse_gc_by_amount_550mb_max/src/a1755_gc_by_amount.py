"""1755 片付けを「1秒ごと」でなく「片付け待ちが550MBを超えたら」にすると、使用量の最大はどれだけ下がるのか（メモリの使用量）
共通の場（種1749）の200時間に、片付けの決め方を2つ当てて比べる。場面の乱数は使わない。"""
import json, time
import numpy as np
import pandas as pd
from common import (plt, save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN,
                    make_field, field_check, usage_from_events, max_mean, q_inv, r_half_up,
                    HOUR_MS, SKIP_MS, BASE_MB)

T0 = time.time()
SRC = "出典：架空のアプリと処理の列（作成者が乱数で作成、共通の場 seed 1749、企画80 場面7）"
THRS = [275, 550, 1100]    # 片付け待ちがこの量を超えたら片付ける（550 が場面の値、275・1100 は確かめ）
MAIN = 550

hours = make_field()
fc, _, _ = field_check(hours)


def timed_gc(t, s, d):
    """既定：1,000ms ごとの片付け。返る時刻＝終わった時刻を1,000の倍数に切り上げた時刻"""
    end = t + d
    rel = -(-end // 1000) * 1000
    keys, inv = np.unique(rel, return_inverse=True)
    amt = np.bincount(inv, weights=s)
    return rel, s, keys, amt


def amount_gc(t, s, d, thr):
    """量で片付ける：終わった順（同じ時刻は来た順）に片付け待ちへ足し、足した直後に thr を超えたら、その時刻にその分まで返す"""
    end = t + d
    o = np.argsort(end, kind="stable")        # 来た順に並んだ列なので、同じ終わりの時刻は来た順
    e, cs = end[o], np.cumsum(s[o])
    times, rel = [], []
    base, n = 0, cs.size
    while True:
        j = int(np.searchsorted(cs, base + thr, side="right"))   # 片付け待ち（cs−base）が初めて thr を超える終わり
        if j >= n:
            break
        times.append(int(e[j])); rel.append(int(cs[j] - base)); base = int(cs[j])
    return np.array(times, dtype=np.int64), np.array(rel, dtype=np.int64)


def in_win(x):
    return (x >= SKIP_MS) & (x < HOUR_MS)


rows = []
ex_hour = 0
ex = {}
for h, (t, s, d) in enumerate(hours):
    end = t + d
    active = usage_from_events(t, s, end, s, base=0)      # 動いている処理の量
    r = {"hour": h + 1, "n": int(t.size)}
    rel_t, rel_s, keys, amt = timed_gc(t, s, d)
    u = usage_from_events(t, s, rel_t, rel_s)
    r["timed_max"], r["timed_mean"] = max_mean(u)
    pend = u - BASE_MB - active
    r["timed_pend_max"] = float(pend[SKIP_MS:].max())
    r["timed_pend_mean"] = float(pend[SKIP_MS:].mean())
    k = in_win(keys)
    r["timed_gc_n"] = int(k.sum())
    r["timed_rel_max"] = float(amt[k].max())
    r["timed_rel_mean"] = float(amt[k].mean())
    am = int(np.argmax(u[SKIP_MS:])) + SKIP_MS
    r["timed_at_max_active"] = float(active[am]); r["timed_at_max_pend"] = float(pend[am])
    if h == ex_hour:
        ex["timed"] = u.copy(); ex["argmax"] = am
    for thr in THRS:
        ts, rl = amount_gc(t, s, d, thr)
        u2 = usage_from_events(t, s, ts, rl)
        mx, mn = max_mean(u2)
        p2 = u2 - BASE_MB - active
        k2 = in_win(ts)
        r[f"amt{thr}_max"], r[f"amt{thr}_mean"] = mx, mn
        r[f"amt{thr}_pend_max"] = float(p2[SKIP_MS:].max())
        r[f"amt{thr}_pend_mean"] = float(p2[SKIP_MS:].mean())
        r[f"amt{thr}_gc_n"] = int(k2.sum())
        r[f"amt{thr}_gc_same_ms_extra"] = int(k2.sum() - np.unique(ts[k2]).size)   # 同じミリ秒に2回以上の片付け
        r[f"amt{thr}_rel_max"] = float(rl[k2].max())
        r[f"amt{thr}_rel_mean"] = float(rl[k2].mean())
        if thr == MAIN:
            am2 = int(np.argmax(u2[SKIP_MS:])) + SKIP_MS
            r[f"amt{thr}_at_max_active"] = float(active[am2]); r[f"amt{thr}_at_max_pend"] = float(p2[am2])
            if h == ex_hour:
                ex["amount"] = u2.copy()
        del u2, p2
    del u, pend, active
    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(RES / "per_hour.csv", index=False)


def summ(col):
    x = df[col].to_numpy()
    return {"mean": float(x.mean()), "q50": q_inv(x, 0.5), "q90": q_inv(x, 0.9), "min": float(x.min()), "max": float(x.max())}


rules = {"timed_1s": "timed"} | {f"amount_{thr}": f"amt{thr}" for thr in THRS}
summary = {}
for name, p in rules.items():
    m = {key: summ(f"{p}_{key}") for key in ["max", "mean", "pend_max", "pend_mean", "gc_n", "rel_max", "rel_mean"]}
    m["at_max_active_mean"] = float(df[f"{p}_at_max_active"].mean()) if f"{p}_at_max_active" in df else None
    m["at_max_pend_mean"] = float(df[f"{p}_at_max_pend"].mean()) if f"{p}_at_max_pend" in df else None
    if name != "timed_1s":
        m["max_ratio_to_timed_mean"] = float((df[f"{p}_max"] / df["timed_max"]).mean())
        m["max_drop_mb_mean"] = float((df["timed_max"] - df[f"{p}_max"]).mean())
        m["mean_ratio_to_timed_mean"] = float((df[f"{p}_mean"] / df["timed_mean"]).mean())
        m["mean_drop_mb_mean"] = float((df["timed_mean"] - df[f"{p}_mean"]).mean())
        m["hours_max_lower"] = int((df[f"{p}_max"] < df["timed_max"]).sum())
        m["hours_max_higher"] = int((df[f"{p}_max"] > df["timed_max"]).sum())
        m["gc_ratio_to_timed_mean"] = float((df[f"{p}_gc_n"] / df["timed_gc_n"]).mean())
        m["gc_same_ms_extra_total"] = int(df[f"{p}_gc_same_ms_extra"].sum())
        m["pend_max_drop_mb_mean"] = float((df["timed_pend_max"] - df[f"{p}_pend_max"]).mean())
    if m["at_max_active_mean"]:
        m["at_max_pend_to_active"] = m["at_max_pend_mean"] / m["at_max_active_mean"]
    summary[name] = m

# 1秒ごとの片付けで返した量が550MBを超えた秒の割合（200時間の全部の片付けで）
over = []
for t, s, d in hours:
    _, _, keys, amt = timed_gc(t, s, d)
    k = in_win(keys)
    over.append(amt[k])
over = np.concatenate(over)
summary["timed_1s"]["rel_over_550_share"] = float((over > MAIN).mean())
summary["timed_1s"]["rel_over_1100_share"] = float((over > 1100).mean())
summary["timed_1s"]["rel_all_mean"] = float(over.mean())

res = {"field_check": fc, "scene": "場面7：量で片付ける（550MB、確かめ275・1,100MB）。時刻で決める片付け（1秒ごと）とくらべる",
       "summary": summary,
       "example_hour": {"hour": ex_hour + 1, "timed_argmax_ms": ex["argmax"]},
       "run_sec_note": "run_sec は status に書く"}
(RES / "a1755_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

# data：1時間ごとの要約だけ
df[["hour", "n", "timed_max", "timed_mean", "timed_gc_n", "amt550_max", "amt550_mean", "amt550_gc_n"]].to_csv(
    DATA / "hour_summary.csv", index=False)

# ---- 図1：最大と平均（200時間の平均）
lab = ["1秒ごと\n（時刻で決める）", "275MBを\n超えたら", "550MBを\n超えたら", "1,100MBを\n超えたら"]
keys = ["timed_1s", "amount_275", "amount_550", "amount_1100"]
mxs = [summary[k]["max"]["mean"] for k in keys]
gcs = [summary[k]["gc_n"]["mean"] for k in keys]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
cols = [GRAY, LIGHT, BLUE, LIGHT]
b = ax.bar(range(4), mxs, color=cols)
for i, (v, g) in enumerate(zip(mxs, gcs)):
    ax.text(i, v + 30, f"{r_half_up(v,3):,.3f}MB\n片付け {r_half_up(g,2):,.2f}回", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels(lab)
ax.set_ylim(0, max(mxs) * 1.25)
ax.set_ylabel("1時間の使用量の最大（200時間の平均、MB）")
ax.set_title("片付けの決め方と使用量の最大（片付けの回数は1時間あたり）")
save(fig, "a1755_max_by_rule.png", SRC)

# ---- 図2：例の1時間で、1秒ごとの最大の前後10秒
am = ex["argmax"]
lo, hi = am - 5000, am + 5000
x = (np.arange(lo, hi) - am) / 1000
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(x, ex["timed"][lo:hi], color=GRAY, lw=1.0, label="1秒ごとに片付け")
ax.plot(x, ex["amount"][lo:hi], color=BLUE, lw=1.0, label="550MBを超えたら片付け")
ax.set_xlabel(f"1時間目で、1秒ごとの片付けの使用量が最大になった時刻からの秒")
ax.set_ylabel("使用量（MB）")
ax.set_ylim(0, None)
ax.legend(frameon=False, loc="upper left")
ax.set_title("同じ処理の列での使用量（1時間目の前後5秒）")
save(fig, "a1755_example_hour1.png", SRC)

# ---- 図3：1時間ごとの最大（1秒ごと vs 550MB）
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.scatter(df["timed_max"], df["amt550_max"], s=12, color=BLUE, alpha=0.7)
lo2 = min(df["timed_max"].min(), df["amt550_max"].min()) - 50
hi2 = max(df["timed_max"].max(), df["amt550_max"].max()) + 50
ax.plot([lo2, hi2], [lo2, hi2], color=GRAY, lw=1, ls="--")
ax.text(hi2 - 20, hi2 - 60, "同じ値の線", ha="right", va="top", fontsize=9, color=GRAY)
ax.set_xlim(lo2, hi2); ax.set_ylim(lo2, hi2)
ax.set_xlabel("1秒ごとに片付けたときの最大（MB）")
ax.set_ylabel("550MBを超えたら片付けたときの最大（MB）")
ax.set_title("1時間ごとの最大（200時間）")
save(fig, "a1755_hour_scatter.png", SRC)

print("done", round(time.time() - T0, 1), "sec")
print(json.dumps({k: {"max": summary[k]["max"]["mean"], "mean": summary[k]["mean"]["mean"], "gc": summary[k]["gc_n"]["mean"]} for k in keys}, ensure_ascii=False))
