"""1752 処理の量を始まりにまるごと取ると置いた見込みは、少しずつ取るアプリの最大と平均をどれだけ多く見るか
企画80の共通の場（種1749）の200時間に、量の取り方を2通り当てて比べる。場面の乱数は使わない。"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (field_hours, FieldCheck, usage_series, max_mean, q_inv, r_half_up, release_time,
                    H_MS, SKIP_MS, BASE_MB, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

T0 = time.time()
SRC = "出典：架空のアプリと処理の列（作成者が乱数で作成、企画80の共通の場 seed 1749）"


def bc(idx, w):
    m = idx < H_MS
    return np.bincount(idx[m], weights=w[m], minlength=H_MS)[:H_MS]


def cum_release(end, w, T):
    """各ミリ秒までに片付けで返った量の累計（返る時刻は T の倍数なので、T ごとの区切りで足し上げる）"""
    rel = release_time(end, T)
    m = rel < H_MS
    C = np.cumsum(np.bincount(rel[m] // T, weights=w[m], minlength=H_MS // T)[:H_MS // T])
    return np.repeat(C, T)


def parts(t, size, dur):
    """使用量を分けて返す：まるごと取る動いている分、少しずつ取る動いている分、片付け待ち（1秒・5秒ごと）"""
    end = t + dur
    w = size.astype(float)
    S_t = np.cumsum(bc(t, w))          # 始まった量の累計
    S_e = np.cumsum(bc(end, w))        # 終わった量の累計
    run_full = S_t - S_e
    k = w / dur
    # 時刻 t で 量×(t−始まり)÷時間（終わりで量の全部になり、その時刻に片付け待ちへ移る）
    run_ramp = np.cumsum(np.cumsum(bc(t + 1, k) - bc(end + 1, k))) - S_e
    pend = {T: S_e - cum_release(end, w, T) for T in (1000, 5000)}
    return run_full, run_ramp, pend


rows, fc = [], FieldCheck()
ex = None
for h, (t, size, dur) in enumerate(field_hours(), start=1):
    run_full, run_ramp, pend = parts(t, size, dur)
    r = {"hour": h, "n": len(t)}
    for T, lab in ((1000, "c1"), (5000, "c5")):
        up = BASE_MB + run_full + pend[T]
        gr = BASE_MB + run_ramp + pend[T]
        r[f"up_max_{lab}"], r[f"up_mean_{lab}"] = max_mean(up)
        r[f"gr_max_{lab}"], r[f"gr_mean_{lab}"] = max_mean(gr)
        if T == 1000:
            r["pend_mean_c1"] = float(pend[T][SKIP_MS:].mean())
            r["run_full_mean"] = float(run_full[SKIP_MS:].mean())
            r["run_ramp_mean"] = float(run_ramp[SKIP_MS:].mean())
            # まるごと取る値が最大になった時刻の中身
            i = SKIP_MS + int(np.argmax(up[SKIP_MS:]))
            r["up_argmax_ms"] = i; r["up_argmax_run"] = float(run_full[i]); r["up_argmax_pend"] = float(pend[T][i])
            if h == 1:
                chk = usage_series(t, size, dur)
                assert np.array_equal(chk, up)
                a = max(SKIP_MS, (i // 1000) * 1000 - 4000)
                ex = pd.DataFrame({"ms": np.arange(a, a + 10000), "upfront": up[a:a + 10000], "gradual": gr[a:a + 10000]})
    # 終わったらすぐ返す（片付け待ちなし）の確かめ
    up0 = BASE_MB + run_full; gr0 = BASE_MB + run_ramp
    r["up_max_c0"], r["up_mean_c0"] = max_mean(up0)
    r["gr_max_c0"], r["gr_mean_c0"] = max_mean(gr0)
    fc.add(t, size, dur, r["up_max_c1"], r["up_mean_c1"])
    rows.append(r)

df = pd.DataFrame(rows)
fchk = fc.result()


def summ(lab):
    up_mx, gr_mx = df[f"up_max_{lab}"], df[f"gr_max_{lab}"]
    up_mn, gr_mn = df[f"up_mean_{lab}"], df[f"gr_mean_{lab}"]
    return {
        "upfront_max_mean_mb": float(up_mx.mean()), "gradual_max_mean_mb": float(gr_mx.mean()),
        "upfront_max_q50_mb": float(q_inv(up_mx, 0.5)), "upfront_max_q90_mb": float(q_inv(up_mx, 0.9)),
        "gradual_max_q50_mb": float(q_inv(gr_mx, 0.5)), "gradual_max_q90_mb": float(q_inv(gr_mx, 0.9)),
        "upfront_mean_mb": float(up_mn.mean()), "gradual_mean_mb": float(gr_mn.mean()),
        "max_over_pct": float(((up_mx / gr_mx).mean() - 1) * 100),
        "mean_over_pct": float(((up_mn / gr_mn).mean() - 1) * 100),
        "max_over_mb_mean": float((up_mx - gr_mx).mean()),
        "mean_over_mb_mean": float((up_mn - gr_mn).mean()),
        "max_over_pct_min": float(((up_mx / gr_mx).min() - 1) * 100),
        "max_over_pct_max": float(((up_mx / gr_mx).max() - 1) * 100),
        "hours_upfront_max_higher": int((up_mx > gr_mx).sum()),
    }


main = summ("c1")
main["running_full_mean_mb"] = float(df.run_full_mean.mean())
main["running_ramp_mean_mb"] = float(df.run_ramp_mean.mean())
main["running_ratio_ramp_over_full"] = float(df.run_ramp_mean.mean() / df.run_full_mean.mean())
main["pending_mean_mb"] = float(df.pend_mean_c1.mean())
main["at_upfront_max_running_mb_mean"] = float(df.up_argmax_run.mean())
main["at_upfront_max_pending_mb_mean"] = float(df.up_argmax_pend.mean())
rob = {"immediate_release": summ("c0"), "clean_1s": main, "clean_5s": summ("c5")}

res = {"field_check": fchk, "main_clean_1s": main, "robust_by_cleanup": {k: v for k, v in rob.items() if k != "clean_1s"},
       "rounded": {
           "max_over_pct": r_half_up(main["max_over_pct"], 2), "mean_over_pct": r_half_up(main["mean_over_pct"], 2),
           "upfront_max_mean_mb": r_half_up(main["upfront_max_mean_mb"], 3), "gradual_max_mean_mb": r_half_up(main["gradual_max_mean_mb"], 3),
           "upfront_mean_mb": r_half_up(main["upfront_mean_mb"], 3), "gradual_mean_mb": r_half_up(main["gradual_mean_mb"], 3),
           "immediate_max_over_pct": r_half_up(rob["immediate_release"]["max_over_pct"], 2),
           "immediate_mean_over_pct": r_half_up(rob["immediate_release"]["mean_over_pct"], 2),
           "c5_max_over_pct": r_half_up(rob["clean_5s"]["max_over_pct"], 2),
           "c5_mean_over_pct": r_half_up(rob["clean_5s"]["mean_over_pct"], 2)},
       }

tab = pd.DataFrame([{"cleanup": k, **{kk: v[kk] for kk in ("upfront_max_mean_mb", "gradual_max_mean_mb", "max_over_pct",
                                                              "upfront_mean_mb", "gradual_mean_mb", "mean_over_pct")}}
                    for k, v in rob.items()])
tab.to_csv(RES / "robust_by_cleanup.csv", index=False, float_format="%.6f")
df[["hour", "n", "up_max_c1", "gr_max_c1", "up_mean_c1", "gr_mean_c1", "run_full_mean", "run_ramp_mean", "pend_mean_c1",
    "up_max_c5", "gr_max_c5", "up_max_c0", "gr_max_c0"]].to_csv(DATA / "hourly_summary.csv", index=False, float_format="%.6f")
ex.to_csv(RES / "hour1_excerpt_10s.csv", index=False, float_format="%.6f")

# 図1：1時間目の最大のまわり10秒
fig, ax = plt.subplots(figsize=(8, 4))
x = (ex.ms - ex.ms.iloc[0]) / 1000
ax.plot(x, ex.upfront, color=ORANGE, lw=0.8, label="始まりにまるごと取る（見込み）")
ax.plot(x, ex.gradual, color=BLUE, lw=0.8, label="処理の間に少しずつ取る")
ax.set_ylim(0, None)
ax.set_xlabel(f"秒（1時間目の{ex.ms.iloc[0] // 1000}秒から10秒）"); ax.set_ylabel("使用量（MB）")
ax.set_title("1時間目の使用量の最大のまわり10秒")
ax.legend(frameon=False, loc="lower right", fontsize=9)
save(fig, "a1752_excerpt_10s.png", SRC)

# 図2：最大と平均（200時間の平均）
fig, ax = plt.subplots(figsize=(7, 4))
lab = ["使用量の最大\n（1時間ごとの最大の平均）", "使用量の平均"]
v_up = [main["upfront_max_mean_mb"], main["upfront_mean_mb"]]
v_gr = [main["gradual_max_mean_mb"], main["gradual_mean_mb"]]
xx = np.arange(2)
b1 = ax.bar(xx - 0.2, v_up, 0.4, color=ORANGE, label="始まりにまるごと取る（見込み）")
b2 = ax.bar(xx + 0.2, v_gr, 0.4, color=BLUE, label="処理の間に少しずつ取る")
for b, v in list(zip(b1, v_up)) + list(zip(b2, v_gr)):
    ax.text(b.get_x() + b.get_width() / 2, v + 20, f"{r_half_up(v, 3):,.3f}", ha="center", fontsize=8.5)
ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylabel("MB"); ax.set_ylim(0, max(v_up) * 1.15)
ax.set_title("量の取り方で変わる最大と平均（200時間）")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1752_max_mean_bars.png", SRC)

# 図3：片付けの置き方ごとの「多く見る割合」
fig, ax = plt.subplots(figsize=(7, 4))
keys = [("immediate_release", "終わったらすぐ返す\n（確かめ）"), ("clean_1s", "1秒ごとに片付け\n（共通の場）"), ("clean_5s", "5秒ごとに片付け\n（確かめ）")]
vm = [rob[k]["max_over_pct"] for k, _ in keys]; va = [rob[k]["mean_over_pct"] for k, _ in keys]
xx = np.arange(3)
b1 = ax.bar(xx - 0.2, vm, 0.4, color=ORANGE, label="最大")
b2 = ax.bar(xx + 0.2, va, 0.4, color=LIGHT, label="平均")
for b, v in list(zip(b1, vm)) + list(zip(b2, va)):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{r_half_up(v, 2):.2f}%", ha="center", fontsize=8.5)
ax.set_xticks(xx); ax.set_xticklabels([l for _, l in keys]); ax.set_ylim(0, max(vm + va) * 1.18)
ax.set_ylabel("まるごと取る見込みが多く見る割合（%）")
ax.set_title("片付け待ちが多いほど、取り方の違いの割合は小さい")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1752_by_cleanup.png", SRC)

RUN_SEC = round(time.time() - T0, 1)  # 所要は results に書かない（流し直しで一致させるため）
with open(RES / "a1752_main.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res["rounded"], ensure_ascii=False), fchk["all_match"], RUN_SEC)
