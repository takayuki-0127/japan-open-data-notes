"""2390 刻みの終わりで当たりと分かるとき、判定は本当に当たった時刻から平均何ミリ秒遅れ、1秒に30回の刻みでは何ミリ秒になるのか？（当たり判定）

企画133の共通の場（場の種2385）。確かめ方 end。刻みは1秒に60回と30回（比べに120回）。
遅れ＝t_det−t_in（当たりと分かった弾だけ。見逃した弾は入れず、その数を書く）。平均と10%点〜90%点（ms）。
比べる式：重なっている長さ D＝(w＋s)/vx、刻みの長さ dt。位相が一様なので、D≥dt の弾は遅れが0〜dt に一様（平均 dt/2）、
D<dt の弾は D/dt の確率で分かり、分かったときの遅れは0〜D に一様。分かった弾の遅れの平均（式）＝Σmin(D,dt)²/(2dt) ÷ Σmin(D,dt)/dt。
確かめ：速さ50〜500だけ、速さ2,000〜3,000だけ、line（見逃した弾も入れた平均）、場を作り直す（種 239001〜239003）。
場面の種2390の乱数は使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2390）。企画133の共通の場（乱数 seed 2385）"
BANDS = [50, 500, 1000, 1500, 2000, 2500, 3000]


def delays(F, hz, mode="end"):
    ticks, per = tick_times(hz)
    t_in, t_out, vx = slab_interval(F, per)
    found, t_det = detect(t_in, t_out, ticks, mode)
    i = np.searchsorted(ticks, t_in, side="left")
    dl_all = (ticks[i] - t_in) * 1000          # 見逃しも含めた、t_in 以後の最初の刻みまでの時間
    D = (t_out - t_in)
    del t_in, t_out, t_det, i, ticks
    return found, dl_all, D, vx


def summary(found, dl_all, D, hz, sel=None):
    dt = 1.0 / hz
    if sel is None:
        sel = np.ones(found.shape, bool)
    f = found & sel
    dl = dl_all[f]
    m = np.minimum(D[sel], dt)
    formula = float((m ** 2 / (2 * dt)).sum() / (m / dt).sum() * 1000)
    return {"hz": hz, "n": int(sel.sum()), "n_found": int(f.sum()), "n_missed_excluded": int((sel & ~found).sum()),
            "miss_pct": float(100 * (sel & ~found).sum() / sel.sum()),
            "delay_ms_mean": float(dl.mean()), "delay_ms_q10": float(q_inv(dl, 0.1)),
            "delay_ms_q50": float(q_inv(dl, 0.5)), "delay_ms_q90": float(q_inv(dl, 0.9)),
            "delay_ms_max": float(dl.max()),
            "half_tick_ms": 500.0 / hz, "tick_ms": 1000.0 / hz, "formula_delay_ms_mean": formula}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    v = F["v"]

    main_, band_rows, rob, hist = {}, [], [], {}
    for hz in (60, 30, 120):
        found, dl_all, D, vx = delays(F, hz)
        s = summary(found, dl_all, D, hz)
        main_[f"hz{hz}"] = s
        if hz in (60, 30):
            hist[hz] = dl_all[found]
        for lo, hi in zip(BANDS[:-1], BANDS[1:]):
            r = summary(found, dl_all, D, hz, (v >= lo) & (v < hi))
            r = {"hz": hz, "v_lo": lo, "v_hi": hi, **{k: r[k] for k in r if k != "hz"}}
            band_rows.append(r)
        for name, sel in (("速さ50〜500だけ", v < 500), ("速さ2,000〜3,000だけ", v >= 2000)):
            r = summary(found, dl_all, D, hz, sel)
            rob.append({"variant": name, **r})
        if hz in (60, 30):
            # line：止まった壁なら全部分かり、分かる時刻は end と同じ（t_in 以後の最初の刻み）
            fl, _ = detect(*slab_interval(F, tick_times(hz)[1])[:2], tick_times(hz)[0], "line")
            dl_line = dl_all[fl]
            rob.append({"variant": "line（見逃した弾も入れる）", "hz": hz, "n": int(fl.size), "n_found": int(fl.sum()),
                        "n_missed_excluded": 0, "miss_pct": 0.0, "delay_ms_mean": float(dl_line.mean()),
                        "delay_ms_q10": float(q_inv(dl_line, 0.1)), "delay_ms_q50": float(q_inv(dl_line, 0.5)),
                        "delay_ms_q90": float(q_inv(dl_line, 0.9)), "delay_ms_max": float(dl_line.max()),
                        "half_tick_ms": 500.0 / hz, "tick_ms": 1000.0 / hz,
                        "formula_delay_ms_mean": 500.0 / hz})
            del fl, dl_line
        del found, dl_all, D, vx
    for k in (1, 2, 3):
        G = make_field(seed=239000 + k)
        for hz in (60, 30):
            found, dl_all, D, vx = delays(G, hz)
            rob.append({"variant": f"場を作り直す（種{239000 + k}）", **summary(found, dl_all, D, hz)})
            del found, dl_all, D, vx
        del G
    main_["ratio_mean_30_over_60"] = main_["hz30"]["delay_ms_mean"] / main_["hz60"]["delay_ms_mean"]
    main_["mean_over_half_tick_60"] = main_["hz60"]["delay_ms_mean"] / main_["hz60"]["half_tick_ms"]
    main_["mean_over_half_tick_30"] = main_["hz30"]["delay_ms_mean"] / main_["hz30"]["half_tick_ms"]
    out["main"] = main_
    out["by_speed_band"] = band_rows
    out["robust"] = rob

    with open(RES / "a2390_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "delay_by_speed_band.csv", band_rows)
    # 図1のもと：0.5ms ごとの数
    edges = np.arange(0, 34.0, 0.5)
    h60 = np.histogram(hist[60], edges)[0]; h30 = np.histogram(hist[30], edges)[0]
    with open(DATA / "delay_hist.csv", "w", encoding="utf-8") as f:
        f.write("ms_lo,ms_hi,n_60,n_30\n")
        for a, b, c, d in zip(edges[:-1], edges[1:], h60, h30):
            f.write(f"{a:.1f},{b:.1f},{c},{d}\n")

    # ---- 図1：遅れの分かれ方（60回・30回） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    w = edges[1] - edges[0]
    ax.bar(edges[:-1], h30 / 1000, width=w, align="edge", color=ORANGE, alpha=0.55,
           label=f"30回（平均{main_['hz30']['delay_ms_mean']:.2f}ms）")
    ax.stairs(h60 / 1000, edges, color=BLUE, lw=2,
              label=f"60回（平均{main_['hz60']['delay_ms_mean']:.2f}ms）")
    for hz, c in ((60, BLUE), (30, ORANGE)):
        ax.axvline(main_[f"hz{hz}"]["half_tick_ms"], color=c, ls="--", lw=1)
        ax.text(main_[f"hz{hz}"]["half_tick_ms"] + 0.3, ax.get_ylim()[1] * 0.92 if hz == 60 else ax.get_ylim()[1] * 0.55,
                f"刻みの半分\n{main_[f'hz{hz}']['half_tick_ms']:.2f}ms", color=c, fontsize=8.5)
    ax.set_xlabel("遅れ（本当に当たった時刻から当たりと分かる刻みまで、ms）")
    ax.set_ylabel("弾の数（千個、0.5ms ごと）")
    ax.set_title("遅れは0から1刻みまで広がり、0に近い側が多い")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a2390_delay_hist.png", SRC)

    # ---- 図2：速さの帯ごとの遅れの平均 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    nb = len(BANDS) - 1
    xs = np.arange(nb)
    for hz, c in ((30, ORANGE), (60, BLUE), (120, GREEN)):
        vals = [r["delay_ms_mean"] for r in band_rows if r["hz"] == hz]
        ax.plot(xs, vals, "o-", color=c, label=f"{hz}回")
        ax.axhline(500 / hz, color=c, ls=":", lw=1)
        for x, vv in zip(xs, vals):
            ax.text(x, vv - 0.9 if hz == 60 else vv + 0.5, f"{vv:.2f}", ha="center", fontsize=7.5, color=c)
    ax.text(nb - 0.6, 500 / 30 + 0.4, "点線＝刻みの半分", fontsize=8.5, color=GRAY, ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{lo:,}〜{hi:,}" for lo, hi in zip(BANDS[:-1], BANDS[1:])], fontsize=9)
    ax.set_xlabel("弾の速さ（1秒あたりの長さ）")
    ax.set_ylabel("遅れの平均（分かった弾、ms）")
    ax.set_ylim(0, 500 / 30 * 1.12)
    ax.set_title("遅い弾は刻みの半分に近く、速い弾ほど遅れの平均は短い")
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    save(fig, "a2390_delay_by_speed.png", SRC)

    # ---- 図3：確かめ（60回と30回） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    names = ["共通の場", "速さ50〜500だけ", "速さ2,000〜3,000だけ", "line（見逃した弾も入れる）"]
    labs = ["共通の場", "速さ\n50〜500だけ", "速さ\n2,000〜3,000だけ", "line\n（見逃しも入れる）"]
    get = lambda name, hz: (main_[f"hz{hz}"] if name == "共通の場" else
                            [r for r in rob if r["variant"] == name and r["hz"] == hz][0])["delay_ms_mean"]
    xs = np.arange(len(names))
    for j, (hz, c) in enumerate(((60, BLUE), (30, ORANGE))):
        vals = [get(n, hz) for n in names]
        ax.bar(xs + (j - 0.5) * 0.36, vals, width=0.34, color=c, label=f"{hz}回")
        for x, vv in zip(xs, vals):
            ax.text(x + (j - 0.5) * 0.36, vv + 0.3, f"{vv:.2f}", ha="center", fontsize=8)
        ax.axhline(500 / hz, color=c, ls=":", lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("遅れの平均（ms）")
    ax.set_ylim(0, 500 / 30 * 1.15)
    ax.set_title("見逃した弾を入れると、遅れの平均は刻みの半分に戻る（点線＝刻みの半分）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2390_delay_variants.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
