"""2676 新しい音を鳴らさない決まりを、いちばん古い音を止める決まりに変えると、消える音の数は同じままなのか、途中で切れる音は何%出るのか？（同時に鳴る音）

企画157の共通の場（場の種2673）のまま、上限32 で、新しい音を鳴らさない決まり（simulate(policy="drop")）と
いちばん古い音を止める決まり（simulate(policy="oldest")）を流し、鳴らずに消えた音と途中で止められた音（途中で切れる音）を数える。
止められた音が鳴れた長さの割合（鳴った長さ÷もとの長さ）は common.simulate が返さないので、この記事の oldest_detail() で
同じ決まりを流し直して集める（止めた音の数と残りの時間が simulate と一致することを確かめる）。
確かめ：上限24・40、1秒に80（make_field(rate=80)）、場を作り直す（種 267601〜267603）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, scene_pct, field_check, FIELD_EXPECTED, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2676
SRC = f"出典：作成者が置いた架空のゲームの効果音のデータ（記事{NO}、企画157の共通の場、乱数 seed 2673）"
BINS = np.linspace(0, 1, 21)


def oldest_detail(t, dur, limit=32, T=10.0):
    """いちばん古い音を止める決まり（common.simulate の "oldest" と同じ作り）で、止めた音（止めた時刻が0〜T）の
    鳴れた長さの割合（止めた時刻−鳴り始め）÷もとの長さ のヒストグラム（BINS）と、止めた数・残りの時間の合計を返す"""
    N, M = t.shape
    ar = np.arange(N)
    end = np.full((N, limit), -np.inf)
    start = np.full((N, limit), -np.inf)
    dl = np.zeros((N, limit))
    hist = np.zeros(len(BINS) - 1, dtype=np.int64)
    cut = 0
    cut_time = 0.0
    played_sum = 0.0
    for i in range(M):
        ti = t[:, i]
        live = np.isfinite(ti)
        if not live.any():
            break
        cnt = live & (ti >= 0)
        j = end.argmin(1)
        free = end[ar, j] <= ti
        vj = start.argmin(1)
        slot = np.where(free, j, vj)
        victim = live & ~free
        v = victim & cnt
        if v.any():
            r = np.nonzero(v)[0]
            s = slot[r]
            frac = (ti[r] - start[r, s]) / dl[r, s]
            hist += np.histogram(np.clip(frac, 0, 1), BINS)[0]
            cut += len(r)
            cut_time += float((end[r, s] - ti[r]).sum())
            played_sum += float(frac.sum())
        r = np.nonzero(live)[0]
        c = slot[r]
        end[r, c] = ti[r] + dur[r, i]
        start[r, c] = ti[r]
        dl[r, c] = dur[r, i]
    return {"hist": hist, "cut": cut, "cut_time": cut_time, "played_frac_mean": played_sum / cut if cut else float("nan")}


def compare(F, K, label):
    od = simulate(F["t"], F["dur"], K, "drop")
    oo = simulate(F["t"], F["dur"], K, "oldest")
    return {"case": label, "limit": K, "n_total": int(od["n"].sum()),
            "drop_lost_pct": loss_pct(od), "drop_lost_total": int(od["lost"].sum()),
            "oldest_lost_pct": loss_pct(oo), "oldest_cut_pct": loss_pct(oo, "cut"), "oldest_cut_total": int(oo["cut"].sum()),
            "cut_over_lost": oo["cut"].sum() / od["lost"].sum(),
            "cut_time_per_cut_s": float(oo["cut_time"].sum() / oo["cut"].sum()),
            "cut_time_per_scene_s": float(oo["cut_time"].mean())}, od, oo


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field()
    m, od, oo = compare(F, 32, "base")
    det = oldest_detail(F["t"], F["dur"], 32)
    m["detail_cut_equal"] = det["cut"] == m["oldest_cut_total"]
    m["detail_cut_time_equal"] = bool(abs(det["cut_time"] - oo["cut_time"].sum()) < 1e-6 * max(1.0, det["cut_time"]))
    m["played_frac_mean"] = det["played_frac_mean"]
    hist = det["hist"]
    cdf = np.cumsum(hist) / hist.sum()
    m["played_frac_under_half_pct"] = float(cdf[9] * 100)
    m["played_frac_under_quarter_pct"] = float(cdf[4] * 100)
    spd, spo = scene_pct(od), scene_pct(oo, "cut")
    m["scene_drop_lost_mean_pct"] = float(np.nanmean(spd))
    m["scene_oldest_cut_mean_pct"] = float(np.nanmean(spo))
    m["scene_oldest_cut_q10_pct"] = float(q_inv(spo, 0.1))
    m["scene_oldest_cut_q90_pct"] = float(q_inv(spo, 0.9))
    m["scenes_cut_gt_lost_pct"] = float((oo["cut"] > od["lost"]).mean() * 100)
    m["scenes_cut_gt_lost_count"] = int((oo["cut"] > od["lost"]).sum())
    m["scenes_drop_lost_zero_count"] = int((od["lost"] == 0).sum())
    m["drop_lost_per_scene"] = float(od["lost"].mean())
    m["oldest_cut_per_scene"] = float(oo["cut"].mean())
    out["main"] = m
    with open(DATA / "played_fraction_hist.csv", "w") as f:
        f.write("from,to,count,share_pct\n")
        for a, b_, c in zip(BINS[:-1], BINS[1:], hist):
            f.write(f"{a:.2f},{b_:.2f},{int(c)},{c / hist.sum() * 100:.6f}\n")
    np.savetxt(DATA / "scene_counts.csv", np.c_[np.arange(1, len(spd) + 1), od["n"], od["lost"], oo["cut"]],
               delimiter=",", fmt="%d", header="scene,n,drop_lost,oldest_cut", comments="")
    sc_n, sc_l, sc_c = od["n"].copy(), od["lost"].copy(), oo["cut"].copy()
    del od, oo

    rows = [m]
    for K in (24, 40):
        r, a_, b_ = compare(F, K, f"limit_{K}")
        rows.append(r)
        del a_, b_
    del F
    for k in (1, 2, 3):
        G = make_field(seed=NO * 100 + k)
        r, a_, b_ = compare(G, 32, f"refield_{NO * 100 + k}")
        rows.append(r)
        del G, a_, b_
    G = make_field(rate=80)
    r, a_, b_ = compare(G, 32, "rate80")
    rows.append(r)
    del G, a_, b_
    out["robust"] = rows[1:]
    cols = ["case", "limit", "n_total", "drop_lost_pct", "oldest_lost_pct", "oldest_cut_pct", "cut_over_lost", "cut_time_per_cut_s"]
    with open(RES / "robust.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) if isinstance(r[c], (str, int)) else f"{r[c]:.6f}" for c in cols) + "\n")

    # 図1：消える音と途中で切れる音（上限24・32・40、1秒に80）
    lab = {"limit_24": "上限24", "base": "上限32\n（共通の場）", "limit_40": "上限40", "rate80": "上限32\n1秒に80"}
    sel = [next(r for r in rows if r["case"] == k) for k in ("limit_24", "base", "limit_40", "rate80")]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    x = np.arange(len(sel))
    v1 = [r["drop_lost_pct"] for r in sel]
    v2 = [r["oldest_cut_pct"] for r in sel]
    ax.bar(x - 0.2, v1, 0.4, color=BLUE, label="新しい音を鳴らさない：鳴らずに消えた音")
    ax.bar(x + 0.2, v2, 0.4, color=ORANGE, label="いちばん古い音を止める：途中で切れた音")
    for i, r in enumerate(sel):
        ax.text(i - 0.2, v1[i] + 1.2, f"{v1[i]:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.2, v2[i] + 1.2, f"{v2[i]:.3f}", ha="center", fontsize=8)
        ax.text(i, max(v1[i], v2[i]) + 6, f"{r['cut_over_lost']:.3f}倍", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([lab[r["case"]] for r in sel])
    ax.set_ylabel("来た音に対する割合（%）")
    ax.set_ylim(0, 100)
    ax.set_title("古い音を止める決まりでは、止める音が消える音より多くなる")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "a2676_lost_vs_cut.png", SRC + "。1秒に80 は同じ乱数を縮めた場。いちばん古い音を止める決まりで鳴らずに消える音は0", y=-0.03)

    # 図2：止められた音が鳴れた長さの割合
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(BINS[:-1] * 100, hist / hist.sum() * 100, width=5, align="edge", color=LIGHT, edgecolor=ORANGE)
    ax.axvline(m["played_frac_mean"] * 100, color=ORANGE, lw=1.5)
    ax.text(m["played_frac_mean"] * 100 - 1.5, ax.get_ylim()[1] * 0.93, f"平均 {m['played_frac_mean'] * 100:.3f}%", color=ORANGE, fontsize=9, ha="right")
    ax.set_xlabel("止められた音が鳴れた長さの割合（鳴った長さ÷もとの長さ、%）")
    ax.set_ylabel("止められた音に対する割合（%）")
    ax.set_xlim(0, 100)
    ax.set_title("止められる音は、もとの長さの後ろのほうまで鳴っていた音が多い")
    save(fig, "a2676_played_fraction.png", SRC + "。上限32・いちばん古い音を止める決まり", y=-0.03)

    # 図3：場面ごとの数（消えた数と止めた数）
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.scatter(sc_l, sc_c, s=3, color=BLUE, alpha=0.25, lw=0)
    mx = max(sc_l.max(), sc_c.max()) + 5
    ax.plot([0, mx], [0, mx], color=GRAY, lw=1, ls="--")
    ax.text(mx * 0.62, mx * 0.55, "同じ数の線", color=GRAY, fontsize=9)
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.set_xlabel("新しい音を鳴らさない決まりで鳴らずに消えた音（1場面）")
    ax.set_ylabel("いちばん古い音を止める決まりで止めた音（1場面）")
    ax.set_title(f"同じ場面で比べると、{len(sc_l):,}場面のうち{m['scenes_cut_gt_lost_count']:,}場面で止めた音のほうが多い", fontsize=12)
    save(fig, "a2676_scene_scatter.png", SRC + "。上限32、10,000場面（1点が1場面）", y=-0.03)

    run_sec = round(time.time() - t0, 1)
    with open(RES / "a2676_main.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(m, ensure_ascii=False, indent=1))
    print(json.dumps(rows[1:], ensure_ascii=False, indent=1))
    print("field all_equal", out["field_check"]["all_equal"], "sec", run_sec)


if __name__ == "__main__":
    main()
