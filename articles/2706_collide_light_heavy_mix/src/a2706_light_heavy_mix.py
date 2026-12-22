"""2706 1分に0.1回しか送らない台1,900台と10回送る台100台がまざると、台ごとの届く割合はどれだけ違うのか？（送信のぶつかり）

make_field(seed=2706, runs=20, n_dev=2000, rate=[0.1]×1,900＋[10]×100)（台0〜1,899 が少ない台、1,900〜1,999 が多い台）。
好きな時に送る、送り直しなし。台ごとの届く割合＝その台の届いた知らせ÷送った知らせ（20時間まとめてと、1時間ごと）。
確かめ（場を作り直す。seed=270600+k、5時間）：k=1 2,000台が同じ0.595回（合計が主な場と同じ）、
k=2 2,000台が1分に1回、k=3 少ない台1,000台＋多い台190台（合計は2,000台が1分に1回と同じ）、k=4・5 主な場の作り直し。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, collide, field_check, FIELD_EXPECTED, round_half_up, q_inv, MSG_MS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2706
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の、たくさんの機器が1つの通り道へ短い知らせを送る場（企画159、場の種{NO}）"
R = round_half_up


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(("" if x[k] is None else f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k])) for k in ks) + "\n")


def run_mix(F, n_dev):
    """台ごとに 20時間の届いた数・送った数と、1時間ごとの届く割合（送らなかった時間は nan）"""
    okd = np.zeros(n_dev); nd = np.zeros(n_dev); hr = []
    for r in F:
        h = collide(r["t"])
        a = np.bincount(r["dev"][~h], minlength=n_dev); b = np.bincount(r["dev"], minlength=n_dev)
        okd += a; nd += b
        with np.errstate(invalid="ignore", divide="ignore"):
            hr.append(np.where(b > 0, a / np.maximum(b, 1) * 100, np.nan))
    return okd, nd, np.array(hr)


def summary(F, n_light, n_heavy, r_light, r_heavy, seed):
    n_dev = n_light + n_heavy
    okd, nd, hr = run_mix(F, n_dev)
    L = slice(0, n_light); H = slice(n_light, n_dev)
    G = (n_light * r_light + n_heavy * r_heavy) / 60000 * MSG_MS
    out = {"seed": seed, "hours": len(F), "n_light": n_light, "rate_light": r_light, "n_heavy": n_heavy, "rate_heavy": r_heavy,
           "use_set_pct": G * 100, "use_meas_pct": nd.sum() * MSG_MS / (len(F) * 3_600_000) * 100,
           "formula_deliv_pct": np.exp(-2 * G) * 100, "all_deliv_pct": okd.sum() / nd.sum() * 100}
    out["light_deliv_pct"] = okd[L].sum() / nd[L].sum() * 100 if n_light else None
    out["heavy_deliv_pct"] = okd[H].sum() / nd[H].sum() * 100 if n_heavy else None
    out["diff_pt"] = (out["light_deliv_pct"] - out["heavy_deliv_pct"]) if n_light and n_heavy else None
    out["heavy_traffic_share_pct"] = nd[H].sum() / nd.sum() * 100
    return out, okd, nd, hr


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rate = np.r_[np.full(1900, 0.1), np.full(100, 10.0)]
    F = make_field(seed=NO, runs=20, n_dev=2000, rate=rate)
    m, okd, nd, hr = summary(F, 1900, 100, 0.1, 10.0, NO)
    dev20 = okd / nd * 100
    hl_all = hr[:, :1900]; hh_all = hr[:, 1900:]
    hl = hl_all[~np.isnan(hl_all)]; hh = hh_all[~np.isnan(hh_all)]
    sends_l = nd[:1900] / 20
    m.update({
        "light_msgs": int(nd[:1900].sum()), "heavy_msgs": int(nd[1900:].sum()),
        "light_sends_per_hour_mean": float(nd[:1900].sum() / (1900 * 20)), "heavy_sends_per_hour_mean": float(nd[1900:].sum() / (100 * 20)),
        "light_dev20": {"q10": float(q_inv(dev20[:1900], .1)), "q50": float(q_inv(dev20[:1900], .5)), "q90": float(q_inv(dev20[:1900], .9)),
                        "min": float(dev20[:1900].min()), "max": float(dev20[:1900].max())},
        "heavy_dev20": {"q10": float(q_inv(dev20[1900:], .1)), "q50": float(q_inv(dev20[1900:], .5)), "q90": float(q_inv(dev20[1900:], .9)),
                        "min": float(dev20[1900:].min()), "max": float(dev20[1900:].max())},
        "light_hour": {"q10": float(q_inv(hl, .1)), "q50": float(q_inv(hl, .5)), "q90": float(q_inv(hl, .9))},
        "heavy_hour": {"q10": float(q_inv(hh, .1)), "q50": float(q_inv(hh, .5)), "q90": float(q_inv(hh, .9)),
                       "min": float(hh.min()), "max": float(hh.max())},
        "light_hour_no_send_pct": float(np.isnan(hl_all).mean() * 100),
        "light_hour_0pct_pct": float((hl == 0).mean() * 100), "light_hour_100pct_pct": float((hl == 100).mean() * 100),
        "heavy_hour_0pct_pct": float((hh == 0).mean() * 100), "heavy_hour_100pct_pct": float((hh == 100).mean() * 100),
        "light_hour_mean_of_shares": float(hl.mean()), "heavy_hour_mean_of_shares": float(hh.mean()),
    })
    # 1時間ごとの、少ない台の割合の平均を「送った数」で分けて見る
    by_n = []
    cnt_l = np.array([np.bincount(r["dev"], minlength=2000)[:1900] for r in F])
    for k in range(0, 13):
        sel = (cnt_l == k) if k < 12 else (cnt_l >= 12)
        vals = hl_all[sel]
        row = {"sends_in_hour": (f"{k}" if k < 12 else "12以上"), "device_hours": int(sel.sum()),
               "share_pct": float(sel.mean() * 100)}
        v = vals[~np.isnan(vals)]
        row["deliv_mean_pct"] = float(v.mean()) if len(v) else None
        row["share_0pct"] = float((v == 0).mean() * 100) if len(v) else None
        row["share_100pct"] = float((v == 100).mean() * 100) if len(v) else None
        by_n.append(row)
    out["main"] = m
    out["light_by_sends_in_hour"] = by_n

    # 確かめ
    rob = []
    configs = [(1, 2000, 0, 1190 / 2000, 0.0), (2, 2000, 0, 1.0, 0.0), (3, 1000, 190, 0.1, 10.0),
               (4, 1900, 100, 0.1, 10.0), (5, 1900, 100, 0.1, 10.0)]
    for k, nl, nh, rl, rh in configs:
        rr = np.r_[np.full(nl, rl), np.full(nh, rh)]
        Fx = make_field(seed=NO * 100 + k, runs=5, n_dev=nl + nh, rate=rr)
        s, _, _, _ = summary(Fx, nl, nh, rl, rh, NO * 100 + k)
        rob.append(s)
    out["robust"] = rob

    keys = ["seed", "hours", "n_light", "rate_light", "n_heavy", "rate_heavy", "use_set_pct", "use_meas_pct",
            "formula_deliv_pct", "all_deliv_pct", "light_deliv_pct", "heavy_deliv_pct", "diff_pt", "heavy_traffic_share_pct"]
    wcsv(RES / "robust.csv", [{k: x[k] for k in keys} for x in [m] + rob])
    wcsv(RES / "light_by_sends_in_hour.csv", by_n)
    with open(DATA / "device_20h.csv", "w", encoding="utf-8") as f:
        f.write("dev,group,sent,delivered,deliv_pct\n")
        for d in range(2000):
            f.write(f"{d},{'少ない台' if d < 1900 else '多い台'},{int(nd[d])},{int(okd[d])},{dev20[d]:.6f}\n")

    # ---- 図1：1時間ごとの台の届く割合の分かれ方 ----
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bins = np.linspace(0, 100, 21)
    ax.hist(hl, bins=bins, weights=np.full(len(hl), 100 / len(hl)), color=BLUE, alpha=0.75, label="少ない台（1分に0.1回、1,900台）")
    ax.hist(hh, bins=bins, weights=np.full(len(hh), 100 / len(hh)), color=ORANGE, alpha=0.75, label="多い台（1分に10回、100台）")
    ax.set_xlabel("その台のその1時間の届く割合（%、5%刻み）"); ax.set_ylabel("台×1時間のうちの割合（%）")
    ax.set_title("1時間ごとに見ると、少ない台の割合は0〜100%に大きく振れる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_hour_share_hist.png", SRC + "。20時間。少ない台は送った1時間だけ")

    # ---- 図2：20時間まとめた台ごと ----
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bins = np.linspace(50, 85, 36)
    ax.hist(dev20[:1900], bins=bins, weights=np.full(1900, 100 / 1900), color=BLUE, alpha=0.75, label="少ない台（1分に0.1回、1,900台）")
    ax.hist(dev20[1900:], bins=bins, weights=np.full(100, 100 / 100), color=ORANGE, alpha=0.75, label="多い台（1分に10回、100台）")
    ax.axvline(m["formula_deliv_pct"], color=INK, ls="--", lw=1)
    ax.text(m["formula_deliv_pct"] + 1.3, ax.get_ylim()[1] * 0.9, f"目安 {m['formula_deliv_pct']:.3f}%", fontsize=9)
    ax.set_xlabel("その台の20時間の届く割合（%、1%刻み）"); ax.set_ylabel("台のうちの割合（%）")
    ax.set_title("20時間まとめると、どちらの台も目安のまわりに集まる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_device_20h_hist.png", SRC + "。20時間")

    # ---- 図3：少ない台の、1時間に送った数ごとの届く割合 ----
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    lab = [r["sends_in_hour"] for r in by_n[1:]]
    x = np.arange(len(lab))
    ax.bar(x - 0.2, [r["share_0pct"] for r in by_n[1:]], 0.4, color=GRAY, label="その1時間に1つも届かなかった")
    ax.bar(x + 0.2, [r["share_100pct"] for r in by_n[1:]], 0.4, color=GREEN, label="その1時間に全部届いた")
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_xlabel("少ない台がその1時間に送った知らせの数"); ax.set_ylabel("台×1時間のうちの割合（%）")
    ax.set_title("送った数が少ない1時間ほど、0%か100%に振れる")
    ax.legend(fontsize=9, frameon=False)
    save(fig, f"a{NO}_light_by_sends.png", SRC + "。少ない台1,900台×20時間")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({"all_equal": out["field_check"]["all_equal"], "light": R(m["light_deliv_pct"], 3),
                      "heavy": R(m["heavy_deliv_pct"], 3), "sec": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
