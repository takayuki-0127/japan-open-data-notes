"""2708 送り直しを3回までにすると、最後まで届かない知らせは何%で、通り道を使う量のうち送り直しの分は何%なのか？（送信のぶつかり）

企画159の共通の場（場の種2697、1,000台・1分に1回・20時間、好きな時に送る）。
でたらめに0〜100ms 待って送り直す、送り直しは3回まで（sim_retry(t0, rng, wait="rand", max_retry=3)、
rng=np.random.default_rng(2708) を20時間で順に使う）。「届かない」＝4回送ってどれも消えた。
「送り直しの分」＝全部の送りのうち2回目以降の送りの割合（どの送りも10ms なので使う時間の割合と同じ）。
比べる式：1回ごとに独立に28.366% で消えると置くと、4回とも消える割合は 0.28366^4（目安）。
確かめ（最初の5時間、決まりごとに rng=default_rng(2708) を作り直す）：送り直し1・2・3・5回、750台（台0〜749）、
待つ時間を2倍にする決まり、待つ幅を0〜50ms・0〜200ms、送り直しなし（max_retry=0）が collide と同じになること。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, sim_retry, collide, field_check, FIELD_EXPECTED, round_half_up, MSG_MS, HOUR_MS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2708
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の、たくさんの機器が1つの通り道へ短い知らせを送る場（企画159の共通の場、場の種2697、送り直しの種{NO}）"
R = round_half_up


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x[k] is None else f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def run_limit(Fs, seed, max_retry=3, wait="rand", devmax=None, rand_ms=100.0, keep=False):
    rng = np.random.default_rng(seed)
    nmsg = und = sends = resend = 0
    by_k_sent = np.zeros(max_retry + 1, np.int64); by_k_ok = np.zeros(max_retry + 1, np.int64)
    per_hour = []; sends_by_10min = np.zeros(6, np.int64); msgs_by_10min = np.zeros(6, np.int64)
    und_by_10min = np.zeros(6, np.int64)
    first_ok_dev_share = []
    for h, r in enumerate(Fs):
        t0 = r["t"] if devmax is None else r["t"][r["dev"] < devmax]
        x = sim_retry(t0, rng, wait=wait, max_retry=max_retry, rand_ms=rand_ms)
        u = int(np.isnan(x["done"]).sum()); s = len(x["start"]); rs = int((x["k"] >= 1).sum())
        nmsg += len(t0); und += u; sends += s; resend += rs
        by_k_sent += np.bincount(x["k"], minlength=max_retry + 1)
        by_k_ok += np.bincount(x["k"][x["ok"]], minlength=max_retry + 1)
        per_hour.append({"hour": h + 1, "n_msg": len(t0), "sends": s, "undeliv_pct": u / len(t0) * 100,
                         "resend_share_pct": rs / s * 100, "use_pct": s * MSG_MS / HOUR_MS * 100,
                         "first_send_lost_pct": float((~x["ok"][x["k"] == 0]).mean() * 100)})
        seg = np.minimum((x["start"] // 600000).astype(np.int64), 5)
        sends_by_10min += np.bincount(seg, minlength=6)
        sm = np.minimum((np.asarray(t0) // 600000).astype(np.int64), 5)
        msgs_by_10min += np.bincount(sm, minlength=6)
        und_by_10min += np.bincount(sm[np.isnan(x["done"])], minlength=6)
    lost_k = 1 - by_k_ok / np.maximum(by_k_sent, 1)          # k回目の送り（0 が最初）が消えた割合
    out = {"seed": seed, "hours": len(Fs), "n_dev": 1000 if devmax is None else devmax, "wait": wait, "rand_ms": rand_ms,
           "max_retry": max_retry, "n_msg": nmsg, "undeliv_pct": und / nmsg * 100, "resend_share_pct": resend / sends * 100,
           "sends_per_msg": sends / nmsg, "use_pct": sends * MSG_MS / (len(Fs) * HOUR_MS) * 100,
           "deliv_pct": 100 - und / nmsg * 100,
           "lost_by_k_pct": [float(v * 100) for v in lost_k], "sent_by_k": [int(v) for v in by_k_sent],
           "chain_product_pct": float(np.prod(lost_k) * 100)}
    if keep:
        out["_per_hour"] = per_hour
        out["_by_10min"] = [{"minute_from": 10 * i, "use_pct": sends_by_10min[i] * MSG_MS / (len(Fs) * 600000) * 100,
                             "undeliv_pct": und_by_10min[i] / msgs_by_10min[i] * 100} for i in range(6)]
    return out


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    lost0 = np.concatenate([collide(r["t"]) for r in F]).mean()

    # 主な値：1,000台・20時間・送り直し3回まで
    m = run_limit(F, NO, 3, keep=True)
    per_hour = m.pop("_per_hour"); by10 = m.pop("_by_10min")
    G_meas = m["use_pct"] / 100
    lk = np.array(m["lost_by_k_pct"]) / 100
    m.update({
        "no_retry_lost_pct": lost0 * 100,
        "indep_approx_pct": lost0 ** 4 * 100,                                  # 独立に28.366%で4回とも消える
        "counted_over_indep": m["undeliv_pct"] / (lost0 ** 4 * 100),
        "indep_at_measured_use_pct": (1 - np.exp(-2 * G_meas)) ** 4 * 100,   # 送り直しで増えた量で、独立に消えると置いた目安
        "formula_lost_at_measured_use_pct": (1 - np.exp(-2 * G_meas)) * 100,
        "first_send_lost_pct": lk[0] * 100,
        "indep_first_send_lost_pct": lk[0] ** 4 * 100,                          # 最初の送りの消える割合で独立と置く
        "hour_undeliv_min": min(h["undeliv_pct"] for h in per_hour), "hour_undeliv_max": max(h["undeliv_pct"] for h in per_hour),
        "hour_use_min": min(h["use_pct"] for h in per_hour), "hour_use_max": max(h["use_pct"] for h in per_hour),
    })
    out["main"] = m
    t_main = time.time() - t0

    # 確かめ：最初の5時間
    F5 = F[:5]
    rob = []
    for mr in [0, 1, 2, 3, 5]:
        rob.append(run_limit(F5, NO, mr))
    rob.append(run_limit(F5, NO, 3, devmax=750))
    rob.append(run_limit(F5, NO, 3, wait="double"))
    for w in [50.0, 200.0]:
        rob.append(run_limit(F5, NO, 3, rand_ms=w))
    out["robust_5h"] = rob
    x0 = sim_retry(F[0]["t"], np.random.default_rng(1), max_retry=0)
    out["check_no_retry_equals_collide"] = bool((x0["ok"] == ~collide(F[0]["t"])).all())

    keys = ["hours", "n_dev", "wait", "rand_ms", "max_retry", "n_msg", "undeliv_pct", "resend_share_pct", "sends_per_msg",
            "use_pct", "chain_product_pct"]
    wcsv(RES / "robust_5h.csv", [{k: x[k] for k in keys} for x in [m] + rob])
    wcsv(RES / "per_hour.csv", per_hour)
    wcsv(RES / "by_10min.csv", by10)
    wcsv(RES / "lost_by_try.csv", [{"try": k + 1, "sent": m["sent_by_k"][k], "lost_pct": m["lost_by_k_pct"][k]} for k in range(4)])
    with open(DATA / "limit_sweep_5h.csv", "w", encoding="utf-8") as f:
        f.write("max_retry,undeliv_pct,resend_share_pct,use_pct\n")
        for x in rob[:5]:
            f.write(f"{x['max_retry']},{x['undeliv_pct']:.6f},{x['resend_share_pct']:.6f},{x['use_pct']:.6f}\n")

    # ---- 図1：独立と置いた目安と数えた値 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    lab = ["独立に28.366%で\n4回とも消える", "送り直しで増えた量で\n独立に4回とも消える", "最初の送りの割合で\n独立に4回とも消える", "数えた値\n（20時間）"]
    val = [m["indep_approx_pct"], m["indep_at_measured_use_pct"], m["indep_first_send_lost_pct"], m["undeliv_pct"]]
    b = ax.bar(lab, val, color=[LIGHT, GRAY, GRAY, ORANGE], width=0.55)
    for bb, v in zip(b, val):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.25, f"{v:.3f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 15); ax.set_ylabel("最後まで届かない知らせ（%）")
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title("独立と置いた目安0.647%に対し、数えると12.350%")
    save(fig, f"a{NO}_indep_vs_counted.png", SRC + "。1,000台・20時間、送り直し3回まで、でたらめに0〜100ms 待つ")

    # ---- 図2：何回目の送りか ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    kk = np.arange(1, 5)
    ax.bar(kk, m["lost_by_k_pct"], color=[BLUE, ORANGE, ORANGE, ORANGE], width=0.55)
    for k_, v in zip(kk, m["lost_by_k_pct"]):
        ax.text(k_, v + 1, f"{v:.3f}%", ha="center", fontsize=10)
    ax.axhline(lost0 * 100, color=INK, ls="--", lw=1, label=f"送り直しなしで消える割合 {lost0 * 100:.3f}%")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_xticks(kk); ax.set_xticklabels(["1回目\n（最初の送り）", "2回目", "3回目", "4回目"])
    ax.set_ylim(0, 100); ax.set_ylabel("その回の送りが消えた割合（%）")
    ax.set_title("送り直しの送りは、最初の送りより消えやすい")
    save(fig, f"a{NO}_lost_by_try.png", SRC + "。20時間")

    # ---- 図3：上限を変える（最初の5時間） ----
    fig, ax1 = plt.subplots(figsize=(7.2, 4.0))
    mrs = [x["max_retry"] for x in rob[:5]]
    ax1.plot(mrs, [x["undeliv_pct"] for x in rob[:5]], "o-", color=ORANGE, label="最後まで届かない知らせ")
    ax1.plot(mrs, [x["resend_share_pct"] for x in rob[:5]], "s-", color=BLUE, label="送りのうち送り直しの分")
    for x in rob[:5]:
        ax1.annotate(f"{x['undeliv_pct']:.1f}", (x["max_retry"], x["undeliv_pct"]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5, color=ORANGE)
        ax1.annotate(f"{x['resend_share_pct']:.1f}", (x["max_retry"], x["resend_share_pct"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color=BLUE)
    ax1.set_xticks(mrs); ax1.set_xlabel("送り直しの上限（回）"); ax1.set_ylabel("%")
    ax1.set_ylim(0, 70)
    ax1.set_title("上限を2回から5回にしても、届かない割合はほぼ変わらない")
    ax1.legend(fontsize=9, frameon=False, loc="center right")
    save(fig, f"a{NO}_limit_sweep.png", SRC + "。最初の5時間、0回は送り直しなし")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({"all_equal": out["field_check"]["all_equal"], "undeliv": R(m["undeliv_pct"], 3),
                      "resend": R(m["resend_share_pct"], 3), "main_sec": round(t_main, 1), "sec": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
