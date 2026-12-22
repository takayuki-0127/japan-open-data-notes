"""2634 ロックが空くのを並んで待たず、空いていなければ1ms後に試し直す決まりにすると、試す回数と平均の待ちは、
並んで待つ決まりとどれだけ違うのか？（ロックの待ち）

企画153の共通の場（場の種2625）：1秒400件・1時間・触るデータ1件。この場面はロックを表全体に1つにする（場面1・11 と同じ所）。
並ぶ決まり：来た順に並んで待つ（試す回数は1回）。
試し直す決まり：空いていなければ1ms 後に試し直す（同じ時刻に試した件は来た順の番号の小さい方から）。
確かめ：1秒100・200件、1件ずつのロック（1秒400件）、試し直す間隔0.1・5ms（重いので最初の10分で、1ms も同じ10分で並べる）。
場面の乱数は使わない（共通の場の処理に決まりを当てるだけ）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, fifo_single, sim_poll, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2634
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画153の共通の場（乱数 seed 2625）"
r4 = lambda x: round_half_up(float(x), 4)


def compare(F, key=None, retry=1.0):
    a = fifo_single(F["t"], F["S"], key)
    b = sim_poll(F["t"], F["S"], key, retry=retry)
    wa, wb, tr = a["wait"], b["wait"], b["tries"]
    res = {
        "n_tx": int(len(wa)), "rate": F["rate"], "seconds": F["seconds"], "retry_ms": retry,
        "queue_wait_mean": r4(wa.mean()), "poll_wait_mean": r4(wb.mean()), "ratio_wait": r4(wb.mean() / wa.mean()),
        "queue_waited_pct": r4((wa > 0).mean() * 100), "poll_waited_pct": r4((wb > 0).mean() * 100),
        "queue_wait_p50": r4(q_inv(wa, 0.5)), "poll_wait_p50": r4(q_inv(wb, 0.5)),
        "queue_wait_p90": r4(q_inv(wa, 0.9)), "poll_wait_p90": r4(q_inv(wb, 0.9)),
        "queue_wait_p99": r4(q_inv(wa, 0.99)), "poll_wait_p99": r4(q_inv(wb, 0.99)),
        "queue_wait_max": r4(wa.max()), "poll_wait_max": r4(wb.max()),
        "queue_waited_only_mean": r4(wa[wa > 0].mean()), "poll_waited_only_mean": r4(wb[wb > 0].mean()),
        "tries_mean": r4(tr.mean()), "tries_failed_first_mean": r4(tr[tr > 1].mean()),
        "tries_p99": int(q_inv(tr, 0.99)), "tries_max": int(tr.max()), "tries_total": int(tr.sum()),
        "first_try_fail_pct": r4((tr > 1).mean() * 100),
    }
    return res, wa, wb, tr


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field(400)
    main_res, wa, wb, tr = compare(F)
    out["main"] = main_res

    # data：待ちが x ms を超えた割合、試す回数の分かれ方
    th = [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 200]
    wcsv(DATA / "wait_over_ms.csv", [{"over_ms": x, "queue_pct": r4((wa > x).mean() * 100),
                                      "poll_pct": r4((wb > x).mean() * 100)} for x in th])
    bins = [1, 2, 3, 6, 11, 21, 51, 101, 201, 501, 10_000]
    hrows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (tr >= lo) & (tr < hi)
        hrows.append({"tries_from": lo, "tries_to": hi - 1, "n_tx": int(m.sum()), "pct": r4(m.mean() * 100)})
    wcsv(DATA / "tries_hist.csv", hrows)
    del wa, wb, tr

    # 確かめ
    robust = {"table400_1h": main_res}
    for nm, rate in (("table100_1h", 100), ("table200_1h", 200)):
        robust[nm] = compare(make_field(rate))[0]
    robust["row400_1h"] = compare(F, key=F["item"][:, 0])[0]
    G = make_field(400, 600)
    for nm, r in (("table400_10min_retry0.1", 0.1), ("table400_10min_retry1", 1.0), ("table400_10min_retry5", 5.0)):
        robust[nm] = compare(G, retry=r)[0]
    out["robust"] = {k: v for k, v in robust.items() if k != "table400_1h"}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    labels = {"table100_1h": "表全体・1秒100件", "table200_1h": "表全体・1秒200件", "table400_1h": "表全体・1秒400件",
              "row400_1h": "1件ずつ・1秒400件", "table400_10min_retry0.1": "表全体・400件・最初の10分・0.1ms",
              "table400_10min_retry1": "表全体・400件・最初の10分・1ms", "table400_10min_retry5": "表全体・400件・最初の10分・5ms"}
    keys = ["queue_wait_mean", "poll_wait_mean", "ratio_wait", "queue_waited_pct", "poll_waited_pct", "queue_wait_p99",
            "poll_wait_p99", "tries_mean", "tries_failed_first_mean", "tries_max"]
    wcsv(RES / "robust.csv", [{"case": c, "label": labels[c], "rate": v["rate"], "seconds": v["seconds"],
                               "retry_ms": v["retry_ms"], **{k: v[k] for k in keys}} for c, v in robust.items()])

    m = main_res
    # 図1：平均の待ちと分位点
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    labs = ["平均", "中央値", "90%点", "99%点"]
    qa = [m["queue_wait_mean"], m["queue_wait_p50"], m["queue_wait_p90"], m["queue_wait_p99"]]
    pb = [m["poll_wait_mean"], m["poll_wait_p50"], m["poll_wait_p90"], m["poll_wait_p99"]]
    xb = np.arange(4); wdt = 0.36
    ax.bar(xb - wdt / 2, qa, wdt, color=GRAY, label="来た順に並んで待つ")
    ax.bar(xb + wdt / 2, pb, wdt, color=ORANGE, label="空いていなければ1ms 後に試し直す")
    for xx, v in list(zip(xb - wdt / 2, qa)) + list(zip(xb + wdt / 2, pb)):
        ax.text(xx, v + 1.2, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xb); ax.set_xticklabels(labs); ax.set_ylabel("待ち（ms）"); ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("表全体に1つのロック・1秒400件：待ちの長さ（全件）")
    save(fig, f"a{NO}_wait_queue_vs_retry.png", SRC + "。1時間・1,440,659件")

    # 図2：試す回数の分かれ方
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    names = [f"{h['tries_from']}" if h["tries_from"] == h["tries_to"] else
             (f"{h['tries_from']}〜{h['tries_to']}" if h["tries_to"] < 9999 else f"{h['tries_from']}〜") for h in hrows]
    vals = [h["pct"] for h in hrows]
    ax.bar(np.arange(len(vals)), vals, 0.7, color=ORANGE)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.6, f"{v:.2f}%" if v >= 0.01 else f"{v:.4f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(names, fontsize=9)
    ax.set_xlabel("1件が試した回数"); ax.set_ylabel("件の割合（%）"); ax.set_ylim(0, max(vals) * 1.15)
    ax.set_title(f"1ms 後に試し直す決まり：試す回数（平均{m['tries_mean']:.2f}回、最大{m['tries_max']}回）")
    save(fig, f"a{NO}_tries_hist.png", SRC + "。表全体に1つのロック・1秒400件・1時間。並ぶ決まりでは全件が1回")

    # 図3：置き方を変えた確かめ（平均の待ちの比と試す回数）
    order = ["table100_1h", "table200_1h", "table400_1h", "row400_1h",
             "table400_10min_retry0.1", "table400_10min_retry1", "table400_10min_retry5"]
    short = ["表全体\n100件", "表全体\n200件", "表全体\n400件", "1件ずつ\n400件", "10分\n0.1ms", "10分\n1ms", "10分\n5ms"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    rv = [robust[c]["ratio_wait"] for c in order]
    tv = [robust[c]["tries_mean"] for c in order]
    cols = [LIGHT, LIGHT, ORANGE, GREEN, GRAY, GRAY, GRAY]
    axes[0].bar(np.arange(7), rv, 0.65, color=cols)
    axes[0].axhline(1, color=INK, lw=0.8)
    for i, v in enumerate(rv):
        axes[0].text(i, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("平均の待ち：試し直す÷並ぶ（倍）"); axes[0].set_title("平均の待ちの比", fontsize=11)
    axes[1].bar(np.arange(7), tv, 0.65, color=cols)
    axes[1].set_yscale("log")
    for i, v in enumerate(tv):
        axes[1].text(i, v * 1.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylabel("1件の平均の試す回数（回、対数目盛）"); axes[1].set_title("試す回数（並ぶ決まりは1回）", fontsize=11)
    axes[1].set_ylim(0.8, max(tv) * 2.2)
    axes[1].set_yticks([1, 2, 5, 10, 20, 50, 100]); axes[1].set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
    axes[1].minorticks_off()
    for a in axes:
        a.set_xticks(np.arange(7)); a.set_xticklabels(short, fontsize=8.5)
    axes[0].set_ylim(0, max(rv) * 1.15)
    fig.tight_layout()
    save(fig, f"a{NO}_robust.png", SRC + "。「10分」は1秒400件・表全体の最初の10分で、数字は試し直す間隔。ほかは1時間・間隔1ms")
    print(out["field_check"]["all_equal"], json.dumps({k: m[k] for k in ("queue_wait_mean", "poll_wait_mean", "ratio_wait", "tries_mean")}))


if __name__ == "__main__":
    main()
