"""2633 読むだけの処理は同時に入れ、書く処理だけを1件ずつにするロックにすると、読む処理が9割のとき
待つ件の割合はどれだけ下がり、書く処理の待ちはどれだけ延びるのか？（ロックの待ち）

企画153の共通の場（場の種2625）：1秒400件・1時間・触るデータ1件。この場面はロックを表全体に1つにする。
読むだけの処理＝④＜0.9。比べる3つの決まり：
  全部を書くロック（来た順に並び、1件ずつ入る）
  読むだけの処理は同時に入れるロック・読む処理を先に入れる決まり（書く処理が持っていなければ、書く処理が待っていても入る）
  読むだけの処理は同時に入れるロック・来た順の決まり（後ろの処理は先を越さない）
場面の乱数は使わない（共通の場の処理に決まりを当てるだけ）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, fifo_single, sim_rw, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2633
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画153の共通の場（1秒400件・1時間、乱数 seed 2625）、表全体に1つのロック"
r4 = lambda x: round_half_up(float(x), 4)
RULES = [("excl", "全部を書くロック"), ("reader", "読む処理を先に入れる"), ("fifo", "来た順に入れる")]


def summ(w, rd):
    wr, ww = w[rd], w[~rd]
    return {
        "waited_pct": r4((w > 0).mean() * 100), "wait_mean": r4(w.mean()),
        "read_waited_pct": r4((wr > 0).mean() * 100), "write_waited_pct": r4((ww > 0).mean() * 100),
        "read_wait_mean": r4(wr.mean()), "write_wait_mean": r4(ww.mean()),
        "write_over_read_wait": r4(ww.mean() / wr.mean()) if wr.mean() > 0 else None,
        "read_wait_p99": r4(q_inv(wr, 0.99)), "write_wait_p99": r4(q_inv(ww, 0.99)),
        "write_wait_p999": r4(q_inv(ww, 0.999)), "write_wait_max": r4(ww.max()),
    }


def run_rules(F, read_share, key=None, rules=("excl", "reader", "fifo")):
    rd = F["u_read"] < read_share
    out = {"read_share_pct": r4(rd.mean() * 100)}
    raw = {}
    for nm in rules:
        if nm == "excl":
            w = fifo_single(F["t"], F["S"], key)["wait"]
        else:
            w = sim_rw(F["t"], F["S"], rd, key=key, policy=nm)["wait"]
        out[nm] = summ(w, rd)
        raw[nm] = w
    return out, raw, rd


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field(400)
    main_res, raw, rd = run_rules(F, 0.9)
    ex, rr = main_res["excl"], main_res["reader"]
    main_res["n_tx"] = int(len(F["t"]))
    main_res["n_read"] = int(rd.sum()); main_res["n_write"] = int((~rd).sum())
    main_res["two_views"] = {
        "write_wait_excl": ex["write_wait_mean"], "write_wait_reader": rr["write_wait_mean"],
        "write_wait_reader_over_excl": r4(raw["reader"][~rd].mean() / raw["excl"][~rd].mean()),
        "read_wait_reader": rr["read_wait_mean"],
        "write_over_read_reader": rr["write_over_read_wait"],
        "waited_pct_drop_points": r4(ex["waited_pct"] - rr["waited_pct"]),
        "waited_pct_ratio_reader_over_excl": r4(((raw["reader"] > 0).mean()) / ((raw["excl"] > 0).mean())),
    }
    out["main"] = main_res

    # 確かめ：読む割合5割・99%（3つの決まり）、1件ずつのロック（読む割合9割）
    robust = {"read90_table": main_res}
    for nm, share in (("read50_table", 0.5), ("read99_table", 0.99)):
        robust[nm], _, _ = run_rules(F, share)
    robust["read90_row"], _, _ = run_rules(F, 0.9, key=F["item"][:, 0], rules=("excl", "reader"))
    out["robust"] = {k: v for k, v in robust.items() if k != "read90_table"}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    rows = []
    for nm, lab in RULES:
        s = main_res[nm]
        rows.append({"rule": nm, "label": lab, **{k: s[k] for k in s}})
    wcsv(RES / "by_rule.csv", rows)
    rrows = []
    for case, lab in (("read50_table", "表全体・読む5割"), ("read90_table", "表全体・読む9割"),
                      ("read99_table", "表全体・読む99%"), ("read90_row", "1件ずつ・読む9割")):
        v = robust[case]
        for nm, rl in RULES:
            if nm in v:
                s = v[nm]
                rrows.append({"case": case, "label": lab, "rule": nm, "read_share_pct": v["read_share_pct"],
                              "waited_pct": s["waited_pct"], "write_wait_mean": s["write_wait_mean"],
                              "read_wait_mean": s["read_wait_mean"], "write_over_read_wait": s["write_over_read_wait"],
                              "write_waited_pct": s["write_waited_pct"], "read_waited_pct": s["read_waited_pct"],
                              "write_wait_p99": s["write_wait_p99"]})
    wcsv(RES / "robust.csv", rrows)

    # data：書く処理の待ちが x ms を超えた割合（3つの決まり）
    th = [0, 1, 2, 5, 10, 20, 30, 50, 100]
    drows = []
    for x in th:
        d = {"over_ms": x}
        for nm, _ in RULES:
            d[f"write_{nm}_pct"] = r4((raw[nm][~rd] > x).mean() * 100)
            d[f"read_{nm}_pct"] = r4((raw[nm][rd] > x).mean() * 100)
        drows.append(d)
    wcsv(DATA / "wait_over_ms.csv", drows)

    # 図1：待つ件の割合（全件・読む処理・書く処理）
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    groups = [("全件", "waited_pct"), ("読む処理", "read_waited_pct"), ("書く処理", "write_waited_pct")]
    cols = [GRAY, BLUE, ORANGE]
    xb = np.arange(len(groups)); wdt = 0.26
    for j, (nm, lab) in enumerate(RULES):
        vals = [main_res[nm][k] for _, k in groups]
        b = ax.bar(xb + (j - 1) * wdt, vals, wdt, color=cols[j], label=lab)
        for xx, v in zip(xb + (j - 1) * wdt, vals):
            ax.text(xx, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xb); ax.set_xticklabels([g for g, _ in groups])
    ax.set_ylabel("待った件の割合（%）"); ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("読む処理9割・表全体に1つのロック：待つ件の割合")
    save(fig, f"a{NO}_waited_share.png", SRC + "。読むだけの処理は89.98%")

    # 図2：2つの比べ（書く処理の待ち：全部書くロックと比べる／読む処理と比べる）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    a = axes[0]
    v = [ex["write_wait_mean"], rr["write_wait_mean"]]
    a.bar([0, 1], v, 0.55, color=[GRAY, ORANGE])
    for i, y in enumerate(v):
        a.text(i, y + 0.12, f"{y:.3f}ms", ha="center", va="bottom", fontsize=9.5)
    a.set_xticks([0, 1]); a.set_xticklabels(["全部を書くロック", "読む処理を\n同時に入れるロック"])
    a.set_ylabel("書く処理の平均の待ち（ms）"); a.set_ylim(0, 8.2)
    a.set_title(f"① 全部を書くロックと比べる：{main_res['two_views']['write_wait_reader_over_excl']:.3f}倍に縮む", fontsize=11)
    a = axes[1]
    v = [rr["read_wait_mean"], rr["write_wait_mean"]]
    a.bar([0, 1], v, 0.55, color=[BLUE, ORANGE])
    for i, y in enumerate(v):
        a.text(i, y + 0.05, f"{y:.3f}ms", ha="center", va="bottom", fontsize=9.5)
    a.set_xticks([0, 1]); a.set_xticklabels(["読む処理", "書く処理"])
    a.set_ylabel("平均の待ち（ms）"); a.set_ylim(0, 2.6)
    a.set_title(f"② 同じロックの読む処理と比べる：{rr['write_over_read_wait']:.2f}倍待つ", fontsize=11)
    fig.tight_layout()
    save(fig, f"a{NO}_write_wait_two_views.png", SRC + "。右は読む処理を先に入れる決まり")

    # 図3：読む割合を変える（書く処理の平均の待ち）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    cases = [("read50_table", "5割"), ("read90_table", "9割"), ("read99_table", "99%")]
    xb = np.arange(len(cases))
    for j, (nm, lab) in enumerate(RULES):
        axes[0].bar(xb + (j - 1) * wdt, [robust[c][nm]["write_wait_mean"] for c, _ in cases], wdt, color=cols[j], label=lab)
        axes[1].bar(xb + (j - 1) * wdt, [robust[c][nm]["waited_pct"] for c, _ in cases], wdt, color=cols[j], label=lab)
    for a, yl, tt in ((axes[0], "書く処理の平均の待ち（ms）", "書く処理の平均の待ち"),
                      (axes[1], "待った件の割合（%）", "待つ件の割合（全件）")):
        a.set_xticks(xb); a.set_xticklabels([f"読む{l}" for _, l in cases]); a.set_ylabel(yl); a.set_title(tt, fontsize=11)
    axes[1].set_ylim(0, 95)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, f"a{NO}_read_share.png", SRC + "。読む割合だけを変えた（来る時刻・持つ時間は同じ）", y=-0.1)
    print(json.dumps(out["field_check"]["all_equal"]), json.dumps(out["main"]["two_views"], ensure_ascii=False))


if __name__ == "__main__":
    main()
