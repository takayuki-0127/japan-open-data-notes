"""2687 返す窓口を4つから8つに倍にすると、受け取りの列が消えるまでの時間は半分になるのか、窓口をいくつにすると最後の人が来る頃（終わってから30分）まで縮むのか？（荷物の預かり）

企画158の共通の場（場の種2685）の100日をそのまま使い、返す窓口の数だけを2〜20に変えて（預ける窓口は4つのまま）、
受け取りの列が消えるまでの時間を数える。build_day(D, c_out=c)。
確かめ：返す手の時間8秒を6・10秒、預ける割合2割・4割、最後の人が来る時刻（100日の平均）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as C
from common import (iter_field, build_day, field_check, q_inv, FIELD_EXPECTED, END_S, WALK_MPS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2687
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画158の共通の場（来る人5,000・預ける3割・預ける窓口4つ・100日、乱数 seed 2685）"
CS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 17, 18, 19, 20)
LIMIT_MIN = 30.0


def clear_for(DS, c, **kw):
    v, f = [], []
    for D in DS:
        B = build_day(D, c_out=c, **kw)
        v.append(B["clear_s"] / 60)
        f.append(B["n"] * float(B["ret_svc"].mean()) / c / 60)
    v = np.array(v)
    return {"c_out": c, "clear_mean_min": float(v.mean()), "clear_q10_min": float(q_inv(v, 0.1)),
            "clear_q90_min": float(q_inv(v, 0.9)), "clear_max_min": float(v.max()),
            "days_within_30": int((v <= LIMIT_MIN).sum()), "formula_mean_min": float(np.mean(f))}


def first_within(DS, start, **kw):
    """列が消えるまでの平均が30分以内になる、いちばん少ない返す窓口の数。
    start（4つのときの値から反比例で見込んだ数）から1つずつ増やし、start ですでに30分以内なら1つずつ減らす"""
    c = start
    r = clear_for(DS, c, **kw)
    if r["clear_mean_min"] <= LIMIT_MIN:
        while True:
            prev = clear_for(DS, c - 1, **kw)
            if prev["clear_mean_min"] > LIMIT_MIN:
                return c, r, prev
            c, r = c - 1, prev
    while True:
        nxt = clear_for(DS, c + 1, **kw)
        if nxt["clear_mean_min"] <= LIMIT_MIN:
            return c + 1, nxt, r
        c, r = c + 1, nxt


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    DS = list(iter_field())
    rows = [clear_for(DS, c) for c in CS]
    base4 = [r for r in rows if r["c_out"] == 4][0]["clear_mean_min"]
    for r in rows:
        r["ratio_to_4"] = r["clear_mean_min"] / base4
        r["ideal_ratio_4_over_c"] = 4.0 / r["c_out"]
    B4 = [build_day(D) for D in DS]
    last = np.array([(b["t_out"].max() - END_S) / 60 for b in B4])
    walk = np.array([float((2.0 * b["dist"] / WALK_MPS).mean()) for b in B4])
    svc = np.array([float(b["ret_svc"].mean()) for b in B4])
    within = [r["c_out"] for r in rows if r["clear_mean_min"] <= LIMIT_MIN]
    r8 = [r for r in rows if r["c_out"] == 8][0]
    out["main"] = {"by_c": rows, "clear_4_min": base4, "clear_8_min": r8["clear_mean_min"], "ratio_8_to_4": r8["ratio_to_4"],
                   "first_c_within_30": min(within), "last_arrival_mean_min": float(last.mean()),
                   "last_arrival_min_min": float(last.min()), "last_arrival_max_min": float(last.max()),
                   "ret_svc_mean_s": float(svc.mean()), "ret_walk_mean_s": float(walk.mean()),
                   "ret_walk_share": float(walk.mean() / svc.mean())}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：手の時間・預ける割合ごとに、4つ・8つと30分以内になる数 ----
    robust = []
    def add(name, **kw):
        r4 = clear_for(DS, 4, **kw)["clear_mean_min"]; r8_ = clear_for(DS, 8, **kw)["clear_mean_min"]
        c, rc, rp = first_within(DS, max(2, int(4 * r4 / LIMIT_MIN)), **kw)
        robust.append({"variant": name, "clear_4_min": r4, "clear_8_min": r8_, "ratio_8_to_4": r8_ / r4,
                       "first_c_within_30": c, "clear_at_first_c_min": rc["clear_mean_min"],
                       "clear_at_first_c_minus1_min": rp["clear_mean_min"]})
    add("共通の場（手の時間8秒・3割）")
    for rb in (6.0, 10.0):
        C.RET_BASE = rb
        add(f"返す手の時間 {rb:g}秒")
    C.RET_BASE = 8.0
    for p in (0.2, 0.4):
        add(f"預ける割合{int(p * 10)}割", p=p)
    out["robust"] = robust

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_counters.csv", rows)
    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "days_last_arrival.csv", [{"day": k + 1, "n_dep": int(b["n"]), "last_arrival_min": float(x),
                                           "clear_4_min": b["clear_s"] / 60} for k, (b, x) in enumerate(zip(B4, last))])

    # ---- 図1：返す窓口の数と列が消えるまで ----
    cc = np.array([r["c_out"] for r in rows]); vv = np.array([r["clear_mean_min"] for r in rows])
    fm = np.array([r["formula_mean_min"] for r in rows])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.plot(cc, fm, color=GRAY, lw=1.2, ls="--", label="式の目安：人数×返す1件の平均÷窓口の数")
    ax.plot(cc, vv, color=BLUE, lw=2, marker="o", ms=5, label="列が消えるまで（100日の平均）")
    ax.axhline(LIMIT_MIN, color=ORANGE, lw=1, ls=":")
    ax.text(2.2, LIMIT_MIN - 12, "点線：終わってから30分（最後の人が来る頃）", color=ORANGE, fontsize=9, ha="left")
    for c in (4, 8, min(within)):
        y = [r["clear_mean_min"] for r in rows if r["c_out"] == c][0]
        off = (8, 10) if c < 16 else (-28, -16)
        ax.annotate(f"{c}{'つ' if c < 10 else '個'}：{y:.1f}分", (c, y), xytext=off, textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlim(0, 21); ax.set_ylim(0, vv.max() * 1.08)
    ax.set_xticks(range(2, 21, 2))
    ax.set_xlabel("返す窓口の数（預ける窓口は4つのまま）"); ax.set_ylabel("列が消えるまで（分、終わってから）")
    ax.set_title("窓口を倍にするとほぼ半分、30分を切るのは18から")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, f"a{NO}_clear_by_counters.png", SRC)

    # ---- 図2：4つを1としたときの比と 4÷窓口の数 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    rr = np.array([r["ratio_to_4"] for r in rows])
    ax.plot(cc, 4.0 / cc, color=GRAY, lw=1.2, ls="--", label="4÷窓口の数（ちょうど反比例）")
    ax.plot(cc, rr, color=BLUE, lw=2, marker="o", ms=5, label="列が消えるまで÷4つのとき")
    i8 = list(cc).index(8)
    ax.annotate(f"8つ：{rr[i8]:.3f}倍", (8, rr[i8]), xytext=(10, 14), textcoords="offset points", fontsize=9)
    ax.set_xlim(0, 21); ax.set_ylim(0, 2.1); ax.set_xticks(range(2, 21, 2))
    ax.set_xlabel("返す窓口の数"); ax.set_ylabel("4つのときを1とした比")
    ax.set_title("窓口が多くなると、反比例の線より上に離れていく")
    ax.legend(fontsize=9, frameon=False)
    save(fig, f"a{NO}_ratio_to_4.png", SRC)

    # ---- 図3：確かめ ----
    names = ["共通の場", "手の時間\n6秒", "手の時間\n10秒", "預ける\n2割", "預ける\n4割"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    xx = np.arange(len(robust))
    vals = [r["ratio_8_to_4"] for r in robust]
    axes[0].bar(xx, vals, color=[BLUE, LIGHT, LIGHT, GREEN, GREEN], width=0.6)
    for xi, v in zip(xx, vals):
        axes[0].text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5)
    axes[0].axhline(0.5, color=GRAY, lw=1, ls="--")
    axes[0].set_ylim(0, 0.65); axes[0].set_xticks(xx); axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].set_title("8つ÷4つ（列が消えるまで）", fontsize=10.5)
    vals = [r["first_c_within_30"] for r in robust]
    axes[1].bar(xx, vals, color=[BLUE, LIGHT, LIGHT, GREEN, GREEN], width=0.6)
    for xi, v in zip(xx, vals):
        axes[1].text(xi, v + 0.4, f"{v}", ha="center", fontsize=9)
    axes[1].set_ylim(0, max(vals) * 1.2); axes[1].set_xticks(xx); axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].set_title("30分以内になる返す窓口の数", fontsize=10.5)
    fig.suptitle("倍でほぼ半分はどの置き方でも同じ、30分を切る数は置き方で動く", y=1.03)
    save(fig, f"a{NO}_robust.png", SRC + "。30分以内＝列が消えるまでの100日の平均が30分以下")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
