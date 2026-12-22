"""2653 線を10件から30件に上げると、誤って隠す数は何分の1になり、見逃す数は何倍になるのか？（通報の数）

企画155の共通の場（場の種2649）。通報が線（件数）に届いたらすぐ隠す。線10件と30件で、
誤って隠した数（外れない投稿を隠した件数）と見逃した数（外れる投稿を30日のうちに隠さなかった件数）を比べる。
確かめ：線1〜30件の並び、線3→10件、見られる数の帯ごと、場の作り直し（265301〜265305）、
外れない投稿の通報の割合0.005%・0.02%。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, tally, field_check, FIELD_EXPECTED, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN)

NO = 2653
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の投稿のできる場（場の種2649）"
BANDS = [(0, 1_000, "〜1,000回"), (1_000, 10_000, "1,000〜1万回"), (10_000, 100_000, "1万〜10万回"),
         (100_000, 10**7, "10万回超")]


def pair(F, a, b):
    """線 a 件と b 件の誤って隠した数・見逃した数と、その比"""
    A, B = tally(F, hide_count(F, a)[0]), tally(F, hide_count(F, b)[0])
    return {"line_from": a, "line_to": b,
            "false_hide_from": A["false_hide"], "false_hide_to": B["false_hide"],
            "miss_from": A["miss"], "miss_to": B["miss"],
            "false_hide_div": A["false_hide"] / B["false_hide"], "miss_mul": B["miss"] / A["miss"],
            "false_hide_drop": A["false_hide"] - B["false_hide"], "miss_rise": B["miss"] - A["miss"],
            "prec_pct_from": A["prec_pct"], "prec_pct_to": B["prec_pct"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    V, bad = F["V"], F["bad"]

    # ---- 主な比べ：線10件と30件 ----
    out["main"] = pair(F, 10, 30)
    out["line_3_to_10"] = pair(F, 3, 10)
    out["line_3_to_30"] = pair(F, 3, 30)

    # ---- 線1〜30件の並び ----
    rows = []
    for n in range(1, 31):
        T = tally(F, hide_count(F, n)[0])
        rows.append({"line": n, "hidden": T["hidden"], "false_hide": T["false_hide"], "miss": T["miss"],
                     "hidden_bad": T["hidden_bad"], "prec_pct": T["prec_pct"]})
    out["by_line"] = rows

    # ---- 見られる数の帯ごと（線10件と30件） ----
    h10, h30 = hide_count(F, 10)[0], hide_count(F, 30)[0]
    band = []
    for lo, hi, name in BANDS:
        m = (V > lo) & (V <= hi)
        band.append({"band": name, "v_lo": lo, "v_hi": hi, "good_posts": int((m & ~bad).sum()), "bad_posts": int((m & bad).sum()),
                     "false_hide_10": int((h10 & ~bad & m).sum()), "false_hide_30": int((h30 & ~bad & m).sum()),
                     "miss_10": int((~h10 & bad & m).sum()), "miss_30": int((~h30 & bad & m).sum())})
    out["by_band"] = band

    # ---- 確かめ：場の作り直し・外れない投稿の通報の割合 ----
    rob = []
    for k in range(1, 6):
        seed = NO * 100 + k
        p = pair(make_field(seed=seed), 10, 30); p["variant"] = f"場の作り直し seed {seed}"; rob.append(p)
    for pg, name in [(0.00005, "外れない投稿の通報の割合0.005%"), (0.0002, "外れない投稿の通報の割合0.02%")]:
        p = pair(make_field(p_good=pg), 10, 30); p["variant"] = name; rob.append(p)
    out["robust"] = rob
    out["robust_refield_range"] = {
        "false_hide_div": [min(r["false_hide_div"] for r in rob[:5]), max(r["false_hide_div"] for r in rob[:5])],
        "miss_mul": [min(r["miss_mul"] for r in rob[:5]), max(r["miss_mul"] for r in rob[:5])]}
    # 企画の詳しい決まり に書かれた作り直しの例（264901〜264905）と照らす
    kb = [pair(make_field(seed=2649 * 100 + k), 10, 30) for k in range(1, 6)]
    out["refield_kbrief_seeds_264901_5"] = {
        "false_hide_div": [min(r["false_hide_div"] for r in kb), max(r["false_hide_div"] for r in kb)],
        "miss_mul": [min(r["miss_mul"] for r in kb), max(r["miss_mul"] for r in kb)]}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rs):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rs[0].keys()); f.write(",".join(ks) + "\n")
            for x in rs:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    rob_rows = [{"variant": r["variant"], **{k: v for k, v in r.items() if k != "variant"}} for r in rob]
    wcsv(RES / "robust.csv", rob_rows)
    wcsv(RES / "by_band.csv", band)
    wcsv(DATA / "by_line.csv", rows)

    # ---- 図1：線10件と30件 ----
    m = out["main"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, v, tt, col in [(axes[0], [m["false_hide_from"], m["false_hide_to"]],
                            f"誤って隠した数（{round_half_up(m['false_hide_div'], 3):.3f}分の1）", BLUE),
                           (axes[1], [m["miss_from"], m["miss_to"]],
                            f"見逃した数（{round_half_up(m['miss_mul'], 3):.3f}倍）", ORANGE)]:
        ax.bar([0, 1], v, color=[col, col], width=0.55, alpha=0.9)
        for i, vv in enumerate(v):
            ax.text(i, vv + max(v) * 0.02, f"{vv:,}件", ha="center", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["線10件", "線30件"])
        ax.set_ylim(0, max(v) * 1.18); ax.set_ylabel("件数"); ax.set_title(tt, fontsize=12)
    fig.suptitle("線を10件から30件に上げる（投稿100,000件・30日）", y=1.02)
    save(fig, f"a{NO}_line10_vs_30.png", SRC)

    # ---- 図2：線1〜30件の並び ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    xs = [r["line"] for r in rows]
    ax.plot(xs, [r["false_hide"] for r in rows], "-o", color=BLUE, ms=3.5, label="誤って隠した数")
    ax.plot(xs, [r["miss"] for r in rows], "-o", color=ORANGE, ms=3.5, label="見逃した数")
    ax.set_yscale("log"); ax.set_xlabel("隠す線（通報の件数）"); ax.set_ylabel("件数（対数の目盛り）")
    for n in (10, 30):
        ax.axvline(n, color=GRAY, lw=0.8, ls="--")
    ax.set_xticks([1, 3, 5, 10, 15, 20, 25, 30])
    ax.legend(frameon=False, loc="center right")
    ax.set_title("線を上げると誤って隠す数は大きく減り、見逃す数はゆっくり増える")
    save(fig, f"a{NO}_by_line.png", SRC + "。縦軸は対数の目盛り")

    # ---- 図3：見られる数の帯ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    x = np.arange(len(band)); w = 0.38
    for ax, k10, k30, tt in [(axes[0], "false_hide_10", "false_hide_30", "誤って隠した数"),
                             (axes[1], "miss_10", "miss_30", "見逃した数")]:
        a = [b[k10] for b in band]; c = [b[k30] for b in band]
        ax.bar(x - w / 2, a, w, color=GRAY, label="線10件")
        ax.bar(x + w / 2, c, w, color=BLUE if "false" in k10 else ORANGE, label="線30件")
        top = max(a + c)
        for i in range(len(band)):
            ax.text(x[i] - w / 2, a[i] + top * 0.015, f"{a[i]}", ha="center", fontsize=8)
            ax.text(x[i] + w / 2, c[i] + top * 0.015, f"{c[i]}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([b["band"] for b in band], fontsize=8.5)
        ax.set_ylim(0, top * 1.15); ax.set_title(tt); ax.legend(frameon=False, fontsize=9)
        ax.set_xlabel("30日の見られる数の帯")
    axes[0].set_ylabel("件数")
    fig.suptitle("見られる数の帯ごとの内わけ（線10件と30件）", y=1.02)
    save(fig, f"a{NO}_by_band.png", SRC)
    print(json.dumps({k: out[k] for k in ("main", "line_3_to_10", "robust_refield_range")}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
