"""2650 通報3件・10件・30件の線で隠した投稿のうち、本当に決まりに外れる投稿はそれぞれ何%なのか？（通報の数）

企画155の共通の場（場の種2649）。通報 n 件に届いたらすぐ隠す。隠した投稿のうち外れる投稿の割合を、線1〜30件で数える。
この場面は場面の乱数を使わない。場を作り直す確かめは seed 265001〜265005（決まりどおり記事番号2650×100＋k）。
企画の詳しい決まりの例の seed 264901〜264905 でも流し、企画の詳しい決まり の幅と照らす。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, tally, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2650
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画155の共通の場（投稿100,000件、乱数 seed 2649）"
TABLE_N = (1, 2, 3, 5, 10, 20, 30)
MAIN_N = (3, 10, 30)


def by_line(F, ns):
    rows = []
    for n in ns:
        T = tally(F, hide_count(F, n)[0])
        rows.append({"line": n, **T})
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    all_rows = by_line(F, range(1, 31))
    out["main"] = {f"n{r['line']}": r for r in all_rows if r["line"] in MAIN_N}
    out["table"] = [r for r in all_rows if r["line"] in TABLE_N]
    out["bad_share_of_posts_pct"] = float(F["bad"].mean() * 100)

    # 確かめ：場を作り直す（265001〜265005）
    reseed = []
    for sd in [NO * 100 + k for k in range(1, 6)]:
        G = make_field(seed=sd)
        rr = by_line(G, range(1, 31))
        reseed.append({"seed": sd, **{f"prec_n{r['line']}": r["prec_pct"] for r in rr}})
    out["reseed"] = reseed
    own = reseed
    out["reseed_range"] = {f"n{n}": [min(x[f"prec_n{n}"] for x in own), max(x[f"prec_n{n}"] for x in own)] for n in TABLE_N}
    out["reseed_n30_all_below_field"] = all(x["prec_n30"] < all_rows[29]["prec_pct"] for x in own)
    out["reseed_n_lines_field_above_all"] = [n for n in range(1, 31) if all(x[f"prec_n{n}"] < all_rows[n - 1]["prec_pct"] for x in own)]
    # 企画の詳しい決まり の例の種（264901〜264905）での幅
    kb = []
    for sd in [2649 * 100 + k for k in range(1, 6)]:
        rr = by_line(make_field(seed=sd), MAIN_N)
        kb.append({"seed": sd, **{f"prec_n{r['line']}": r["prec_pct"] for r in rr}})
    out["reseed_kbrief_seeds_264901_5"] = kb
    out["reseed_kbrief_range"] = {f"n{n}": [min(x[f"prec_n{n}"] for x in kb), max(x[f"prec_n{n}"] for x in kb)] for n in MAIN_N}

    # 確かめ：外れる割合 0.5%・2%、外れない投稿の通報の割合 0.005%・0.02%
    rob = []
    for name, kw in [("共通の場（外れる1%・外れない投稿の通報0.01%）", None), ("外れる投稿の割合0.5%", dict(frac_bad=0.005)),
                     ("外れる投稿の割合2%", dict(frac_bad=0.02)), ("外れない投稿の通報の割合0.005%", dict(p_good=0.00005)),
                     ("外れない投稿の通報の割合0.02%", dict(p_good=0.0002))]:
        G = F if kw is None else make_field(**kw)
        rr = by_line(G, MAIN_N)
        rob.append({"variant": name, "bad_posts": int(G["bad"].sum()),
                    **{f"prec_n{r['line']}": r["prec_pct"] for r in rr},
                    **{f"hidden_n{r['line']}": r["hidden"] for r in rr},
                    **{f"false_hide_n{r['line']}": r["false_hide"] for r in rr},
                    **{f"miss_n{r['line']}": r["miss"] for r in rr}})
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "reseed.csv", [{"seed": x["seed"], **{f"prec_n{n}": x[f"prec_n{n}"] for n in TABLE_N}} for x in reseed])
    wcsv(DATA / "by_line_1_30.csv", all_rows)

    # ---- 図1：線1〜30件の、隠した中の外れる割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ns = np.arange(1, 31)
    pr = np.array([r["prec_pct"] for r in all_rows])
    lo = np.array([min(x[f"prec_n{n}"] for x in own) for n in ns]); hi = np.array([max(x[f"prec_n{n}"] for x in own) for n in ns])
    ax.fill_between(ns, lo, hi, color=LIGHT, alpha=0.7, lw=0, label="場を作り直した5通りの幅（seed 265001〜265005）")
    ax.plot(ns, pr, "-", color=BLUE, lw=1.8, label="共通の場（seed 2649）")
    for n in MAIN_N:
        v = all_rows[n - 1]["prec_pct"]
        ax.plot([n], [v], "o", color=ORANGE, ms=6)
        ax.text(n + 0.4, v - 5, f"{n}件：{v:.1f}%", fontsize=9, color=INK)
    ax.axhline(out["bad_share_of_posts_pct"], color=GRAY, lw=1, ls="--")
    ax.text(30, out["bad_share_of_posts_pct"] + 1.5, f"投稿全体の外れる割合 {out['bad_share_of_posts_pct']:.2f}%", ha="right",
            fontsize=8, color=GRAY)
    ax.set_xlim(0.5, 30.5); ax.set_ylim(0, 85)
    ax.set_xlabel("隠す線（通報の件数）"); ax.set_ylabel("隠した投稿のうち本当に外れる割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("線を上げるほど、隠した中の本当に外れる割合は上がる")
    save(fig, f"a{NO}_prec_by_line.png", SRC)

    # ---- 図2：隠した投稿の内わけ ----
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(TABLE_N))
    rows = out["table"]
    hb = [r["hidden_bad"] for r in rows]; fh = [r["false_hide"] for r in rows]
    ax.bar(x, hb, color=ORANGE, width=0.6, label="本当に外れる投稿")
    ax.bar(x, fh, bottom=hb, color=LIGHT, width=0.6, label="外れない投稿（誤って隠した）")
    for xi, a, b, r in zip(x, hb, fh, rows):
        ax.text(xi, a + b + 250, f"{r['hidden']:,}件\n外れる{r['prec_pct']:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}件" for n in TABLE_N])
    ax.set_xlabel("隠す線（通報の件数）"); ax.set_ylabel("隠した投稿の件数")
    ax.set_ylim(0, max(a + b for a, b in zip(hb, fh)) * 1.18)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("線を上げると、隠す件数が減り、その中で外れる投稿の割合が上がる")
    save(fig, f"a{NO}_hidden_breakdown.png", SRC)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    y = np.arange(len(rob))[::-1]; w = 0.26
    cols = [ORANGE, BLUE, GREEN]
    for i, n in enumerate(MAIN_N):
        v = [r[f"prec_n{n}"] for r in rob]
        ax.barh(y + (1 - i) * w, v, height=w, color=cols[i], label=f"通報{n}件の線")
        for yi, vv in zip(y + (1 - i) * w, v):
            ax.text(vv + 0.8, yi, f"{vv:.1f}", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"] for r in rob], fontsize=8.5)
    ax.set_xlim(0, 100); ax.set_xlabel("隠した投稿のうち本当に外れる割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("割合は、外れる投稿の割合と外れない投稿の通報の割合で大きく動く")
    save(fig, f"a{NO}_robust.png", SRC + "。置き方を1つずつ変えて場を作り直した（seed 2649）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
