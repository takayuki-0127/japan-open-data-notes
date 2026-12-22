"""2908 「1人3個まで」で何か買えた人の割合が8割と出ても、欲しい数を全部買えた人の割合は何%なのか？（物販の個数制限）

共通の場（乱数の種 2901）の500回の催しを使う。上限は1つの品につき1人3個。
何か買えた人（何か1つでも買えた）と、全部買えた人（欲しい品の全部を欲しい数だけ買えた）の割合を同じ催しで数え、
全部買えなかった人を「上限のために初めから全部は買えない人」と「上限には当たらず、売り切れで欠けた人」に分ける。
上限・列の長さ・多く欲しい人の割合と数を変えた値も並べる。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, buy, got_any, got_all, mean_band, ratio_band, q_inv, round_half_up, field_check, rounded, FIELD_EXPECTED,
                    STOCK, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空の催しの物販（乱数の種 2901、催し500回）"
VARIANTS = (("多く欲しい人が5%", dict(heavy_p=.05)), ("多く欲しい人が20%", dict(heavy_p=.2)),
            ("多く欲しい人が5個", dict(heavy_qty=5)), ("多く欲しい人が12個", dict(heavy_qty=12)))


def band(t):
    return {"mean": 100 * t[0], "lo": 100 * t[1], "hi": 100 * t[2]}


def two_rates(want, g):
    """何か買えた・全部買えた・差・買えた人の中の全部買えた割合（%）"""
    a, b = got_any(g).mean(1), got_all(want, g).mean(1)
    return {"any_pct": band(mean_band(a)), "all_pct": band(mean_band(b)), "gap_points": band(mean_band(a - b)), "all_among_any_pct": band(ratio_band(b, a))}


def one_by_one(want, limit):
    """別の作り：1人ずつ買い、何か買えたか・全部買えたかをその場で数える"""
    left = [int(x) for x in STOCK]; some = full = 0
    for w in want.tolist():
        n = miss = 0
        for i, q in enumerate(w):
            b = min(q, limit, left[i]); left[i] -= b; n += b; miss += q - b
        some += n > 0; full += miss == 0
    return some, full


def flat(name, d, col):
    return {col: name, **{k if e == "mean" else f"{k}_{e}": d[k][e] for k in d for e in ("mean", "lo", "hi")}}


def hu(v, nd=2):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); W, K = F["want"], F["kinds"]; del F
    g = buy(W, 3); some, full = got_any(g), got_all(W, g); over = (W > 3).any(2)

    # ---- 主な値と内わけ ----
    out["main"] = {**two_rates(W, g), "any_one_event_q10_q90_pct": [100 * float(x) for x in q_inv(some.mean(1), [.1, .9])], "all_one_event_q10_q90_pct": [100 * float(x) for x in q_inv(full.mean(1), [.1, .9])]}
    parts = {"all": full, "over_some": over & some, "over_none": over & ~some, "soldout_some": ~over & ~full & some, "soldout_none": ~over & ~full & ~some}
    out["parts_pct"] = {k: band(mean_band(v.mean(1))) for k, v in parts.items()}
    out["parts_pct"].update({"over_total": band(mean_band(over.mean(1))), "soldout_total": band(mean_band((~over & ~full).mean(1)))})
    out["parts_sum_is_everyone"] = bool((sum(v.astype(int) for v in parts.values()) == 1).all())
    out["one_by_one_check"] = {"events": 3, "all_equal": all(one_by_one(W[r], 3) == (int(some[r].sum()), int(full[r].sum())) for r in range(3))}

    # ---- 欲しい品の数ごと ----
    kinds = []
    for k in range(1, 6):
        h = K == k; n = h.sum(1); kinds.append(flat(k, {"any_pct": band(mean_band((some & h).sum(1) / n)), "all_pct": band(mean_band((full & h).sum(1) / n))}, "kinds"))
    out["by_kinds"] = kinds

    # ---- 上限・列の長さ・多く欲しい人を変える ----
    lim = [flat(nm, two_rates(W, g if L == 3 else buy(W, L)), "setting") for nm, L in (("上限なし", None), ("上限5個", 5), ("上限3個", 3), ("上限2個", 2), ("上限1個", 1))]
    length = [flat(f"列{n:,}人", two_rates(W[:, :n], g if n == 3000 else buy(W[:, :n], 3)), "setting") for n in (2000, 2500, 3000)]
    pos = [100 * x.reshape(len(x), 30, 100).mean((0, 2)) for x in (some, full)]
    runs = [{"run": r + 1, "any_pct": 100 * float(some[r].mean()), "all_pct": 100 * float(full[r].mean())} for r in range(len(W))]
    del W, g, some, full, over, parts
    heavy = []
    for nm, v in VARIANTS:
        w = make_field(2901, 200, **v)["want"]; heavy.append(flat(nm, two_rates(w, buy(w, 3)), "setting"))
    out["by_limit"], out["by_line_length"], out["by_heavy_200runs"] = lim, length, heavy

    # ---- 書き出し ----
    json.dump(out, open(RES / "a2908_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    def wcsv(path, rs):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rs[0]); f.write(",".join(ks) + "\n")
            for x in rs: f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]).replace(",", "") for k in ks) + "\n")
    wcsv(RES / "by_setting.csv", lim + length + heavy); wcsv(RES / "by_kinds.csv", kinds); wcsv(DATA / "runs_any_all.csv", runs)
    wcsv(DATA / "by_place_in_line.csv", [{"from": 100 * j + 1, "to": 100 * j + 100, "any_pct": float(pos[0][j]), "all_pct": float(pos[1][j])} for j in range(30)])

    # ---- 図1：内わけ ----
    p = {k: v["mean"] for k, v in out["parts_pct"].items()}; fig, ax = plt.subplots(figsize=(10, 3.9))
    def row(y, items):
        x = 0
        for v, c, s in items:
            ax.barh([y], [v], left=[x], color=c, height=.5, edgecolor="white"); ax.text(x + v / 2, y, f"{s}\n{hu(v)}%", ha="center", va="center", fontsize=9.5); x += v
    m = out["main"]; row(1, [(m["any_pct"]["mean"], LIGHT, "何か1つでも買えた"), (100 - m["any_pct"]["mean"], GRAY, "何も買えない")])
    row(0, [(p["all"], "#8fd0b4", "欲しい数を全部買えた"), (p["over_total"], "#f5b89d", "上限のため、初めから\n全部は買えない"), (p["soldout_total"], "#f7d9a8", "上限には当たらず、売り切れで欠けた")])
    ax.set_yticks([1, 0]); ax.set_yticklabels(["何か買えたか", "全部買えたか"]); ax.set_xlim(0, 100); ax.set_xlabel("並んだ3,000人のうちの割合（%）"); ax.set_title("同じ3,000人を、2つの数え方で分ける")
    save(fig, "a2908_parts.png", SRC + "。上限3個（1つの品につき1人の個数）、500回の平均", y=-.03)

    def pair(ax, names, rs):
        x = np.arange(len(rs))
        for off, k, c, l in ((-.2, "any_pct", BLUE, "何か買えた人"), (.2, "all_pct", GREEN, "全部買えた人")):
            y = [r[k] for r in rs]; ax.bar(x + off, y, color=c, width=.38, label=l)
            for i, v in enumerate(y): ax.text(i + off, v + 1.2, f"{hu(v, 1)}%", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 118); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)

    # ---- 図2：上限を変える ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); pair(ax, [r["setting"] for r in lim], lim); ax.set_title("上限を下げると、2つの割合は離れていく")
    save(fig, "a2908_by_limit.png", SRC + "。列は3,000人、500回の平均。上限は1つの品につき1人の個数")

    # ---- 図3：欲しい品の数ごと ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); pair(ax, [f"{r['kinds']}種" for r in kinds], kinds); ax.set_xlabel("欲しい品の数"); ax.set_title("欲しい品が多い人ほど、何かは買え、全部はそろわない")
    save(fig, "a2908_by_kinds.png", SRC + "。上限3個（1つの品につき1人の個数）、500回の平均", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
