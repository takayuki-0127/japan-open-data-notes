"""2862 2つの物をいつも続けて使うとき、前へ戻す並べ方で2つ目は平均何番目にあり、1つずつでたらめに使うときより前にあるのか、後ろにあるのか？（前に戻す並べ方）

場の種は共通の場の確かめが2853、この場面が2862。式：続けて使うときの2つ目＝1つずつの平均＋0.5。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (RES, DATA, RUNS, USES, SETTLED, save, make_field, run_rule, Shelf, shares, shares_two_level, mean_band,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)



def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi}


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")


SEED = 2862
PAIRS = {4: "5番目と6番目（主）", 0: "1番目と2番目", 19: "20番目と21番目"}


def ratio_band(a, b):
    """平均の比 a÷b と、回を束にした引き直し1,000回の幅（2.5〜97.5%）"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (1000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return {"mean": float(a.mean() / b.mean()), "lo": float(np.quantile(r, .025)), "hi": float(np.quantile(r, .975))}


def pair_uses(p, i, runs, uses, seed, mix=False):
    """物 i と i+1 をいつも続けて使う列（i が1つ目。mix なら先を半々に）。1つずつの使われる割合は p と同じ。
    返り値：使う物の番号と、2つ目の使い方の印"""
    q = np.delete(p, i + 1); q = q / q.sum(); g = np.random.default_rng([seed, 1])
    X = np.empty((uses, runs), np.int16); S = np.zeros((uses, runs), bool)
    for r in range(runs):
        e = c.draw_uses(g.random(uses), q).astype(int); e[e > i] += 1; pr = e == i
        rep = np.where(pr, 2, 1); x = np.repeat(e, rep); at = np.cumsum(rep)[pr] - 1; x[at] = i + 1
        if mix:
            f = g.random(len(at)) < .5; x[at[f]] = i; x[at[f] - 1] = i + 1
        sec = np.zeros(len(x), bool); sec[at] = True; X[:, r] = x[:uses]; S[:, r] = sec[:uses]
    return X, S


def cum_hist(k):
    """探す回数 1〜100 の割合の累積（%）"""
    h = np.bincount(k, minlength=101)[1:101]
    return h.cumsum() / h.sum() * 100


def main():
    t0 = time.time(); out = start(); out["pairs"] = {}; rows = []; curve = {}
    for i, nm in PAIRS.items():
        p = shares(); before = p[i:i + 2].tolist(); p[i:i + 2] = p[i:i + 2].mean(); E = float(c.front_item_means(p)[i + 1])
        F = make_field(p=p, seed=SEED); x = F["x"][SETTLED:]; k = run_rule(F, "front")[SETTLED:]; h = x == i + 1
        ind = (k * h).sum(0) / h.sum(0)
        d = {"name": nm, "share_before": before, "share_each_pct": float(p[i] * 100), "single": band(ind), "single_formula": E,
             "second_formula": E + .5, "formula_ratio": (E + .5) / E}
        if i == 4:
            curve["single"] = cum_hist(k[h]); d["single_median"] = float(c.q_inv(k[h], .5))
        for mix in (False, True):
            G = dict(F); G["x"], S = pair_uses(p, i, RUNS, USES, SEED, mix); k2 = run_rule(G, "front")[SETTLED:]; h2 = S[SETTLED:]
            two = (k2 * h2).sum(0) / h2.sum(0)
            one = np.vstack([h2[1:], np.zeros((1, RUNS), bool)]); fst = (k2 * one).sum(0) / one.sum(0)
            a, b = k2[:-1][h2[1:]], k2[1:][h2[1:]]           # 同じ組の1つ目・2つ目の番目
            d["mixed_first" if mix else "fixed_first"] = {
                "first": band(fst), "second": band(two), "diff_second_minus_single": band(two - ind), "diff_first_minus_single": band(fst - ind),
                "ratio": ratio_band(two, ind), "same_place_pct": float((a == b).mean() * 100), "second_is_one_behind_pct": float((b == a + 1).mean() * 100),
                "pairs_counted": int(len(a)), "share_of_uses_pct": float(np.isin(G["x"], (i, i + 1)).mean() * 100)}
            if i == 4 and not mix:
                curve["second"] = cum_hist(k2[h2]); d["second_median"] = float(c.q_inv(k2[h2], .5))
                d["second_is_place1_pct"] = float((k2[h2] == 1).mean() * 100)
            v = d["mixed_first" if mix else "fixed_first"]
            rows.append((f"{i + 1}・{i + 2}番目", "半々" if mix else "いつも同じ", d["single_formula"], d["single"]["mean"], v["first"]["mean"], v["second"]["mean"],
                         v["diff_second_minus_single"]["mean"], v["diff_second_minus_single"]["lo"], v["diff_second_minus_single"]["hi"]))
        out["pairs"][i + 1] = d; print(nm, round(time.time() - t0, 1))
    wcsv(RES / "by_pair.csv", ["pair", "which_first", "single_formula", "single", "first", "second", "diff", "lo", "hi"], rows)
    wcsv(DATA / "cumulative_place.csv", ["place", "single_pct", "second_pct"], [(j + 1, float(curve["single"][j]), float(curve["second"][j])) for j in range(100)])
    dump("a2862_main.json", out)

    # ---- 図1：並びの動き（組A→B を使う前と後の例） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); ax.axis("off"); ax.set_xlim(-2.9, 7.2); ax.set_ylim(-.75, 3.2)
    lines = [("使う前", "○○○BA○", None), ("1つ目 A を使った後", "A○○○B○", 4), ("2つ目 B を使った後", "BA○○○○", 4)]
    note = ["1つ目 A は5番目、2つ目 B は4番目", "A が前へ出て、B は1つずれて5番目になる", "B も5番目で見つかり、前へ出る"]
    for r, (lab, s, _) in enumerate(lines):
        y = 2.4 - r * 1.15; ax.text(-.7, y, lab, ha="right", va="center", fontsize=10)
        for j, ch in enumerate(s):
            col = {"A": BLUE, "B": ORANGE}.get(ch, "#e9e8e4")
            ax.add_patch(plt.Rectangle((j - .43, y - .3), .86, .6, color=col)); ax.text(j, y, ch if ch in "AB" else "", ha="center", va="center", color="white", fontsize=12, weight="bold")
            if r == 0: ax.text(j, y + .42, f"{j + 1}番目", ha="center", fontsize=8.5, color=INK)
        ax.text(-.43, y - .52, note[r], fontsize=9, color=INK, va="center")
    ax.set_title("2つ目 B は、1つ目 A があったのと同じ番目で見つかる（例）")
    save(fig, "a2862_how_it_moves.png", "出典：作成者が作った説明の図（6つの物だけの例。数えた値ではない）")

    # ---- 図2：差（組・先の決め方ごと） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for off, key, lab, col, mk in ((.12, "fixed_first", "いつも同じ物が先", BLUE, "o"), (-.12, "mixed_first", "どちらが先かは半々", ORANGE, "s")):
        for j, i in enumerate((0, 4, 19)):
            v = out["pairs"][i + 1][key]["diff_second_minus_single"]; y = 2 - j + off
            ax.errorbar(v["mean"], y, xerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], fmt=mk, color=col, capsize=4, ms=7, label=lab if j == 0 else None)
            ax.text(v["hi"] + .02, y, f"+{c.round_half_up(v['mean'], 4):.4f}", va="center", fontsize=9)
    ax.axvline(0, color=GRAY, lw=1); ax.axvline(.5, color=INK, lw=1, ls="--"); ax.text(.505, 2.52, "式：0.5番", fontsize=9, va="center")
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["1番目と2番目", "5番目と6番目（主）", "20番目と21番目"]); ax.set_ylim(-.5, 2.7); ax.set_xlim(-.05, 1.0)
    ax.set_xlabel("2つ目の番目の平均 − 1つずつ使うときの平均（番、正なら後ろ）"); ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, .3))
    ax.set_title("どの組でも、2つ目は1つずつ使うときより後ろにある")
    save(fig, "a2862_diff.png", "出典：作成者が置いた架空の場（物100・使う回数100,000回を100回。乱数の種 2862）。横線は回ごとの差の幅")

    # ---- 図3：何番目までに見つかるか ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(1, 101)
    ax.step(x, curve["single"], where="post", color=GRAY, lw=2, label="1つずつでたらめに使う"); ax.step(x, curve["second"], where="post", color=ORANGE, lw=2, label="いつも続けて使うときの2つ目")
    ax.set_xlim(0, 60); ax.set_ylim(0, 100); ax.set_xlabel("前から何番目までに見つかるか"); ax.set_ylabel("見つかった割合（%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("2つ目がいちばん前で見つかることは一度もない（5番目と6番目の組）")
    save(fig, "a2862_cumulative.png", "出典：作成者が置いた架空の場（物100・使う回数100,000回を100回。乱数の種 2862）。落ち着いた後")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
