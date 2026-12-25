"""3588 新しい札ほど目につき、最後の番号が最初の番号の3倍見えやすいと、最大の番号から直した見込みと平均の2倍とでは、それぞれ何%多く出て、外れは見えやすさに差のないときの何倍になるのか？（通し番号）

番号札は共通の場と同じ2,000枚で、見えやすさだけに差を付ける。場面の乱数（種3588）で、差のある場と差のない場を別々に引く。
共通の場（場の種3585）は、確かめの値の照らし合わせに使う。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, rounded, FIELD_EXPECTED, TOTAL, RUNS, from_max, from_mean, miss, mean_band,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3588）。番号札2,000枚の架空の場（乱数の種 3588）、100,000回、10枚"
SETS = ((3, "new"), (1.5, "new"), (10, "new"), (3, "last20"), (3, "old"), (10, "old"))
NAMES = {"new": "新しい札ほど", "last20": "終わりの2割だけ", "old": "古い札ほど", "even": "差なし"}


def r4(v): return round_half_up(v, 4)
def P(v): return [r4(100 * t) for t in mean_band(v)]


def weights(times, shape, total=TOTAL):
    """番号ごとの見えやすさ。new：1番の1倍から最後の times 倍へまっすぐ上がる。old：その逆。last20：終わりの2割だけ times 倍"""
    i = np.arange(total); w = 1 + (times - 1) * i / (total - 1)
    if shape == "last20":
        w = np.where(i >= total * .8, times, 1.0)
    return w[::-1] if shape == "old" else w


def pick(seed, times, shape, n=40, extra=40, total=TOTAL, runs=RUNS):
    """見えやすさに比べて1枚ずつ選ぶ。多めに引き、同じ札は飛ばす"""
    c = np.cumsum(weights(times, shape, total))
    x = np.searchsorted(c, np.random.default_rng(seed).random((runs, n + extra)) * c[-1], side="right") + 1
    order = np.argsort(x, 1, kind="stable"); s = np.take_along_axis(x, order, 1)
    d = np.zeros(x.shape, bool); np.put_along_axis(d, order[:, 1:], s[:, 1:] == s[:, :-1], 1)
    pos = np.argsort(d, 1, kind="stable")[:, :n]; assert not np.take_along_axis(d, pos, 1).any()
    return np.take_along_axis(x, pos, 1)


def near_formula(times, shape, n, total=TOTAL):
    """見えやすさの式から出る近い値（同じ札を2度見てもよいとしたとき）：最大から・平均の2倍が何%多いか"""
    w = weights(times, shape, total); p = w / w.sum(); F = np.cumsum(p); i = np.arange(1, total + 1)
    top = (1 - np.concatenate([[0], F[:-1]]) ** n).sum()
    return r4(100 * ((top * (1 + 1 / n) - 1) / total - 1)), r4(100 * ((2 * (i * p).sum() - 1) / total - 1))


def measure(x, total=TOTAL):
    a, b = from_max(x), from_mean(x); o = {}
    for k, e in (("max", a), ("mean", b)):
        d = e / total - 1
        o[k] = {"over_pct": P(d), "miss_pct": P(miss(e, total)), "above_part_pct": r4(100 * np.maximum(d, 0).mean()), "below_part_pct": r4(100 * np.maximum(-d, 0).mean()), "runs_below_pct": P(d < 0)}
    o["max_nearer_pct"] = P(miss(a, total) < miss(b, total) - 1e-12)
    return o


def ratio(a, b):
    """外れの平均が何倍か（2つの場は別々の回なので、幅は2つの平均の散らばりを合わせて出す）"""
    r = a.mean() / b.mean(); h = 1.96 * r * np.sqrt(a.var(ddof=1) / len(a) / a.mean() ** 2 + b.var(ddof=1) / len(b) / b.mean() ** 2)
    return [r4(v) for v in (r, r - h, r + h)]


def both(x, base, total=TOTAL):
    return {"max": ratio(miss(from_max(x), total), miss(from_max(base), total)), "mean": ratio(miss(from_mean(x), total), miss(from_mean(base), total))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert out["field_check"]["all_equal"]
    base = pick([3588, 1000], 1, "new", 10); out["even"] = {"seen_ratio": 1, "shape": "差なし", **measure(base)}
    out["cases"] = {}; by_cards = []; hist = {}; bins = np.arange(0, 4001, 100)
    hist["even_max"], hist["even_mean"] = (np.histogram(e(base), bins)[0] for e in (from_max, from_mean))
    for t, sh in SETS:
        x = pick([3588, 0], t, sh); y = x[:, :10]; f = near_formula(t, sh, 10)
        out["cases"][f"{sh}_{t:g}"] = {"seen_ratio": t, "shape": NAMES[sh], **measure(y), "near_formula_over_pct": {"max": f[0], "mean": f[1]}, "miss_times": both(y, base)}
        if t == 3 and sh in ("new", "old"):
            for n in (5, 10, 20, 40):
                m = measure(x[:, :n]); g = near_formula(t, sh, n)
                by_cards.append({"shape": NAMES[sh], "cards": n, "max_over_pct": m["max"]["over_pct"][0], "mean_over_pct": m["mean"]["over_pct"][0], "max_miss_pct": m["max"]["miss_pct"][0], "mean_miss_pct": m["mean"]["miss_pct"][0],
                                 "max_near_formula_pct": g[0], "mean_near_formula_pct": g[1]})
            hist[sh + "_max"], hist[sh + "_mean"] = (np.histogram(e(y), bins)[0] for e in (from_max, from_mean))
        del x
    out["by_cards"] = by_cards; wcsv(RES / "by_cards.csv", by_cards)
    wcsv(RES / "cases.csv", [{"shape": c["shape"], "seen_ratio": c["seen_ratio"], "max_over_pct": c["max"]["over_pct"][0], "mean_over_pct": c["mean"]["over_pct"][0], "max_miss_pct": c["max"]["miss_pct"][0], "mean_miss_pct": c["mean"]["miss_pct"][0],
                              "max_miss_times": c["miss_times"]["max"][0], "mean_miss_times": c["miss_times"]["mean"][0], "max_nearer_pct": c["max_nearer_pct"][0]} for c in out["cases"].values()])
    wcsv(DATA / "estimates_hist.csv", [{"from": int(bins[i]), "to": int(bins[i + 1]), **{k: int(v[i]) for k, v in hist.items()}} for i in range(len(bins) - 1)])

    redo = []
    for k in range(101, 106):
        b = pick([3588, 1000 + k], 1, "new", 10); d = {"seed": k}
        for sh in ("new", "old"):
            y = pick([3588, k], 3, sh)[:, :10]; m, r = measure(y), both(y, b)
            d.update({f"{sh}_max_over_pct": m["max"]["over_pct"][0], f"{sh}_mean_over_pct": m["mean"]["over_pct"][0], f"{sh}_max_miss_times": r["max"][0], f"{sh}_mean_miss_times": r["mean"][0]})
        redo.append(d)
    out["remake"] = {"runs": redo, "range": {k: [min(r[k] for r in redo), max(r[k] for r in redo)] for k in redo[0] if k != "seed"}}
    out["totals"] = {}
    for N in (500, 10000):
        b = pick([3588, 1000], 1, "new", 10, total=N)
        for sh in ("new", "old"):
            y = pick([3588, 0], 3, sh, total=N)[:, :10]; out["totals"][f"{N}_{sh}"] = {**measure(y, N), "miss_times": both(y, b, N)}

    # ---- 図1：多い・少ない と、外れが何倍か ----
    C = out["cases"]; order = [("old_10", "古い札\n10倍"), ("old_3", "古い札\n3倍"), (None, "差なし"), ("new_1.5", "新しい札\n1.5倍"), ("new_3", "新しい札\n3倍"), ("new_10", "新しい札\n10倍")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.4), sharex=True); w = .38
    for ax, get, fm, off in ((axes[0], lambda c, k: c[k]["over_pct"][0], "{:+.1f}", 1.2), (axes[1], lambda c, k: c["miss_times"][k][0] if "miss_times" in c else 1.0, "{:.2f}", .05)):
        for j, (k, col, lab) in enumerate((("max", BLUE, "最大から直した見込み"), ("mean", ORANGE, "平均の2倍"))):
            for i, (key, _) in enumerate(order):
                c = C[key] if key else out["even"]; v = get(c, k); xi = i + (j - .5) * w * 1.06
                ax.bar(xi, v, width=w, facecolor=col if key else "white", edgecolor=col, lw=1.5, label=lab if i == 1 else None)
                txt = fm.format(v).replace("-", "−") if abs(v) >= .05 else "0.0"
                if ax is axes[1] and v < 1:            # 1倍の線と重ならないよう、棒の中に書く
                    ax.text(xi, v - off, txt, ha="center", va="top", fontsize=9.5, color="white")
                else:
                    up = v >= -.05; ax.text(xi, v + (off if up else -off), txt, ha="center", va="bottom" if up else "top", fontsize=9.5)
    axes[0].axhline(0, color=INK, lw=1); axes[0].set_ylim(-35, 35); axes[0].set_ylabel("本当の枚数より多い（＋）・少ない（−）%"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    axes[0].set_title("新しい札が見えやすいと多く、古い札が見えやすいと少なく出る", fontsize=12)
    axes[1].axhline(1, color=INK, lw=1, ls="--"); axes[1].set_ylim(0, 2.6); axes[1].set_ylabel("外れの平均（差なしの何倍）"); axes[1].set_title("最大から直した見込みの外れは、新しい札側で減り、古い札側で増える", fontsize=12)
    axes[1].set_xticks(range(len(order))); axes[1].set_xticklabels([o[1] for o in order]); axes[1].set_xlabel("見えやすい札と、いちばん見えにくい札の何倍か（白抜きは差なし）")
    fig.tight_layout()
    save(fig, "a3588_over_and_miss.png", SRC)

    # ---- 図2：外れを、多い側と少ない側に分ける ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2)); rows = [("新しい札ほど3倍", C["new_3"], True), ("差なし", out["even"], False), ("古い札ほど3倍", C["old_3"], True)]
    for ax, k, col, tt in ((axes[0], "max", BLUE, "最大から直した見込み"), (axes[1], "mean", ORANGE, "平均の2倍")):
        L = 24 if k == "mean" else 14
        for i, (_, c, fill) in enumerate(rows):
            up, dn = c[k]["above_part_pct"], c[k]["below_part_pct"]
            for v in (up, -dn):
                ax.barh(2 - i, v, height=.5, facecolor=col if fill else "white", edgecolor=col, lw=1.5)
            ax.text(up + L * .02, 2 - i, f"{up:.2f}", va="center", fontsize=9.5); ax.text(-dn - L * .02, 2 - i, f"{dn:.2f}", va="center", ha="right", fontsize=9.5)
        ax.axvline(0, color=INK, lw=1); ax.set_xlim(-L, L); ax.set_yticks([2, 1, 0]); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-.5, 2.5)
        tk = np.arange(-L + L % 5, L + 1, 5); ax.set_xticks(tk); ax.set_xticklabels([str(abs(int(v))) for v in tk]); ax.set_xlabel("← 少ない側の外れ　　多い側の外れ →（%）"); ax.set_title(tt, fontsize=12)
    fig.suptitle("左右の長さを足すと、外れの平均になる", y=1.0); fig.tight_layout()
    save(fig, "a3588_two_sides.png", SRC)

    # ---- 図3：見込みの散らばり ----
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 6.2), sharex=True)
    for ax, k, col, tt in ((axes[0], "max", BLUE, "最大から直した見込み"), (axes[1], "mean", ORANGE, "平均の2倍")):
        ax.stairs(100 * hist[f"new_{k}"] / RUNS, bins, fill=True, color=col, alpha=.75, label="新しい札ほど3倍見えやすい"); ax.stairs(100 * hist[f"even_{k}"] / RUNS, bins, color=GRAY, lw=2, label="見えやすさに差なし")
        ax.axvline(TOTAL, color=INK, lw=1.4, label="本当の枚数 2,000枚"); ax.set_xlim(600, 3600); ax.set_ylim(0, None); ax.set_ylabel("回の割合（%）"); ax.set_title(tt, fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[1].set_xlabel("見込んだ枚数（100枚きざみ）"); fig.tight_layout()
    save(fig, "a3588_estimates.png", SRC + "。600枚より小さい回は軸の外")
    (RES / "a3588_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
