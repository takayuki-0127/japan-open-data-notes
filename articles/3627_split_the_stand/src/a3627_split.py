"""3627：傘立てを分けたときの違う傘の割合と、傘立ての覚え違い（傘の取り違え）"""
import csv, json
from common import *

REMAKE_SEEDS = [362101, 362102, 362103, 362104, 362105]


def pct(x):
    """1回の集まりごとの割合（%）"""
    return 100 * x.mean(1)


def show(v):
    """図に書く数字（四捨五入で小数4桁、終わりの0は書かない）"""
    return f"{round_half_up(v, 4):.4f}".rstrip("0").rstrip(".")


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def changed_rules(d, seed=FIELD_SEED):
    """決まりを1つだけ変えた置き方。(見た目の番号, go_home に渡す決まり)"""
    g = kinds_even(d); half = np.random.default_rng([seed, 9]).random(g.shape) < 0.5
    return {"主な置き方": (g, {}), "取り違え2%": (g, dict(slip=0.02)), "取り違え10%": (g, dict(slip=0.10)),
            "見た目5種類": (kinds_even(d, 5), {}), "見た目20種類": (kinds_even(d, 20), {}),
            "似た傘が多いほど間違える": (g, dict(per_similar=0.02)), "いちばん近い似た傘を取る": (g, dict(nearest=True)),
            "自分の傘がない人の半分は受付へ": (g, dict(tell=half))}


def field_part():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("場の確かめ", out["field_check"]["all_equal"])


SRC = "作成者が置いた架空のデータ（記事3627）。架空の傘立て、乱数の種3621、どの傘立てかは種3627、20,000回"
MISS = (0, 0.02, 0.025, 0.03, 0.05, 0.08, 0.09, 0.10, 0.15, 0.20)


def place(d, seed, stands, miss, g):
    """傘立ての番号×100＋見た目を、見分けのつかない仲間の番号にする。覚え違いの人は別の傘立てへ行く"""
    r = lambda k: np.random.default_rng([seed, k]).random(g.shape)
    at = np.minimum((r(11) * stands).astype(np.int64), stands - 1); off = r(12) < miss
    step = np.minimum((r(13) * (stands - 1)).astype(np.int64), max(stands - 2, 0))
    go = np.where(off, (at + 1 + step) % stands, at)
    return at * 100 + g, go * 100 + g, off


def split(d, seed, stands, miss=0.0, g=None, rule={}):
    group, seek, off = place(d, seed, stands, miss, kinds_even(d) if g is None else g)
    return go_home(d, group, seek=seek, **rule), off


def line(v, base):
    m, r, f = band(v), ratio_band(v, base), band(v - base)
    return {"pct": m[0], "pct_low": m[1], "pct_high": m[2], "times": r[0], "times_low": r[1], "times_high": r[2], "diff": f[0], "diff_low": f[1], "diff_high": f[2]}


def main():
    out = {"field_check": field_part()}
    d = draws(); g = kinds_even(d); base = pct(is_wrong(go_home(d, g))); out["one_stand"] = band(base)
    out["expected_pct"] = {str(s): expected_pct(kinds=KINDS * s) for s in (1, 2, 4)}
    rows = []
    for s in (2, 3, 4, 6):
        for miss in MISS:
            t, off = split(d, 3627, s, miss); w = is_wrong(t); n = t < 0
            rows.append({"stands": s, "miss_pct": 100 * miss, **line(pct(w), base), "no_umbrella_pct": float(100 * n.mean()), "wrong_or_none_pct": float(100 * (w | n).mean()),
                         **dict(zip(("both_diff", "both_diff_low", "both_diff_high"), band(pct(w | n) - base)))})
            if miss == 0.10 and s in (2, 4):
                gone = own_gone(d, t); before = is_wrong(split(d, 3627, s)[0])
                out[f"miss10_{s}"] = {"wrong_of_missed": ratio_band(100 * (w & off).sum(1), off.sum(1)), "wrong_of_others": ratio_band(100 * (w & ~off).sum(1), (~off).sum(1)),
                                      "missed_before": float(100 * before[off].mean()), "others_before": float(100 * before[~off].mean()),
                                      "missed_people_mean": float(off.sum(1).mean()), "wrong_people_who_missed_pct": float(100 * (w & off).sum() / w.sum()),
                                      "own_there_but_wrong_pct": float(100 * (w & ~gone).mean()), "own_gone_wrong_pct": float(100 * (w & gone).mean()),
                                      "no_umbrella_pct": band(pct(n)), "no_umbrella_people_mean": float(n.sum(1).mean()),
                                      "wrong_or_none_pct": band(pct(w | n)), "wrong_or_none_minus_one_stand": band(pct(w | n) - base)}
    out["miss"] = rows; write_csv(DATA / "by_miss.csv", rows)
    pick = lambda s, m: next(r for r in rows if r["stands"] == s and r["miss_pct"] == 100 * m)
    out["split2"], out["split4"], out["split2_miss10"], out["split4_miss10"] = pick(2, 0), pick(4, 0), pick(2, 0.1), pick(4, 0.1)
    # 同じ見た目が必ず同じ傘立てに入る分け方：見分けのつかない仲間が変わらない
    out["split_by_look_pct"] = float(100 * is_wrong(go_home(d, (g % 2) * 100 + g)).mean())
    rules = []
    for lab, (g2, rule) in changed_rules(d).items():
        b = pct(is_wrong(go_home(d, g2, **rule))); r = {"rule": lab, "one_stand": float(b.mean())}
        for s in (2, 4):
            for miss, tag in ((0.0, ""), (0.10, "_miss10")):
                z = line(pct(is_wrong(split(d, 3627, s, miss, g2, rule)[0])), b)
                r[f"times{s}{tag}"], r[f"diff{s}{tag}"], r[f"diff{s}{tag}_low"], r[f"diff{s}{tag}_high"] = z["times"], z["diff"], z["diff_low"], z["diff_high"]
        rules.append(r)
    out["rules"] = rules; write_csv(RES / "rules.csv", rules)
    remake = []
    for s in REMAKE_SEEDS:
        dd = draws(s); b = pct(is_wrong(go_home(dd, kinds_even(dd)))); r = {"seed": s, "one_stand": float(b.mean())}
        for k in (2, 4):
            for miss, tag in ((0.0, ""), (0.10, "_miss10")):
                t = split(dd, s, k, miss)[0]; z = line(pct(is_wrong(t)), b)
                r[f"pct{k}{tag}"], r[f"cut{k}{tag}"], r[f"times{k}{tag}"], r[f"diff{k}{tag}"], r[f"diff{k}{tag}_low"] = z["pct"], 100 - 100 * z["times"], z["times"], z["diff"], z["diff_low"]
                r[f"none{k}{tag}"] = float(100 * (t < 0).mean())
        remake.append(r)
    out["remake"] = remake; write_csv(RES / "remake.csv", remake)
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in remake[0] if k != "seed"}
    finish(out, "a3627_main.json")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    b0 = out["one_stand"]; tri = lambda v: (v["pct"], v["pct_low"], v["pct_high"])
    # 図1：分ける・覚え違い
    fig, ax = plt.subplots(figsize=(9, 4.9))
    for x, v, c, up in [(0, b0, BLUE, 0), (1.4, tri(out["split2"]), ORANGE, 0), (2.4, tri(out["split4"]), ORANGE, 0), (3.8, tri(out["split2_miss10"]), ORANGE, 1), (4.8, tri(out["split4_miss10"]), ORANGE, 1)]:
        ax.bar(x, v[0], color=c, width=0.7); ax.plot([x, x], v[1:], color=INK, lw=1.3); ax.text(x, v[2] + 0.3, show(v[0]) + "%", ha="center", fontsize=10)
        if up:
            ax.bar(x, v[0] - b0[0], bottom=b0[0], width=0.7, fill=False, edgecolor=BROWN, lw=2)
    ax.axhline(b0[0], color=BROWN, ls=":", lw=1.6)
    ax.set_xticks([0, 1.4, 2.4, 3.8, 4.8], ["分けない", "2つ", "4つ", "2つ", "4つ"]); ax.set_ylim(0, 20.5)
    ax.text(1.9, -2.0, "だれも覚え違えない", ha="center", va="top", fontsize=11); ax.text(4.3, -2.0, "1割が別の傘立てへ行く", ha="center", va="top", fontsize=11)
    ax.legend([Patch(color=BLUE), Patch(color=ORANGE), Line2D([], [], color=BROWN, ls=":", lw=1.6), Patch(fill=False, edgecolor=BROWN, lw=2)],
              ["分けない", "分ける", "分けないときの高さ", "分けないときより増えた分"], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_ylabel("違う傘を持ち帰る人の割合（%）"); ax.set_title("分ければ減るが、1割が覚え違えると、この場では分けないときより増える")
    save(fig, "a3627_split_and_miss.png", SRC, y=-0.07)

    # 図2：覚え違いの割合ごとの、分けないときとの差
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for s, ls, mk in ((2, "-", "o"), (3, "--", "s"), (4, "-.", "^"), (6, ":", "D")):
        r = [z for z in rows if z["stands"] == s]; ax.plot([z["miss_pct"] for z in r], [z["diff"] for z in r], ls=ls, marker=mk, color=ORANGE, ms=5, label=f"傘立て{s}つ")
        ax.text(20.4, r[-1]["diff"], f"{s}つ", va="center", fontsize=10)
    ax.axhline(0, color=BLUE, lw=1.4); lo, hi = ax.get_ylim(); ax.axhspan(0, hi, color=BROWN, alpha=0.1, lw=0); ax.set_ylim(lo, hi)
    ax.text(6.2, 12.6, "分けないときより増える", color=BROWN, fontsize=10); ax.text(12.5, lo + 0.6, "分けないときより減る", color=INK, fontsize=10)
    ax.set_xlim(-0.5, 21.8); ax.set_xlabel("傘立てを覚え違える人の割合（%）"); ax.set_ylabel("分けないときとの差（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("傘立てが少ないほど、少しの覚え違いで得が消える")
    save(fig, "a3627_by_miss.png", SRC)

    # 図3：置き方を変えた倍率
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5), sharey=True)
    for ax, s in zip(axes, (2, 4)):
        for i, r in enumerate(rules):
            ax.plot(r[f"times{s}"], i, "o", color=ORANGE, ms=8); v = r[f"times{s}_miss10"]; more = v > 1
            ax.plot(v, i, "D", color=BROWN if more else ORANGE, mfc=BROWN if more else "white", ms=7); ax.text(v + 0.08 if more else 1.06, i, show(v), va="center", fontsize=9)
        ax.axvline(1, color=BLUE, lw=1.4); ax.set_xlim(0, 3.4); ax.set_title(f"{s}つに分ける", fontsize=12); ax.set_xlabel("分けないときの何倍か")
    axes[0].set_yticks(range(len(rules)), [r["rule"] for r in rules]); axes[0].invert_yaxis()
    axes[1].legend([Line2D([], [], marker="o", ls="", color=ORANGE, ms=8), Line2D([], [], marker="D", ls="", color=BROWN, ms=7), Line2D([], [], marker="D", ls="", color=ORANGE, mfc="white", ms=7), Line2D([], [], color=BLUE, lw=1.4)],
                   ["覚え違いなし", "1割が覚え違い（増える）", "1割が覚え違い（減る）", "分けないとき（1倍）"], frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("取り違えの決まりを変えたとき", y=1.0, fontsize=13)
    save(fig, "a3627_rules.png", SRC)


if __name__ == "__main__":
    main()
