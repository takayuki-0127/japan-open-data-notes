"""3626：3割の人が傘に目印を付けたときの、目印を付けない人の違う傘の割合（傘の取り違え）"""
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


SRC = "作成者が置いた架空のデータ（記事3626）。架空の傘立て、乱数の種3621、目印を付ける人は種3626、20,000回"


def three(d, g, mark, rule):
    """目印なし・だれにでも分かる目印・持ち主だけが気づく目印の3通りで、取った傘の番号の表を返す"""
    base = go_home(d, g, **rule)
    seen = go_home(d, np.where(mark, 1000 + np.arange(PEOPLE), g), **rule)
    # 持ち主だけの目印：目印のある人は、自分の傘があれば間違えず、なければ受付へ言う
    careful = {**d, "slip": np.where(mark, 1.0, d["slip"])}
    own = go_home(careful, g, **{**rule, "tell": mark | np.broadcast_to(rule.get("tell", False), g.shape)})
    return base, seen, own


def among(x, who):
    """who の人の中での割合（%）と幅"""
    return ratio_band(100 * (x & who).sum(1), who.sum(1))


def fall(before, after, who):
    """who の人の中での割合の下がり（ポイント）と幅"""
    return ratio_band(100 * ((before & who).sum(1).astype(float) - (after & who).sum(1)), who.sum(1))


def scene(d, mark, g=None, rule={}):
    g = kinds_even(d) if g is None else g; base, seen, own = three(d, g, mark, rule); no = ~mark
    b, s, o = is_wrong(base), is_wrong(seen), is_wrong(own)
    return {"before": among(b, no), "seen": among(s, no), "own_only": among(o, no), "fall_seen": fall(b, s, no), "fall_own_only": fall(b, o, no),
            "fall_own_minus_seen": fall(s, o, no), "marked_none_own_only": among(own < 0, mark), "unmarked_none_own_only": among(own < 0, no),
            "marked_wrong_seen": among(s, mark), "marked_wrong_own_only": among(o, mark), "marked_wrong_before": among(b, mark),
            "all_before": band(pct(b | (base < 0))), "all_seen": band(pct(s | (seen < 0))), "all_own_only_wrong": band(pct(o)), "all_own_only": band(pct(o | (own < 0)))}


def flat(x):
    r = {k: x[k][0] for k in ("before", "seen", "own_only", "fall_seen", "fall_own_only", "fall_own_minus_seen", "marked_none_own_only", "all_seen", "all_own_only")}
    r.update(minus_low=x["fall_own_minus_seen"][1], minus_high=x["fall_own_minus_seen"][2])
    return r


def main():
    out = {"field_check": field_part()}
    d = draws(); g = kinds_even(d); u = np.random.default_rng([3626, 10]).random(g.shape); mark = u < 0.3
    out["main"] = scene(d, mark); out["marked_people_mean"] = float(mark.sum(1).mean())
    out["expected_42_people_pct"] = expected_pct(people=42)
    # 持ち主だけの目印の内わけ：間違えないだけ、受付へ言うだけ
    b = is_wrong(go_home(d, g)); careful = {**d, "slip": np.where(mark, 1.0, d["slip"])}
    out["parts"] = {"only_not_slip": fall(b, is_wrong(go_home(careful, g)), ~mark), "only_tell": fall(b, is_wrong(go_home(d, g, tell=mark)), ~mark), "both": out["main"]["fall_own_only"]}
    shares = [{"mark_share_pct": round(100 * q), **flat(scene(d, u < q))} for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    out["shares"] = shares; write_csv(DATA / "by_share.csv", shares)
    rules = [{"rule": lab, **flat(scene(d, mark, g2, rule))} for lab, (g2, rule) in changed_rules(d).items()]
    out["rules"] = rules; write_csv(RES / "rules.csv", rules)
    remake = []
    for s in REMAKE_SEEDS:
        dd = draws(s); uu = np.random.default_rng([s, 10]).random(g.shape); a, c = scene(dd, uu < 0.3), scene(dd, uu < 0.9)
        remake.append({"seed": s, **flat(a), "fall_seen_90": c["fall_seen"][0], "fall_own_only_90": c["fall_own_only"][0], "minus_90": c["fall_own_minus_seen"][0]})
    out["remake"] = remake; write_csv(RES / "remake.csv", remake)
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in remake[0] if k != "seed"}
    finish(out, "a3626_main.json")

    m = out["main"]; names = ["目印なし", "だれにでも\n分かる目印", "持ち主だけが\n気づく目印"]
    # 図1：目印のない人の割合と、全員の合計
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    styles = [dict(color=BLUE), dict(color=ORANGE), dict(color="white", edgecolor=ORANGE, hatch="///")]
    for i, k in enumerate(("before", "seen", "own_only")):
        v = m[k]; axes[0].bar(i, v[0], width=0.58, **styles[i]); axes[0].plot([i, i], v[1:], color=INK, lw=1.3)
        axes[0].text(i, v[2] + 0.2, show(v[0]) + "%", ha="center", fontsize=10)
    axes[0].set_title("目印を付けない人の、違う傘を持ち帰る割合", fontsize=11.5); axes[0].set_ylabel("人の割合（%）")
    wrong = m["all_own_only_wrong"][0]
    for i, v in enumerate((m["all_before"][0], m["all_seen"][0], wrong)):
        axes[1].bar(i, v, width=0.58, **styles[i])
    axes[1].bar(2, m["all_own_only"][0] - wrong, bottom=wrong, color=PURPLE, width=0.58, label="傘のない人")
    for i, v in enumerate((m["all_before"][0], m["all_seen"][0], m["all_own_only"][0])):
        axes[1].text(i, v + 0.2, show(v) + "%", ha="center", fontsize=10)
    axes[1].set_title("60人全員の、違う傘の人と傘のない人の合計", fontsize=11.5); axes[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    for ax in axes:
        ax.set_xticks(range(3), names); ax.set_ylim(0, 11.8)
    fig.suptitle("3割が付けるとき、どちらの目印が低いかは、だれを数えるかで入れかわる", y=1.02, fontsize=13)
    save(fig, "a3626_two_marks.png", SRC, y=-0.03)

    # 図2：付ける人の割合
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); x = [r["mark_share_pct"] for r in shares]
    y1, y2 = [r["fall_seen"] for r in shares], [r["fall_own_only"] for r in shares]
    ax.plot(x, y1, "-o", color=ORANGE, label="だれにでも分かる目印"); ax.plot(x, y2, "--o", color=ORANGE, mfc="white", label="持ち主だけが気づく目印")
    rev = [i for i in range(len(x)) if y1[i] > y2[i]]
    ax.axvspan(x[rev[0]] - 5, 95, color=BROWN, alpha=0.12, lw=0, label="だれにでも分かる目印のほうが大きく下がる所")
    for i in (2, 8):
        for yy, other in ((y1, y2), (y2, y1)):
            up = yy[i] > other[i]
            ax.annotate(show(yy[i]), (x[i], yy[i]), textcoords="offset points", xytext=(0, 7 if up else -7), ha="center", va="bottom" if up else "top", fontsize=9.5)
    ax.set_xlim(5, 95); ax.set_ylim(0, 8.4); ax.set_xticks(x, [f"{v // 10}割" for v in x]); ax.set_xlabel("目印を付ける人の割合"); ax.set_ylabel("目印のない人の割合の下がり（ポイント）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("目印を付ける人が多くなると、下がりの大きい側が入れかわる")
    save(fig, "a3626_by_share.png", SRC)

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(9, 5)); y = np.arange(len(rules))
    ax.barh(y - 0.19, [r["fall_seen"] for r in rules], height=0.36, color=ORANGE, label="だれにでも分かる目印")
    ax.barh(y + 0.19, [r["fall_own_only"] for r in rules], height=0.36, color="white", edgecolor=ORANGE, hatch="///", label="持ち主だけが気づく目印")
    for i, r in enumerate(rules):
        for k, dy in (("fall_seen", -0.19), ("fall_own_only", 0.19)):
            ax.text(r[k] + 0.05, i + dy, show(r[k]), va="center", fontsize=9)
    ax.set_yticks(y, [r["rule"] for r in rules]); ax.invert_yaxis(); ax.set_xlim(0, max(max(r["fall_seen"], r["fall_own_only"]) for r in rules) * 1.15)
    ax.set_xlabel("目印のない人の、違う傘の割合の下がり（ポイント）。目印を付ける人は3割"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("取り違えの決まりを変えたときの下がり")
    save(fig, "a3626_rules.png", SRC)


if __name__ == "__main__":
    main()
