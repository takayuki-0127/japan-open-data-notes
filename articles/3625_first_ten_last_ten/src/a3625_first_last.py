"""3625：先に帰る10人と最後に帰る10人の、違う傘を持ち帰る割合（傘の取り違え）"""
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


SRC = "作成者が置いた架空のデータ（記事3625）。架空の傘立て、乱数の種3621、20,000回"


def parts(d, g, **rule):
    """帰る順の表4つ：違う傘、自分で間違えた、自分の傘がなくて違う傘を取った、傘のない人"""
    t = go_home(d, g, **rule); w = is_wrong(t); gone = own_gone(d, t)
    return [by_turn(d, x) for x in (w, w & ~gone, w & gone, t < 0)]


def first_last(w):
    a, b = pct(w[:, :10]), pct(w[:, -10:])
    return {"first10": band(a), "last10": band(b), "ratio": ratio_band(b, a), "diff": band(b - a)}


def main():
    out = {"field_check": field_part()}
    d = draws(); g = kinds_even(d); w, slip_self, gone, _ = parts(d, g)
    out["main"] = first_last(w)
    tens = []
    for k in range(0, 60, 10):
        s = slice(k, k + 10)
        tens.append({"turn": f"{k + 1}〜{k + 10}人目", "wrong_pct": float(100 * w[:, s].mean()),
                     "slipped_self_pct": float(100 * slip_self[:, s].mean()), "own_gone_pct": float(100 * gone[:, s].mean())})
    out["by_ten"] = tens; write_csv(DATA / "by_ten.csv", tens)
    each = [{"turn": k + 1, "wrong_pct": float(100 * w[:, k].mean()), "slipped_self_pct": float(100 * slip_self[:, k].mean()),
             "own_gone_pct": float(100 * gone[:, k].mean())} for k in range(60)]
    write_csv(DATA / "by_turn.csv", each)
    out["first_person"], out["last_person"] = each[0], each[-1]
    out["first_person_formula_pct"] = 100 * SLIP * (1 - (1 - 1 / KINDS) ** (PEOPLE - 1))
    # 番が来たとき、自分の傘が残っていて、似た傘もほかに残っている人の割合
    t = go_home(d, g); here = np.ones(g.shape, bool); row = np.arange(RUNS); chance = []
    for k in range(PEOPLE):
        i = d["order"][:, k]; own = here[row, i]
        others = (here & (g == g[row, i][:, None])).sum(1) - own
        chance.append((100 * own.mean(), 100 * (own & (others > 0)).mean()))
        here[row, t[row, i]] = False
    c = np.array(chance)
    out["left_when_turn_comes"] = {lab: {"own_there_pct": float(c[s, 0].mean()), "own_and_similar_there_pct": float(c[s, 1].mean())}
                                   for lab, s in (("first10", slice(0, 10)), ("last10", slice(50, 60)))}
    a, b = w[:, :10].sum(1), w[:, -10:].sum(1)
    out["each_run"] = {"last_more_pct": float(100 * (b > a).mean()), "same_pct": float(100 * (b == a).mean()), "first_more_pct": float(100 * (b < a).mean())}
    # 全員が受付へ言う決まり
    tw, _, _, tn = parts(d, g, tell=True)
    out["tell_all"] = {"wrong": first_last(tw), "none": first_last(tn), "both": first_last(tw | tn),
                       "wrong_by_ten": [float(100 * tw[:, k:k + 10].mean()) for k in range(0, 60, 10)],
                       "none_by_ten": [float(100 * tn[:, k:k + 10].mean()) for k in range(0, 60, 10)]}
    # 受付へ言う人の割合を変えて、向きが変わる所を見る
    u = np.random.default_rng([FIELD_SEED, 9]).random(g.shape); share = []
    for q in (0, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0):
        x = first_last(parts(d, g, tell=u < q)[0])
        share.append({"tell_share_pct": 100 * q, "first10": x["first10"][0], "last10": x["last10"][0], "ratio": x["ratio"][0], "ratio_low": x["ratio"][1], "ratio_high": x["ratio"][2]})
    out["tell_share"] = share; write_csv(RES / "tell_share.csv", share)
    rules = []
    for lab, (g2, rule) in list(changed_rules(d).items()) + [("見た目1種類", (np.zeros_like(g), {}))]:
        ww = parts(d, g2, **rule)[0]; x = first_last(ww)
        rules.append({"rule": lab, "first10": x["first10"][0], "last10": x["last10"][0], "ratio": x["ratio"][0],
                      "ratio_low": x["ratio"][1], "ratio_high": x["ratio"][2], "last_person": float(100 * ww[:, -1].mean())})
    out["rules"] = rules; write_csv(RES / "rules.csv", rules)
    remake = []
    for s in REMAKE_SEEDS:
        dd = draws(s); gg = kinds_even(dd); x = first_last(parts(dd, gg)[0]); y = first_last(parts(dd, gg, tell=True)[0])
        remake.append({"seed": s, "first10": x["first10"][0], "last10": x["last10"][0], "ratio": x["ratio"][0],
                       "tell_first10": y["first10"][0], "tell_last10": y["last10"][0], "tell_ratio": y["ratio"][0]})
    out["remake"] = remake; write_csv(RES / "remake.csv", remake)
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in remake[0] if k != "seed"}
    finish(out, "a3625_main.json")

    # 図1：10人ごとの内わけ
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(6)
    p = [r["slipped_self_pct"] for r in tens]; q = [r["own_gone_pct"] for r in tens]
    ax.bar(x, p, color=BLUE, width=0.62, label="自分の傘があったのに間違えた人")
    ax.bar(x, q, bottom=p, color="white", edgecolor=BLUE, hatch="///", width=0.62, label="自分の傘がもうなく、似た傘を取った人")
    for i in range(6):
        ax.text(i, p[i] + q[i] + 0.3, show(tens[i]["wrong_pct"]) + "%", ha="center", fontsize=10)
    ax.set_xticks(x, [r["turn"] for r in tens]); ax.set_ylim(0, 20); ax.set_ylabel("違う傘を持ち帰る人の割合（%）"); ax.set_xlabel("帰る順")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("後ろの順ほど割合は上がり、中身も入れかわる")
    save(fig, "a3625_by_ten.png", SRC)

    # 図2：受付へ言う決まりなら
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True); T = out["tell_all"]
    ww = [[out["main"]["first10"][0], out["main"]["last10"][0]], [T["wrong"]["first10"][0], T["wrong"]["last10"][0]]]
    nn = [T["none"]["first10"][0], T["none"]["last10"][0]]
    for j, (ax, m) in enumerate(zip(axes, ww)):
        ax.bar([0, 1], m, color=[BLUE, ORANGE][j], width=0.55, label="違う傘を持ち帰る人")
        for i in range(2):
            ax.text(i, m[i] / 2, show(m[i]) + "%", ha="center", va="center", fontsize=10, color="white")
        if j:
            ax.bar([0, 1], nn, bottom=m, color=PURPLE, width=0.55, label="傘のない人")
            ax.text(0, m[0] + nn[0] + 0.25, "傘のない人 " + show(nn[0]) + "%", ha="center", fontsize=9.5, color=PURPLE)
            ax.text(1, m[1] + nn[1] / 2, show(nn[1]) + "%", ha="center", va="center", fontsize=10, color="white")
        ax.set_xticks([0, 1], ["先に帰る10人", "最後に帰る10人"]); ax.set_ylim(0, 20); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
        ax.set_title(["自分の傘がなければ、似た傘を取る", "自分の傘がなければ、全員が受付へ言う"][j], fontsize=11.5)
    axes[0].set_ylabel("人の割合（%）"); fig.suptitle("受付へ言う決まりでは、違う傘の割合は最後の10人のほうが低い", y=1.02, fontsize=13)
    save(fig, "a3625_take_or_tell.png", SRC)

    # 図3：置き方を変えた倍率
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    items = [(r["rule"], r["ratio"], r["ratio_low"], r["ratio_high"], GRAY) for r in rules[1:]] + [("自分の傘がない人は全員受付へ", *T["wrong"]["ratio"], BROWN)]
    items = [("主な置き方", *out["main"]["ratio"], BLUE)] + sorted(items, key=lambda z: -z[1])
    for i, (lab, m, lo, hi, col) in enumerate(items):
        ax.plot([lo, hi], [i, i], color=INK, lw=1.2); ax.plot(m, i, "o", color=col, ms=8); ax.text(hi + 0.12 if m > 1 else 1.12, i, show(m) + "倍", va="center", fontsize=9.5)
    ax.plot([r["ratio"] for r in remake], [-0.36] * 5, "|", color=GRAY, ms=9)
    ax.axvline(1, color=INK, ls=":", lw=1); ax.text(1.06, -0.8, "1倍（同じ）", fontsize=9, va="center")
    ax.set_yticks(range(len(items)), [z[0] for z in items]); ax.set_ylim(len(items) - 0.4, -1.1); ax.set_xlim(0, 8.4)
    ax.set_xlabel("最後の10人の割合÷先の10人の割合（倍）"); ax.set_title("何倍かは置き方で動き、1倍を下回る決まりもある")
    ax.legend([Line2D([], [], marker="o", ls="", color=c) for c in (BLUE, GRAY, BROWN)] + [Line2D([], [], marker="|", ls="", color=GRAY, ms=9)],
              ["主な置き方", "決まりを1つ変えた置き方", "向きが逆になる決まり", "作り直した5通り"], frameon=False, fontsize=9, loc="center right")
    save(fig, "a3625_rules.png", SRC)


if __name__ == "__main__":
    main()
