"""3628：傘を持たずに来た人が、貸し傘と間違えて1本持って帰ると何人に響くか（傘の取り違え）"""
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


SRC = "作成者が置いた架空のデータ（記事3628）。架空の傘立て、乱数の種3621、間違える人は種3628、20,000回"
NO_UMBRELLA, SHARE = 6, 0.3


def pair(d, seed, come=NO_UMBRELLA, share=SHARE, g=None, rule={}):
    """同じ回で、傘を持たずに来た人が1本も取らないときと、一部が貸し傘と間違えて取るときの、取った傘の表"""
    g = kinds_even(d) if g is None else g; none = np.zeros(g.shape, bool); none[:, :come] = True
    takes = none & (np.random.default_rng([seed, 14]).random(g.shape) < share)
    a = go_home(d, g, borrows=dict(none=none, takes=np.zeros_like(none)), **rule)
    return a, go_home(d, g, borrows=dict(none=none, takes=takes), **rule), none, takes


def per_one(p):
    """持って帰られた傘1本につき増えた人数。傘を持って来た人だけで数える"""
    a, b, none, takes = p; own = ~none; c = ((b >= 0) & none).sum(1)
    w0, w1, n0, n1 = (x.sum(1).astype(float) for x in (is_wrong(a) & own, is_wrong(b) & own, (a < 0) & own, (b < 0) & own))
    out = {"tried_mean": float(takes.sum(1).mean()), "taken_mean": float(c.mean()), "wrong_before": float(w0.mean()), "wrong_after": float(w1.mean()),
           "none_before": float(n0.mean()), "none_after": float(n1.mean())}
    if c.sum():
        out.update(wrong_per_one=ratio_band(w1 - w0, c), none_per_one=ratio_band(n1 - n0, c), both_per_one=ratio_band(w1 - w0 + n1 - n0, c))
    return out, c, w1 - w0, n1 - n0


def flat(x):
    r = {k: v for k, v in x.items() if not isinstance(v, tuple)}
    for k in ("wrong_per_one", "none_per_one", "both_per_one"):
        v = x.get(k, ("", "", "")); r[k], r[k + "_low"], r[k + "_high"] = v
    return r


def main():
    out = {"field_check": field_part()}
    d = draws(); g = kinds_even(d); p = pair(d, 3628); m, c, dw, dn = per_one(p); out["main"] = m
    out["none_equals_taken_in_every_run"] = bool((dn == c).all())
    # 持って帰られた傘の持ち主が、どう帰ったか
    a, b, none, takes = p; r, i = np.nonzero((b >= 0) & none); who = b[r, i]; turn = np.argsort(d["order"], 1)
    early = turn[r, who] < turn[r, i]; no = b[r, who] < 0
    out["owners"] = {"already_left_with_another_pct": float(100 * early.mean()), "later_left_with_another_pct": float(100 * (~early & ~no).mean()),
                     "left_without_pct": float(100 * no.mean()), "umbrellas": int(len(r))}
    nr, ni = np.nonzero((b < 0) & ~none); owner = np.zeros(g.shape, bool); owner[r, who] = True
    out["no_umbrella_who_is_not_owner_pct"] = float(100 * (~owner[nr, ni]).mean())
    by_count = [{"taken": k, "runs": int((c == k).sum()), "wrong_more": float(dw[c == k].mean()), "none_more": float(dn[c == k].mean())}
                for k in range(NO_UMBRELLA + 1) if (c == k).any()]
    out["by_count"] = by_count; write_csv(DATA / "by_count.csv", by_count)
    one = c == 1
    out["one_taken_runs"] = {"runs": int(one.sum()), "wrong_fewer_pct": float(100 * (dw[one] < 0).mean()), "wrong_same_pct": float(100 * (dw[one] == 0).mean()),
                             "wrong_more_pct": float(100 * (dw[one] > 0).mean()), "min": float(dw[one].min()), "max": float(dw[one].max())}
    extra = {"自分の傘がない人は全員受付へ": per_one(pair(d, 3628, rule=dict(tell=True)))[0], "取り違え0%": per_one(pair(d, 3628, rule=dict(slip=0.0)))[0],
             "見た目1種類": per_one(pair(d, 3628, g=np.zeros_like(g)))[0]}
    for lab, side in (("傘のない6人が先に帰る", 0.0), ("傘のない6人が最後に帰る", 2.0)):
        u = np.random.default_rng([3628, 15]).random(g.shape) * 0.5
        o = np.argsort(np.where(np.arange(PEOPLE) < NO_UMBRELLA, side, 1.0) + u, 1, kind="stable"); extra[lab] = per_one(pair({**d, "order": o}, 3628))[0]
    out["rules"] = {**{lab: per_one(pair(d, 3628, g=g2, rule=rule))[0] for lab, (g2, rule) in changed_rules(d).items()}, **extra}
    write_csv(RES / "rules.csv", [{"rule": k, **flat(v)} for k, v in out["rules"].items()])
    out["shares"] = [{"share_pct": 100 * q, **flat(per_one(pair(d, 3628, share=q))[0])} for q in (0.1, 0.3, 0.6, 1.0)]
    write_csv(RES / "shares.csv", out["shares"])
    out["twelve_people"] = per_one(pair(d, 3628, come=12))[0]
    remake = []
    for s in REMAKE_SEEDS:
        dd = draws(s); x = per_one(pair(dd, s))[0]; y = per_one(pair(dd, s, rule=dict(tell=True)))[0]
        remake.append({"seed": s, "wrong": x["wrong_per_one"][0], "none": x["none_per_one"][0], "both": x["both_per_one"][0], "tell_wrong": y["wrong_per_one"][0], "tell_both": y["both_per_one"][0]})
    out["remake"] = remake; write_csv(RES / "remake.csv", remake)
    out["remake_range"] = {k: [min(z[k] for z in remake), max(z[k] for z in remake)] for k in remake[0] if k != "seed"}
    finish(out, "a3628_main.json")

    from matplotlib.lines import Line2D
    R = out["rules"]
    # 図1：1本につきの内わけ
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    for x, k in enumerate(["傘のない6人が先に帰る", "主な置き方", "自分の傘がない人は全員受付へ"]):
        n, w, both = R[k]["none_per_one"][0], R[k]["wrong_per_one"][0], R[k]["both_per_one"]
        ax.bar(x, n, color=PURPLE, width=0.55, label="傘のない人" if x == 0 else None); ax.text(x, n / 2, show(n), ha="center", va="center", color="white", fontsize=10.5)
        note = f"合わせて{show(both[0])}人"
        if w > 0:
            ax.bar(x, w, bottom=n, color=ORANGE, width=0.55, label="違う傘を持ち帰る人" if x == 0 else None); ax.text(x, n + w / 2, show(w), ha="center", va="center", color="white", fontsize=10.5)
        else:
            note = f"違う傘の人は{show(-w)}人減り、\n" + note
        ax.text(x, max(n, both[2], 1.0 if x == 2 else 0) + 0.06, note, ha="center", va="bottom", fontsize=10)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.text(2.63, 1.03, "1人", fontsize=9.5, ha="right")
    ax.set_xticks(range(3), ["傘を持たずに来た6人が\n先に帰る", "主な置き方\n（帰る順はでたらめ）", "自分の傘がない人は\n全員が受付へ言う"]); ax.set_ylim(0, 2.65); ax.set_xlim(-0.6, 2.65)
    ax.set_ylabel("持って帰られた1本につき増える人数（人）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("1本につき増える人数は、帰る順と決まりで変わる")
    save(fig, "a3628_per_one.png", SRC)

    # 図2：1回に持って帰られた本数ごと
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); bc = [z for z in by_count if z["taken"] and z["runs"] >= 100]; x = [z["taken"] for z in bc]
    ax.bar(x, [z["none_more"] for z in bc], color=PURPLE, width=0.6, label="傘のない人")
    ax.bar(x, [z["wrong_more"] for z in bc], bottom=[z["none_more"] for z in bc], color=ORANGE, width=0.6, label="違う傘を持ち帰る人")
    for z in bc:
        ax.text(z["taken"], z["none_more"] + z["wrong_more"] + 0.1, show(z["none_more"] + z["wrong_more"]) + "人", ha="center", fontsize=10)
    ax.set_xticks(x, [f"{z['taken']}本\n（{z['runs']:,}回）" for z in bc]); ax.set_ylim(0, max(z["none_more"] + z["wrong_more"] for z in bc) * 1.15)
    ax.set_xlabel("1回の集まりで、貸し傘と間違えて持って帰られた本数"); ax.set_ylabel("増える人数の平均（人）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("傘のない人は本数と同じだけ、違う傘の人はその半分ほど増える")
    save(fig, "a3628_by_count.png", SRC, y=-0.07)

    # 図3：置き方を変えた、違う傘の人の増え
    fig, ax = plt.subplots(figsize=(9, 5.2)); items = [(k, v["wrong_per_one"]) for k, v in R.items() if "wrong_per_one" in v]
    items = items[:1] + sorted(items[1:], key=lambda z: -z[1][0])
    for i, (k, v) in enumerate(items):
        ax.plot(v[1:], [i, i], color=INK, lw=1.2); ax.plot(v[0], i, "o", color=ORANGE if i == 0 else BROWN if v[0] < 0 else GRAY, ms=8); ax.text(max(v[2], 0) + 0.03, i, show(v[0]), va="center", fontsize=9.5)
    ax.plot([z["wrong"] for z in remake], [-0.4] * 5, "|", color=GRAY, ms=8); ax.axvline(0, color=INK, ls=":", lw=1)
    ax.set_yticks(range(len(items)), [z[0] for z in items]); ax.set_ylim(len(items) - 0.4, -0.8); ax.set_xlim(-0.15, 1.3)
    ax.set_xlabel("1本につき増える、違う傘を持ち帰る人（人）。傘のない人は入れない")
    ax.legend([Line2D([], [], marker="o", ls="", color=q) for q in (ORANGE, GRAY, BROWN)] + [Line2D([], [], marker="|", ls="", color=GRAY)], ["主な置き方", "決まりを1つ変えた置き方", "違う傘の人が減る決まり", "作り直した5通り"], frameon=False, fontsize=9, loc="lower right")
    ax.set_title("違う傘の人の増えは、置き方で大きく動く")
    save(fig, "a3628_rules.png", SRC)


if __name__ == "__main__":
    main()
