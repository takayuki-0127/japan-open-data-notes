"""3622 1回の取り違えが1%・5%・10%のとき、違う傘を持ち帰る人の割合は、それぞれ取り違えの何倍になるのか（傘の取り違え）

共通の場で取り違えの割合だけを変え、違う傘の人を「自分で間違えた人」と「自分の傘がなかった人」に分けて数える。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（記事3622、乱数の種 3621）"
REMAKE = (362101, 362102, 362103, 362104, 362105)
RATES = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30)

def pc(x):
    """1回の集まりごとの割合（%）"""
    return 100 * x.mean(1)


def span(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def by_hand(d, group, slip, tell, runs):
    """残った傘の一覧から1本ずつ除く、別の作り（照らし合わせ用）。slip・tell は人ごとの表"""
    out = np.full((runs, group.shape[1]), -1)
    for r in range(runs):
        left = list(range(group.shape[1]))
        for i in d["order"][r]:
            like = [u for u in left if group[r, u] == group[r, i] and u != i]
            if i in left:
                j = i if not like or d["slip"][r, i] >= slip[r, i] else like[int(d["pick"][r, i] * len(like))]
            elif tell[r, i] or not like:
                continue
            else:
                j = like[int(d["pick"][r, i] * len(like))]
            out[r, i] = j; left.remove(j)
    return out


def check_field(out):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    assert out["field_check"]["all_equal"]


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def alone(d, group, taken):
    """自分の傘はあったが、似た傘がほかに残っていなかったか（人ごと）"""
    runs, n = taken.shape; turn = np.empty((runs, n), np.int64); left = np.full((runs, n), n, np.int64)
    np.put_along_axis(turn, d["order"], np.broadcast_to(np.arange(n), (runs, n)), 1)
    r, i = np.nonzero(taken >= 0); left[r, taken[r, i]] = turn[r, i]
    like = np.zeros((runs, n), np.int64)
    for u in range(n):                                  # 傘 u が、その人の番までに残っていたか
        like += (group == group[:, u:u + 1]) & (left[:, u:u + 1] >= turn)
    return (left >= turn) & (like == 1)


def measure(d, g, p, **kw):
    t = go_home(d, g, slip=p, **kw); w = is_wrong(t); gone = own_gone(d, t); self_w = w & ~gone
    b = band(pc(w))
    return {"slip_pct": 100 * p, "wrong_pct": b, "times": [v / 100 / p for v in b], "self_pct": band(pc(self_w)),
            "gone_pct": band(pc(gone & w)), "per_self": ratio_band(w.sum(1), self_w.sum(1)), "alone_pct": float(100 * alone(d, g, t).mean()),
            "gone_any_pct": float(100 * gone.mean()), "wrong_people": float(w.sum(1).mean())}


def main():
    out = {}; check_field(out)
    d = draws(); g = kinds_even(d)
    rows = []
    for p in RATES:
        m = measure(d, g, p); m["calc_pct"] = expected_pct(slip=p); m["calc_times"] = m["calc_pct"] / 100 / p
        m["chance_pct"] = 100 - m["alone_pct"] - m["gone_any_pct"]
        out[f"slip{round(100 * p)}"] = m
        rows.append({"slip_pct": 100 * p, "wrong_pct": m["wrong_pct"][0], "wrong_low": m["wrong_pct"][1], "wrong_high": m["wrong_pct"][2],
                     "times": m["times"][0], "times_low": m["times"][1], "times_high": m["times"][2], "calc_pct": m["calc_pct"], "calc_times": m["calc_times"],
                     "self_pct": m["self_pct"][0], "gone_pct": m["gone_pct"][0], "per_self": m["per_self"][0],
                     "per_self_low": m["per_self"][1], "per_self_high": m["per_self"][2], "alone_pct": m["alone_pct"], "chance_pct": m["chance_pct"]})
    write_csv(DATA / "by_slip.csv", rows)

    # ---- 決まりを変える ----
    n = g.shape; half = np.random.default_rng([FIELD_SEED, 9]).random(n) < 0.5; cases = []
    for name, k, kw in (("主な置き方（10種類）", 10, {}), ("見た目1種類", 1, {}), ("見た目5種類", 5, {}), ("見た目20種類", 20, {}), ("見た目60種類", 60, {}),
                        ("いちばん近い似た傘を取る", 10, {"nearest": True}), ("自分の傘がない人の半分は受付へ言う", 10, {"tell": half}),
                        ("自分の傘がない人は全員受付へ言う", 10, {"tell": True})):
        row = {"case": name}
        for p in (0.01, 0.05, 0.10):
            b = band(pc(is_wrong(go_home(d, kinds_even(d, k), slip=p, **kw)))); q = round(100 * p)
            row[f"times_{q}"], row[f"low_{q}"], row[f"high_{q}"] = [v / 100 / p for v in b]
            row[f"calc_{q}"] = expected_pct(kinds=k, slip=p) / 100 / p if not kw else ""
        cases.append(row)
    out["cases"] = cases; write_csv(RES / "cases.csv", cases)

    # ---- 場の作り直し5通り ----
    redo = []
    for s in REMAKE:
        e = draws(s); h = kinds_even(e); r = {"seed": s}
        for p in (0.01, 0.05, 0.10):
            w = is_wrong(t := go_home(e, h, slip=p)); q = round(100 * p)
            r[f"times_{q}"] = float(w.mean() / p); r[f"per_self_{q}"] = float(w.sum() / (w & ~own_gone(e, t)).sum())
        redo.append(r)
    out["remake"] = span([{k: v for k, v in r.items() if k != "seed"} for r in redo]); write_csv(RES / "remake.csv", redo)

    # ---- 別の作りとの照らし合わせ ----
    same = 0; no = np.zeros(n, bool); part = {k: v[:300] for k, v in d.items()}
    for p in (0.01, 0.05, 0.10):
        same += int((by_hand(d, g, np.full(n, p), no, 300) == go_home(part, g[:300], slip=p)).all())
    out["by_hand"] = {"runs": 300, "settings": 3, "settings_all_equal": same}; assert same == 3
    write_json("a3622_main.json", out)

    # ---- 図1：違う傘を持ち帰る人の内わけ ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); three = [out[f"slip{q}"] for q in (1, 5, 10)]; x = np.arange(3)
    a = np.array([m["self_pct"][0] for m in three]); b = np.array([m["gone_pct"][0] for m in three])
    ax.bar(x, a, .5, color=BLUE, label="自分で間違えた人"); ax.bar(x, b, .5, bottom=a, color="white", edgecolor=BLUE, hatch="///", label="自分の傘がなかった人")
    for xi, m, q in zip(x, three, (1, 5, 10)):
        ax.plot([xi - .32, xi + .32], [q, q], ":", color=INK, lw=2, label="1回の取り違えの割合" if q == 1 else None)
        ax.text(xi, m["wrong_pct"][0] + .4, f"{round_half_up(m['wrong_pct'][0], 2):.2f}%（{round_half_up(m['times'][0], 2):.2f}倍）", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["取り違え1%", "取り違え5%", "取り違え10%"]); ax.set_ylim(0, 22); ax.set_ylabel("60人のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("自分で間違えた人より、自分の傘がなかった人のほうが多い")
    save(fig, "a3622_inside.png", SRC + "。60人・見た目10種類、20,000回の平均")

    # ---- 図2：取り違えの割合と倍率 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); fine = np.linspace(.005, .30, 30)
    ax.plot(100 * fine, [expected_pct(slip=p) / 100 / p for p in fine], ":", color=INK, lw=1.6, label="足し合わせる計算の値")
    v = np.array([out[f"slip{round(100 * p)}"]["times"] for p in RATES]); xs = 100 * np.array(RATES)
    ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=BLUE, capsize=3, label="数えた値（縦の線は平均の幅）")
    for xi, vv in zip(xs, v):
        low = xi == 2; ax.text(xi + .6, vv[1] - .02 if low else vv[2] + .02, f"{round_half_up(vv[0], 2):.2f}倍", fontsize=9.5, va="top" if low else "bottom")
    ax.set_ylim(0, 2.5); ax.set_xlim(0, 33); ax.set_xlabel("1回の取り違えの割合（%）"); ax.set_ylabel("違う傘の人の割合 ÷ 取り違えの割合（倍）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("間違いやすいほど、倍率は下がる")
    save(fig, "a3622_times.png", SRC + "。60人・見た目10種類、20,000回")

    # ---- 図3：「約2倍」が崩れる置き方 ----
    fig, ax = plt.subplots(figsize=(8.6, 5.0)); y = np.arange(len(cases))[::-1]
    for q, mk in ((1, "o"), (5, "s"), (10, "^")):
        ax.plot([c[f"times_{q}"] for c in cases], y, mk, ms=7, ls="", mfc=GRAY if q != 5 else BLUE, mec=GRAY if q != 5 else BLUE, label=f"取り違え{q}%")
    ax.axvline(2, color=INK, ls=":", lw=1.4, label="2倍"); ax.axvline(1, color=INK, lw=.8, label="1倍")
    ax.set_yticks(y); ax.set_yticklabels([c["case"] for c in cases], fontsize=9.5); ax.set_xlim(0, 4); ax.set_xlabel("違う傘の人の割合 ÷ 取り違えの割合（倍）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("見た目の種類と、自分の傘がない人の動きで倍率は変わる")
    save(fig, "a3622_cases.png", SRC + "。60人、20,000回")


if __name__ == "__main__":
    main()
