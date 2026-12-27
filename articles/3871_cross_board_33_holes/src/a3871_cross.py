"""3871：33の穴の十字の盤で、でたらめに動かす人と、次に動ける手の多い手を選ぶ人の、残る駒の数"""
import csv, json
import common
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3871。乱数の種 3871）。33の穴の十字の盤、真ん中を空けて駒32個から"
PLAYS = 20_000
KINDS = {"真ん中（穴16）": 16, "腕の先の真ん中（穴1）": 1, "腕の先の角（穴0）": 0, "真ん中のとなり（穴9）": 9}


def rh(x, n=4):
    return round_half_up(x, n)


def dump(d, name):
    f = lambda v: {str(k): f(i) for k, i in v.items()} if isinstance(v, dict) else [f(i) for i in v] if isinstance(v, (list, tuple, np.ndarray)) else bool(v) if isinstance(v, (bool, np.bool_)) else int(v) if isinstance(v, (int, np.integer)) else round(float(v), 10) if isinstance(v, (float, np.floating)) else v
    (RES / name).write_text(json.dumps(f(d), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def wcsv(path, rows):
    """csv モジュールで書き、読み直して列の数がそろうかを確かめる"""
    g = lambda v: rh(v, 6) if isinstance(v, (float, np.floating)) else v
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0]); w.writerows([g(v) for v in r.values()] for r in rows)
    with open(path, newline="", encoding="utf-8") as h:
        assert {len(r) for r in csv.reader(h)} == {len(rows[0])}


def checked():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


# 「手の多い手」の同点を、同じ割合で選ぶ代わりに、着く穴で決める選び方を足す（most_centre など）
first_weights = common.weights


def weights_with_ties(bd, s, ok, rule):
    if not rule.startswith("most_"):
        return first_weights(bd, s, ok, rule)
    p = np.array(bd.holes, float); xy = p if bd.n == 33 else np.c_[p[:, 1] - p[:, 0] / 2, p[:, 0] * np.sqrt(3) / 2]
    far = np.round(((xy - xy.mean(0)) ** 2).sum(1), 6)[bd.c]; num = bd.c * 100.0 + bd.a
    key = {"most_centre": -far, "most_edge": far, "most_low": -num, "most_high": num}[rule]
    top = first_weights(bd, s, ok, "most") > 0; k = np.where(top, key, -np.inf)
    return (top & (k == k.max(1, keepdims=True))).astype(float)


common.weights = weights_with_ties
TIES = {"most": "手の多い手（同点は同じ割合）", "most_centre": "手の多い手（同点は着く穴が真ん中に近い方）", "most_edge": "手の多い手（同点は着く穴が端に近い方）",
        "most_low": "手の多い手（同点は番号の若い穴へ）", "most_high": "手の多い手（同点は番号の大きい穴へ）"}
RULES = {"even": "でたらめ（手から選ぶ）", "piece": "動ける駒を同じ割合で選ぶ", **TIES, "least": "手の少ない手", "centre": "真ん中に近い穴へ動く手"}


def exact(bd, start, rule):
    """選び方が rule の人の、終わりの駒の数の割合（通りうる盤を全部たどる。くり返しの散らばりはない）と、通りうる盤の数"""
    d = np.zeros(bd.n + 1); boards = 0
    for s, p in after(bd, start, rule):
        end = ~can_jump(bd, s).any(1); np.add.at(d, pegs(s[end]), p[end]); boards += len(s)
    assert abs(d.sum() - 1) < 1e-9
    return d, boards


def left(bd, start, plays, seed, rule="even"):
    return pegs(play(bd, np.full(plays, start), seed, rule))


def gap(x, y):
    d = x.mean() - y.mean(); e = 1.96 * np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)); return [d, d - e, d + e]


def main():
    out = {"field_check": checked()}; bd = cross(); s0 = bd.start(16); k = np.arange(bd.n + 1); out["board"] = {"holes": bd.n, "jumps": bd.jumps}
    x, y = left(bd, s0, PLAYS, [3871, 16, 0]), left(bd, s0, PLAYS, [3871, 16, 1], "most"); d, boards = exact(bd, s0, "most"); e = x.mean() - d @ k; h = 1.96 * x.std(ddof=1) / np.sqrt(PLAYS); px = np.bincount(x, minlength=34) / PLAYS
    out["main"] = {"plays": PLAYS, "even": mean_band(x), "most": mean_band(y), "less": gap(x, y), "most_exact": d @ k, "most_exact_boards": boards, "less_from_exact": [e, e - h, e + h], "even_10_90": [q_inv(x, .1), q_inv(x, .9)], "most_10_90": [q_inv(y, .1), q_inv(y, .9)],
                   "even_one_left": int((x == 1).sum()), "most_one_left": int((y == 1).sum()), "most_exact_pct": {int(i): d[i] * 100 for i in np.flatnonzero(d)}, "even_pct": {int(i): px[i] * 100 for i in np.flatnonzero(px)},
                   "even_fewer_pct": float(sum(px[i] * d[i + 1:].sum() for i in k)) * 100, "same_pct": float(px @ d) * 100, "most_fewer_pct": float(sum(d[i] * px[i + 1:].sum() for i in k)) * 100}
    # ---- 早く止まる回 ----
    early, stop = [], None
    for n, (s, p) in enumerate(after(bd, s0, "even", steps=8)):
        end = ~can_jump(bd, s).any(1); early.append({"jumps": n, "boards": len(s), "stop_boards": int(end.sum()), "stop_pct": p[end].sum() * 100})
        if end.any() and stop is None:
            stop = s[end]
    out["early"] = {"by_jump": early, "stop_boards": [int(i) for i in stop], "played_26": int((x == 26).sum()), "played_26_pct": (x == 26).mean() * 100, "played_over_19": int((x > 19).sum()), "mean_without": x[x < 20].mean(), "between_14_25": int(((x >= 14) & (x < 26)).sum())}
    # ---- 同点の決め方（全部たどった値） ----
    out["ties"] = {}
    for r in TIES:
        a, nb = exact(bd, s0, r); q = [exact(bd, bd.start(i), r)[0] for i in range(33)] if r != "most" else None
        out["ties"][r] = {"left": a @ k, "less": x.mean() - a @ k, "boards": nb, "one_left_pct": a[1] * 100, "min_max": [int(np.flatnonzero(a)[0]), int(np.flatnonzero(a)[-1])]}
        if q:
            z = [i @ k for i in q]; out["ties"][r].update({"all_33_starts": np.mean(z), "all_33_min_max": [min(z), max(z)]})
    # 33の穴は、回すか裏返すと7種類に重なる
    c = {}
    for i, (r, q) in enumerate(bd.holes):
        c.setdefault(tuple(sorted((abs(r - 3), abs(q - 3)))), []).append(i)
    z = {v[0]: (exact(bd, bd.start(v[0]), "most")[0] @ k, len(v)) for v in c.values()}; out["ties"]["most"].update({"all_33_starts": sum(a * b for a, b in z.values()) / 33, "all_33_min_max": [min(a for a, _ in z.values()), max(a for a, _ in z.values())], "by_kind": {i: a for i, (a, _) in z.items()}})
    # ---- 始めの穴 ----
    out["starts"] = {}
    for n, i in KINDS.items():
        u = x if i == 16 else left(bd, bd.start(i), PLAYS, [3871, i, 0]); m = z[i][0] if i in z else out["main"]["most_exact"]; out["starts"][n] = {"even": mean_band(u), "most_exact": m, "less": u.mean() - m}
    u = pegs(play(bd, random_starts(bd, PLAYS, [3871, 33, 0]), [3871, 33, 1])); out["starts"]["33の穴からでたらめに"] = {"even": mean_band(u), "most_exact": out["ties"]["most"]["all_33_starts"], "less": u.mean() - out["ties"]["most"]["all_33_starts"]}
    # ---- ほかの選び方 ----
    out["rules"] = {"piece": mean_band(left(bd, s0, PLAYS, [3871, 16, 2], "piece"))}
    for r in ("centre", "least"):
        a, nb = exact(bd, s0, r); out["rules"][r] = {"left_exact": a @ k, "boards": nb}
    # ---- 作り直し ----
    out["remake"] = {str(387100 + i): {"even": (a := left(bd, s0, PLAYS, [387100 + i, 16, 0])).mean(), "most": (b := left(bd, s0, PLAYS, [387100 + i, 16, 1], "most")).mean(), "less": a.mean() - b.mean()} for i in range(1, 6)}
    dump(out, "a3871_main.json")
    wcsv(RES / "ties.csv", [{"tie_rule": TIES[r], "left_from_centre": v["left"], "less_than_random": v["less"], "left_all_33_starts": v["all_33_starts"]} for r, v in out["ties"].items()])
    wcsv(DATA / "left_count.csv", [{"left": i, "random_plays": int((x == i).sum()), "most_plays": int((y == i).sum()), "most_exact_pct": d[i] * 100} for i in range(1, 27)])
    figures(out, bd, x, d, stop)


def figures(out, bd, x, d, stop):
    m = out["main"]
    # ---- 図1 ----
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12.6, 5), gridspec_kw={"width_ratios": [1, 1.7]}); draw_board(a0, bd, bd.start(16), number=True, size=300); a0.set_title("33の穴の十字の盤（真ん中の穴16を空ける）", fontsize=11)
    k = np.arange(1, 15); p = np.array([(x == i).mean() * 100 for i in k]); q = d[1:15] * 100; a1.bar(k - .2, p, .4, color=LIGHT, label=f"でたらめ　平均{rh(m['even'][0], 2):.2f}個"); a1.bar(k + .2, q, .4, color=BROWN, label=f"手の多い手を選ぶ人　平均{rh(m['most_exact'], 2):.2f}個"); a1.set_xticks(k); a1.set_xlabel("終わったときに残る駒（個）"); a1.set_ylabel("割合（%）"); a1.set_ylim(0, 40); a1.legend(frameon=False, loc="upper right")
    a1.text(14.4, 12, f"でたらめでは、ほかに\n26個で止まる回が{rh(out['early']['played_26_pct'], 2):.2f}%", ha="right", fontsize=10); a1.set_title("手の多い手を選ぶ人のほうが少なく残る（同点は同じ割合で選ぶ）", fontsize=12); fig.tight_layout(); save(fig, "a3871_left_count.png", SRC + "。でたらめは20,000回、手の多い人は全部たどった値")
    # ---- 図2：同点 ----
    r = out["ties"]; n = list(r); fig, ax = plt.subplots(figsize=(10.5, 4.2)); y = np.arange(len(n) + 1); v = [m["even"][0]] + [r[i]["left"] for i in n]; ax.barh(y, v, color=[LIGHT, BROWN] + [GRAY] * 4, height=.6)
    for i, u in enumerate(v):
        ax.text(u + .08, i, f"{rh(u, 2):.2f}個" + ("" if i == 0 else f"（でたらめより{rh(v[0] - u, 2):.2f}個少ない）"), va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels(["でたらめ"] + [TIES[i] for i in n], fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, 9.5); ax.set_xlabel("残る駒の平均（個）"); ax.set_title("同点をどう決めるかで、減る数は大きく動く", fontsize=12); save(fig, "a3871_ties.png", SRC)
    # ---- 図3：6手で止まる盤 ----
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.5))
    for a, s in zip(ax, stop):
        draw_board(a, bd, s, size=95)
    fig.suptitle("6手で止まる盤は4通りで、回すと全部重なる（駒26個。白い丸が空いた穴）", fontsize=12); fig.tight_layout(); save(fig, "a3871_early_stop.png", "出典：作成者が置いた架空のデータ（記事3871）。33の穴の十字の盤、真ん中を空けて始めた6手目までの盤を全部たどった", y=0.0)


if __name__ == "__main__":
    main()
