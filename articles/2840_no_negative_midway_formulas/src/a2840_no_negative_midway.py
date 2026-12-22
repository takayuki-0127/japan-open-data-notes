"""2840 引き算で途中が負の数になる計算を許さないと、10を作れる組は1組も減らないのに、答えの式の数は何%減るのか？

全部数え上げ。場の乱数・場面の種は使わない（場の確かめだけが場の種2829を使う）。
式の数はまとめない数え方（数の並べ方・計算の種類・計算する順のどれかが違えば別の式）が主。
"""
import csv
import json
import time
from functools import lru_cache
from common import (groups, makes, calc, count_written, answers, _join, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    permutations, product, np, plt, RES, DATA, save, BLUE, ORANGE)

SRC = "出典：作成者が置いた架空のデータ（記事2840）。1〜9から重複ありで選んだ4つの数の495組、まとめない数え方"


def fmt(x, nd=2):
    """四捨五入（round half up）した文字"""
    return f"{round_half_up(x, nd):.{nd}f}"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = field_check()
    assert got == FIELD_EXPECTED, got
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def join_text(x, o, y):
    """（文字, 値, 途中がどこも0以上か）の2つを1つの計算でつなぐ。0で割るときは None"""
    if x is None or y is None:
        return None
    v = calc(x[1], o, y[1])
    return None if v is None else (f"({x[0]}{o}{y[0]})", v, x[2] and y[2] and v[0] >= 0)


def by_text(g, target=10):
    """別の作り：式を1つずつ文字にして計算する。（全部の式, 途中がどこも0以上の式）"""
    a, b = set(), set(); J = join_text
    for p in set(permutations(g)):
        w, x, y, z = [(str(n), (n, 1), True) for n in p]
        for o, q, r in product("+-*/", repeat=3):
            for e in (J(J(J(w, o, x), q, y), r, z), J(J(w, o, J(x, q, y)), r, z), J(J(w, o, x), q, J(y, r, z)),
                      J(w, o, J(J(x, q, y), r, z)), J(w, o, J(x, q, J(y, r, z)))):
                if e and e[1] == (target, 1):
                    a.add(e[0])
                    if e[2]:
                        b.add(e[0])
    return a, b


@lru_cache(maxsize=None)
def forms_nonneg(t):
    """まとめる数え方の式のうち、途中がどこも0以上の書き方が少なくとも1つあるもの"""
    if len(t) == 1:
        return {(1, ("n", t[0])): (t[0], 1)}
    out = {}
    for m in range(1, 2 ** len(t) - 1):
        a = tuple(t[i] for i in range(len(t)) if m >> i & 1); b = tuple(t[i] for i in range(len(t)) if not m >> i & 1)
        for x, vx in forms_nonneg(a).items():
            for y, vy in forms_nonneg(b).items():
                for op in "+-*/":
                    v = calc(vx, op, vy)
                    if v is not None and v[0] >= 0:
                        out[_join(x, op, y, "order")] = v
    return out


def show(s):
    return s[1:-1].replace("*", "×").replace("/", "÷").replace("+", "＋").replace("-", "−")


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    G = groups(); rows = []
    for g in G:
        if makes(g):
            w, n = count_written(g), count_written(g, neg=False)
            rows.append({"a": g[0], "b": g[1], "c": g[2], "d": g[3], "written": w, "written_nonneg": n, "lost": w - n, "lost_pct": (w - n) / w * 100})
    w = np.array([r["written"] for r in rows]); n = np.array([r["written_nonneg"] for r in rows]); lp = np.array([r["lost_pct"] for r in rows])
    ok_n = sum(makes(g, neg=False) for g in G)
    out["main"] = {"groups_ok": len(rows), "groups_ok_nonneg": ok_n, "groups_lost": len(rows) - ok_n, "written": int(w.sum()), "written_nonneg": int(n.sum()),
                   "written_lost": int(w.sum() - n.sum()), "lost_pct": float((w.sum() - n.sum()) / w.sum() * 100), "mean_per_group": float(w.mean()), "mean_per_group_nonneg": float(n.mean())}
    out["per_group"] = {"lost_pct_mean": float(lp.mean()), **{f"lost_pct_q{q}": float(q_inv(lp, q / 100)) for q in (10, 50, 90)}, "max": rows[int(lp.argmax())],
                        "groups_no_loss": int((n == w).sum()), "groups_no_loss_pct": float((n == w).mean() * 100), "groups_half_or_more": int((2 * n <= w).sum())}
    tg = []
    for t in range(1, 31):
        x = sum(count_written(g, t) for g in G); y = sum(count_written(g, t, neg=False) for g in G)
        tg.append({"target": t, "groups_ok": sum(makes(g, t) for g in G), "groups_lost": sum(makes(g, t) and not makes(g, t, neg=False) for g in G),
                   "written": x, "written_nonneg": y, "lost_pct": (x - y) / x * 100})
    out["targets"] = {"groups_lost_max_1_30": max(r["groups_lost"] for r in tg), "check": [r for r in tg if r["target"] in (6, 10, 12, 20, 24)],
                      "highest": max(tg, key=lambda r: r["lost_pct"]), "lowest": min(tg, key=lambda r: r["lost_pct"])}
    nf = [g for g in G if makes(g) and not makes(g, frac=False)]; nb = [g for g in G if makes(g) and not makes(g, frac=False, neg=False)]
    wf = sum(count_written(g, frac=False) for g in G); wb = sum(count_written(g, frac=False, neg=False) for g in G); ws = int(w.sum())
    out["no_fraction_either"] = {"groups_lost_no_fraction": len(nf), "groups_lost_both": len(nb), "same_groups": nf == nb, "groups": [list(g) for g in nb],
                                 "written_no_fraction": wf, "written_both": wb, "no_fraction_lost_pct": (ws - wf) / ws * 100, "both_lost_pct": (ws - wb) / ws * 100}
    m0 = [len(answers(g)) for g in G]; m1 = [sum(v == (10, 1) for v in forms_nonneg(g).values()) for g in G]
    out["merged"] = {"answers": sum(m0), "answers_with_nonneg_writing": sum(m1), "groups_changed": sum(a != b for a, b in zip(m0, m1))}
    ex = sorted(set(G[::45]) | {(3, 8, 8, 9), (1, 2, 3, 4)}); T = {g: by_text(g) for g in ex}
    out["checks"] = {"text_check_groups": len(ex), "text_check_equal": all((len(a), len(b)) == (count_written(g), count_written(g, neg=False)) for g, (a, b) in T.items())}
    a, b = T[(3, 8, 8, 9)]
    out["example_3889"] = {"nonneg": sorted(map(show, b)), "with_negative": sorted(map(show, a - b))}
    edges = [0, 10, 20, 30, 40, 50, 60]
    c = [int((lp == 0).sum())] + [int(((lp > a if a == 0 else lp >= a) & (lp < b)).sum()) for a, b in zip(edges, edges[1:])]
    assert sum(c) == len(rows)
    lab = ["0%\n（減らない）", "0%超\n10%未満"] + [f"{a}%以上\n{b}%未満" for a, b in zip(edges[1:], edges[2:])]
    out["loss_hist"] = {k.replace("\n", ""): v for k, v in zip(lab, c)}
    dump(out, "a2840_main.json"); wcsv(RES / "by_target.csv", tg); wcsv(DATA / "written_by_group.csv", rows)

    # 図1：組の数と式の数
    M = out["main"]; fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3))
    for ax, v, yl, tt, u in ((axes[0], (M["groups_ok"], ok_n), "10を作れる組の数", "組は1つも減らない（作りどおり）", "組"),
                             (axes[1], (M["written"], M["written_nonneg"]), "答えの式の数", f"式の数は{fmt(M['lost_pct'])}%減る", "")):
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=.55); ax.set_ylim(0, max(v) * 1.18); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
        for i, x in enumerate(v):
            ax.text(i, x + max(v) * .02, f"{x:,}{u}", ha="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["途中の負の数を\n許す", "途中の負の数を\n許さない"], fontsize=10)
    fig.tight_layout(w_pad=3); save(fig, "a2840_groups_and_formulas.png", SRC)

    # 図2：組ごとの減り方
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); ax.bar(range(7), c, color=[ORANGE] + [BLUE] * 6, width=.7)
    for i, x in enumerate(c):
        ax.text(i, x + 2, x, ha="center", fontsize=10)
    ax.set_xticks(range(7)); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(0, max(c) * 1.15); ax.set_ylabel("組の数（447組のうち）"); ax.set_xlabel("その組の式の数の減り"); ax.set_title("組ごとに見た式の減り方")
    save(fig, "a2840_loss_per_group.png", SRC, y=-.05)

    # 図3：目標1〜30
    fig, ax = plt.subplots(figsize=(9.4, 4.3)); ts = [r["target"] for r in tg]; v = [r["lost_pct"] for r in tg]
    ax.bar(ts, v, color=[ORANGE if t == 10 else BLUE for t in ts], width=.72)
    for t, x in zip(ts, v):
        ax.text(t, x + .5, fmt(x, 1), ha="center", fontsize=7)
    ax.set_xticks(ts); ax.tick_params(axis="x", labelsize=8.5); ax.set_ylim(0, max(v) * 1.14); ax.set_xlabel("目標の数（オレンジは10）"); ax.set_ylabel("式の数の減り（%）")
    ax.set_title("目標ごとの式の数の減り（減る組はどの目標でも0組）")
    save(fig, "a2840_loss_by_target.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print(open(RES / "by_target.csv").read()); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
