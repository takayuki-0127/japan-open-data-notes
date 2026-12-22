"""2823 読む深さを偶数にした相手と奇数にした相手で、局面の良さの見込みは良い側・悪い側に何点ずつ寄るのか？（先読みの深さ）

Boards(2823, 1000) を深さ4どうしで20手・21手まで進めた局面で、深さ d の見込み（いちばん良い手の値）から、
そこから深さ4どうしで終わりまで指した実際の点差の増えを引き、20手と21手で平均する。
作りどおりの分（取る回数の差×コマの点の平均5点）・見込みの誤差の分・残りに分ける。確かめ：誤差0の対局、10手・30手。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(float(x), n)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x.get(k) is None else str(x[k]) for k in ks) + "\n")


def start():
    got, _ = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out, name):
    with open(c.RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2823）"
N, DS, PT = 1000, (1, 2, 3, 4, 5, 6), 5.0
SE = lambda x: R(np.std(x, ddof=1) / np.sqrt(len(x)))


def best(bd, tk, d, seat, sg, remain):
    return np.concatenate([c.read_moves(bd, tk[s:s + 125], d, seat, sg, remain, sel=np.arange(s, s + 125)).max(1) for s in range(0, N, 125)]).astype(float)


def measure(bd, t, sg, plain=False):
    """t 手まで進めた局面の、実際の点差の増えと、深さごとの見込み（指す側から見た点）。plain：同じ局面を誤差0でも読む"""
    p = dict(depth=4, sigma=sg); tk = c.positions(bd, t, 4, sg)
    f, _ = c.play(bd, p, p, taken=tk, t0=t); ref = f if t % 2 == 0 else -f
    e = {d: best(bd, tk, d, t % 2, sg, c.PLIES - t) for d in DS}
    z = {d: best(bd, tk, d, t % 2, 0.0, c.PLIES - t) for d in DS} if plain else None
    return ref, e, z


def turns_gap(n):
    """n 手のうち、指す側が相手より多く取る回数（奇数なら1、偶数なら0）"""
    return n % 2


def main():
    t0 = time.time(); out = start()
    bd = c.Boards(2823, N)
    A, B = measure(bd, 20, c.SIGMA, True), measure(bd, 21, c.SIGMA, True)
    print("main", round(time.time() - t0, 1), flush=True)
    out["actual"] = {"from20": R(A[0].mean()), "from20_se": SE(A[0]), "from21": R(B[0].mean()), "from21_se": SE(B[0]), "gap_21_minus_20": R((B[0] - A[0]).mean()),
                     "mean": R((A[0].mean() + B[0].mean()) / 2)}
    rows, each = [], {}
    for d in DS:
        b20, b21 = A[1][d] - A[0], B[1][d] - B[0]; b = (b20 + b21) / 2; each[d] = b
        z = ((A[2][d] - A[0]) + (B[2][d] - B[0])) / 2
        made20, made21 = PT * (turns_gap(d) - turns_gap(20)), PT * (turns_gap(d) - turns_gap(19)); made = (made20 + made21) / 2
        rows.append({"depth": d, "est20": R(A[1][d].mean()), "est21": R(B[1][d].mean()), "bias20": R(b20.mean()), "bias21": R(b21.mean()), "bias": R(b.mean()), "se": SE(b),
                     "made20": made20, "made21": made21, "made": made, "counted": R(b.mean() - made), "error_part": R((b - z).mean()), "rest": R(z.mean() - made),
                     "good_side_pct": R((b > 0).mean() * 100, 2)})
    out["main"] = rows
    pick = lambda k, par: R(np.mean([r[k] for r in rows if r["depth"] % 2 == par]))
    out["parity_mean"] = {n: {k: pick(k, p) for k in ("bias", "made", "counted", "error_part", "rest", "bias20", "bias21")} for n, p in (("odd", 1), ("even", 0))}
    pairs = []
    for d in DS[:-1]:
        m = (each[d] + each[d + 1]) / 2
        pairs.append({"pair": f"{d}と{d + 1}", "bias_mean_of_two": R(m.mean()), "se": SE(m), "gap_abs": R(abs((each[d] - each[d + 1]).mean()))})
    out["pairs"] = pairs
    # ---- 確かめ ----
    rob = [{"variant": "主（誤差2点、20手・21手）", **{f"d{r['depth']}": r["bias"] for r in rows}, "actual_even": out["actual"]["from20"], "actual_odd": out["actual"]["from21"]}]
    for name, sg, ts in (("誤差0（対局も読みも）", 0.0, (20, 21)), ("10手・11手まで進める", c.SIGMA, (10, 11)), ("30手・31手まで進める", c.SIGMA, (30, 31))):
        m = [measure(bd, t, sg) for t in ts]
        rob.append({"variant": name, **{f"d{d}": R(np.mean([(e[d] - r).mean() for r, e, _ in m])) for d in DS}, "actual_even": R(m[0][0].mean()), "actual_odd": R(m[1][0].mean())})
        print(name, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob
    dump(out, "a2823_main.json"); wcsv(c.RES / "main.csv", rows); wcsv(c.RES / "pairs.csv", pairs); wcsv(c.RES / "robust.csv", rob)
    wcsv(c.DATA / "boards_bias.csv", [{"board": i + 1, "actual20": int(A[0][i]), "actual21": int(B[0][i]), **{f"bias_d{d}": R(each[d][i]) for d in DS}} for i in range(N)])

    x = np.arange(1, 7)
    # 図1：寄り
    fig, ax = plt.subplots(figsize=(8, 4.5)); v = [r["bias"] for r in rows]
    ax.bar(x, v, color=[c.ORANGE if d % 2 else c.BLUE for d in x], width=0.62)
    for a, b in zip(x, v):
        ax.text(a, b + (0.15 if b > 0 else -0.15), f"{R(b, 2):+.2f}".replace("-", "−"), ha="center", va="bottom" if b > 0 else "top", fontsize=10)
    ax.axhline(0, color=c.INK, lw=1); ax.set_ylim(-5, 6); ax.set_xticks(x); ax.set_xlabel("読む深さ（手）"); ax.set_ylabel("見込み−実際の平均（点）")
    ax.set_title("奇数の深さは良い側、偶数の深さは悪い側に寄る")
    c.save(fig, "a2823_bias_by_depth.png", SRC + "。1,000枚、20手と21手まで進めた局面の平均")

    # 図2：内わけ
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); w = 0.26
    for i, (k, lab, col) in enumerate((("made", "作りどおりの分（取る回数の差×5点）", c.GRAY), ("rest", "数えた分：誤差のほか", c.GREEN), ("error_part", "数えた分：見込みの誤差", c.ORANGE))):
        y = [r[k] for r in rows]; ax.bar(x + (i - 1) * w, y, width=w * 0.94, color=col, label=lab)
        for a, b in zip(x, y):
            ax.text(a + (i - 1) * w, b + (0.06 if b > 0 else -0.06), f"{R(b, 2):.2f}".replace("-", "−"), ha="center", va="bottom" if b > 0 else "top", fontsize=7.5)
    ax.axhline(0, color=c.INK, lw=1); ax.set_ylim(-3.1, 4.3); ax.set_xticks(x); ax.set_xlabel("読む深さ（手）"); ax.set_ylabel("寄りの内わけ（点）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("寄りの向きは作りどおりで決まり、大きさには数えた分も入る")
    c.save(fig, "a2823_breakdown.png", SRC + "。3つを足すと寄りになる")

    # 図3：20手・21手を分ける
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, [r["bias20"] for r in rows], "o-", color=c.GREEN, label="20手から（残り20手、取る回数は同じ）")
    ax.plot(x, [r["bias21"] for r in rows], "s-", color=c.INK, label="21手から（残り19手、指す側が1回多い）")
    ax.plot(x, v, "D--", color=c.ORANGE, label="2つの平均（主な値）"); ax.axhline(0, color=c.GRAY, lw=1)
    ax.set_xticks(x); ax.set_ylim(-9, 12.5); ax.set_xlabel("読む深さ（手）"); ax.set_ylabel("見込み−実際の平均（点）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("0の位置は比べる局面で動くが、奇数と偶数の開きは残る")
    c.save(fig, "a2823_from20_from21.png", SRC)
    print(json.dumps({a: b for a, b in out.items() if a != "field_check"}, ensure_ascii=False)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
