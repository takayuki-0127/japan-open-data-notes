"""3073 候補の中に本当の書き手がいる文の95%を残す線で、だれの文でもない500語の文を「候補にいない」と言える割合は何%か（書き手の見分け）

20人の場を作り、1〜10人目を候補、11〜20人目を候補にいない人とする。線は候補の文だけで決める。この場面で足す乱数はない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_text, distance, pick, field_check, rounded, round_half_up, save, FIELD_EXPECTED, BLOCK, DATA, RES, BLUE, LIGHT, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3073）。"
LENS = (200, 300, 500, 700, 1000, 1500, 2000)
REMAKE = (306901, 306902, 306903, 306904, 306905)



def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def spread(rows, key):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = [r[key][0] if isinstance(r[key], list) else r[key] for r in rows]
    return [min(v), max(v)]


def grow(F, lengths):
    """文を100語ずつ書き足し、lengths の長さごとに（長さ, 文での割合）を返す"""
    x = 0
    for k in range(max(lengths) // BLOCK):
        x = x + write_text(F["rate"], BLOCK, F["seed"], start=k)
        if BLOCK * (k + 1) in lengths:
            yield BLOCK * (k + 1), x / (BLOCK * (k + 1))


def line_of(a, keep=.95):
    """候補の文の近さ a の、小さい方から keep の所の値"""
    k = int(np.ceil(keep * a.size)) - 1
    return float(np.partition(a, k, axis=None)[k])


def beyond(inn, out, keep=.95, reps=500):
    """［線を超えた候補にいない人の文の割合（%）, 幅の下, 幅の上］。線も数えて決めるので、組を束にした引き直しで幅を出す（引き直しの種1）"""
    f = lambda a, o: float(100 * (o > line_of(a, keep)).mean())
    g = np.random.default_rng(1); r = []
    for _ in range(reps):
        i = g.integers(0, len(inn), len(inn)); r.append(f(inn[i], out[i]))
    return [f(inn, out), float(np.quantile(r, .025)), float(np.quantile(r, .975))]


def near(F, x, c, use=slice(0, 30)):
    """文ごとの、いちばん近い候補（最初の c 人）との近さ［組×文］"""
    return distance(x, F["sample"][:, :c], use).min(2)


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    F = make_field(writers=20); rows = []; keepers = {}
    for n, x in grow(F, LENS):
        d = distance(x, F["sample"][:, :10]); m = d.min(2); i, o = m[:, :10], m[:, 10:]; ln = line_of(i)
        ok = pick(d)[:, :10] == np.arange(10); stay = i <= ln
        rows.append({"length": n, "line": ln, "beyond": beyond(i, o, reps=2000), "kept_inside_pct": float(100 * stay.mean()), "median_inside": float(np.median(i)), "median_outside": float(np.median(o)),
                     "outside_below_inside_median_pct": float(100 * (o <= np.median(i)).mean()), "hit_among_kept_pct": float(100 * ok[stay].mean()), "hit_all_pct": float(100 * ok.mean())})
        if n in (500, 2000):
            keepers[n] = (i, o, ln)
        if n == 500:
            out["keep"] = [{"keep_pct": round(100 * k), "line": line_of(i, k), "beyond": beyond(i, o, k, reps=2000)} for k in (.9, .95, .99)]
            s = np.sort(d, 2); z = s[:, :, 0] / s[:, :, 1]
            out["ratio_line"] = {"line": line_of(z[:, :10]), "beyond": beyond(z[:, :10], z[:, 10:])}
            out["half_split"] = {"line_first_1000": line_of(i[:1000]), "beyond_last_1000_pct": float(100 * (o[1000:] > line_of(i[:1000])).mean()), "kept_last_1000_pct": float(100 * (i[1000:] <= line_of(i[:1000])).mean())}
            e = near(F, x, 10, slice(0, 100)); out["words_100"] = {"beyond": beyond(e[:, :10], e[:, 10:])}
            e = near(F, x, 3); out["candidates_3"] = {"beyond": beyond(e[:, :3], e[:, 10:])}
            with open(DATA / "nearest_500.csv", "w", encoding="utf-8") as h:
                h.write("from,to,in_list,not_in_list\n"); b = np.arange(0, .1601, .005)
                p, q = np.histogram(i, b)[0], np.histogram(o, b)[0]
                for k in range(len(p)):
                    h.write(f"{b[k]:.3f},{b[k + 1]:.3f},{p[k]},{q[k]}\n")
                h.write(f"{b[-1]:.3f},,{int((i >= b[-1]).sum())},{int((o >= b[-1]).sum())}\n")
    out["by_length"] = rows; out["main"] = next(r for r in rows if r["length"] == 500)
    del F, x, d
    G = make_field(writers=60); e = near(G, write_text(G["rate"], 500) / 500, 50)
    out["candidates_50"] = {"beyond": beyond(e[:, :50], e[:, 50:], reps=300)}; del G, e
    out["remake"] = []
    for j in REMAKE:
        G = make_field(j, writers=20); m = near(G, write_text(G["rate"], 500, j) / 500, 10)
        out["remake"].append({"seed": j, "line": line_of(m[:, :10]), "beyond": beyond(m[:, :10], m[:, 10:])}); del G
    out["remake_range"] = {k: spread(out["remake"], k) for k in ("line", "beyond")}
    (RES / "a3073_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_length.csv", [{**{k: v for k, v in r.items() if k != "beyond"}, **flat("beyond", r["beyond"])} for r in rows])
    ways = [("残す割合90%", out["keep"][0]), ("残す割合95%（主な場）", out["keep"][1]), ("残す割合99%", out["keep"][2]), ("1位と2位の比で引く線", out["ratio_line"]), ("100個の語で照らす", out["words_100"]),
            ("候補3人", out["candidates_3"]), ("候補50人", out["candidates_50"])] + [(f"作り直し（種{r['seed']}）", r) for r in out["remake"]]
    write_csv(RES / "other_ways.csv", [{"way": a, **flat("beyond", r["beyond"])} for a, r in ways])

    # ---- 図1：近さの山 ----
    fig, ax = plt.subplots(2, 1, figsize=(8.4, 6.6))
    for p, n, w in ((ax[0], 500, .004), (ax[1], 2000, .0015)):
        i, o, ln = keepers[n]; top = .16 if n == 500 else .06; b = np.arange(0, top + w / 2, w)
        p.hist(o.ravel(), b, weights=np.full(o.size, 100 / o.size), color=LIGHT, edgecolor=INK, lw=.5, hatch="///", label="候補にいない人の文")
        p.hist(i.ravel(), b, weights=np.full(i.size, 100 / i.size), color=BLUE, alpha=.62, label="候補の文")
        p.axvline(ln, color=INK, ls="--", lw=1.3, label="候補の文の95%を残す線"); p.set_xlim(0, top); p.set_ylim(0, p.get_ylim()[1] * 1.12)
        v = next(r for r in rows if r["length"] == n)["beyond"][0]
        p.text(ln + top * .012, p.get_ylim()[1] * .55, f"線の右＝「いない」\n候補にいない人の文の{num(v, 1)}%", fontsize=9.5, va="top")
        p.set_title(f"{n:,}語の文", fontsize=11.5); p.set_ylabel("文の割合（%）"); p.legend(frameon=False, fontsize=9, loc="upper right")
    ax[1].set_xlabel("いちばん近い候補との近さ（右ほど遠い）")
    fig.suptitle("500語では2つの山が大きく重なり、2,000語ではほぼ離れる", y=.99); fig.tight_layout()
    save(fig, "a3073_two_hills.png", SRC + "それぞれ20,000本。横軸の右の外に出た文は描いていない")

    # ---- 図2：文の長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); xs = range(len(rows))
    ax.bar(xs, [r["beyond"][0] for r in rows], color=LIGHT, edgecolor=INK, lw=.8, hatch="///", width=.62, label="候補にいない人の文を「いない」と言えた割合")
    for k, r in enumerate(rows):
        ax.plot([k, k], r["beyond"][1:], color=INK, lw=1.4); ax.text(k, r["beyond"][2] + 1.5, num(r["beyond"][0], 1), ha="center", fontsize=10)
    ax.set_xticks(xs); ax.set_xticklabels([f"{r['length']:,}語" for r in rows]); ax.set_ylim(0, 108); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("短い文ほど、候補にいない人を「いない」と言いにくい")
    save(fig, "a3073_by_length.png", SRC + "線は長さごとに引き直し、どれも候補の文の95%が残る。細い縦線は95%の幅")

    # ---- 図3：線の引き方・候補の人数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); w7 = ways[:7]; ys = np.arange(7)[::-1]
    ax.barh(ys, [r["beyond"][0] for _, r in w7], color=LIGHT, edgecolor=INK, lw=.8, hatch="///", height=.6, label="候補にいない人の文を「いない」と言えた割合")
    for y, (_, r) in zip(ys, w7):
        ax.plot(r["beyond"][1:], [y, y], color=INK, lw=1.4); ax.text(r["beyond"][2] + .7, y, num(r["beyond"][0], 1), va="center", fontsize=10)
    ax.set_yticks(ys); ax.set_yticklabels([a for a, _ in w7]); ax.set_xlim(0, 60); ax.set_ylim(-.6, 7.5); ax.set_xlabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("500語の文：線の引き方と候補の人数で変わる")
    save(fig, "a3073_other_lines.png", SRC + "書いていない所は、残す割合95%・候補10人・30個の語。細い横線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], round(time.time() - t0, 1), "秒")


if __name__ == "__main__":
    main()
