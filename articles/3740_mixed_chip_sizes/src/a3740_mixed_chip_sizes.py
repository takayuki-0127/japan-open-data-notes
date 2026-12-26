"""3740 1回の欠けの平均が同じでも、大きい欠けと小さい欠けがまざると、2割軽くなったときの円に足りない分は、いつも同じ大きさで欠けるときの何倍になるのか？（石の角の取れ方）

石の断面（平らな形）の場。同じ石・同じ当たる向きで、1回の欠けの大きさの並びだけを変え、減る重さをどの石もちょうど2割にそろえて比べる。
乱数：欠けの大きさは [3740, 1]（作り直しは 374001〜374005）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (random_stones, tumble, area, roundness, basket_mean, mean_band, ratio_band, round_half_up, field_check, rounded,
                    FIELD_EXPECTED, FIELD_SEED, CHIP, STONES, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3740、乱数の種3729・3740）。石の断面だけの計算"
SEED, LOSS = 3740, .2
NAMES = {"same": "いつも0.2%", "two": "(ア) 8割が0.05%・2割が0.8%", "many_small": "(イ) 小さい欠けほど多い（1%で頭打ち）", "even": "0〜0.4%に均しくばらつく",
         "two_04": "0.05%と0.4%がまざる", "two_12": "0.05%と1.2%がまざる"}
RULES = [("half", "欠けの平均0.1%", dict(scale=.5)), ("quarter", "欠けの平均0.05%", dict(scale=.25)), ("double", "欠けの平均0.4%", dict(scale=2)), ("faces5", "面が5つ", dict(faces=5)), ("faces9", "面が9つ", dict(faces=9)),
         ("flat20", "2割の回は平らな面が面ごと欠ける", dict(flat=.2))]


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[round_half_up(x, 6) if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


def chips(kind, n, turns, seed, mean=CHIP):
    """石ごとの欠けの並び［回×石］。平均は mean。合計が2割に届く回の欠けを、ちょうど2割になるように切る"""
    u = np.random.default_rng([seed, 1]).random((turns, n))
    if kind == "two":
        c = np.where(u < .2, 4 * mean, mean / 4)
    elif kind in ("two_04", "two_12"):                                      # 小さい方は 0.05% のまま。大きい方の割合を、平均が 0.2% になるように決める
        big = {"two_04": 2, "two_12": 6}[kind] * mean; c = np.where(u < (mean - mean / 4) / (big - mean / 4), big, mean / 4)
    elif kind == "even":
        c = u * 2 * mean
    elif kind == "many_small":                                              # 平均の5倍で頭打ち。頭打ちのあとの平均が mean になるように広げる
        top = 4.965114231744276; c = np.minimum(-np.log(1 - u), top) * mean / (1 - np.exp(-top))
    else:
        c = np.full((turns, n), kind)
    s = np.cumsum(c, 0); c = np.maximum(0, np.minimum(c, LOSS - (s - c))); c[c < 1e-12] = 0; return c


def play(s, kind, k=0, mean=CHIP, flat=0.0):
    f, x = (FIELD_SEED * 100 + k, SEED * 100 + k) if k else (FIELD_SEED, SEED); turns = round((260 if isinstance(kind, str) and kind != "same" else 100) * CHIP / mean)
    if kind == "same":
        kind = mean
    elif not isinstance(kind, str):
        turns = round(LOSS / kind) + 1
    c = chips(kind, len(s[1]), turns, x, mean); hits = (c > 0).sum(0); c = c[:hits.max()]; assert np.allclose(c.sum(0), LOSS, atol=1e-10)
    e, _ = tumble(s, c, seed=f, flat=flat); weight = float((c ** 2).sum() / c.sum() * 100)
    return e, 100 - roundness(*e), {"hits": float(hits.mean()), "weight_mean_chip": weight, "biggest": float(c.max() * 100), "mean_chip": float(c.sum() / hits.sum() * 100)}, hits


def table(s, kinds, k=0, mean=CHIP, flat=0.0, shapes=None):
    o, v = {}, {}
    for q in kinds:
        e, lack, info, hits = play(s, q, k, mean, flat); v[q] = (lack, hits); b = basket_mean(lack); o[str(q)] = {"lack": mean_band(b), "ratio": ratio_band(b, basket_mean(v["same"][0])), "worse_pct": float((lack > v["same"][0]).mean() * 100), **info}
        if shapes is not None:
            shapes[q] = e
    return o, v


def main():
    got = field_check(); out = {"field_check": {"expected": FIELD_EXPECTED, "got": rounded(got), "all_equal": rounded(got) == FIELD_EXPECTED}}
    s = random_stones(); shapes = {}; out["main"], v = table(s, list(NAMES), shapes=shapes)
    out["always"], _ = table(s, ["same", .0005, .001, .004, .0065, .008]); a = {q: x["ratio"][0] for q, x in out["always"].items()}
    out["guess_two"] = {"by_hits": .8 * a["0.0005"] + .2 * a["0.008"], "by_weight": .2 * a["0.0005"] + .8 * a["0.008"]}   # いつも同じ大きさの2つの場の倍を、回数の割合・重さの割合で平均した見込み
    out["remake"] = {k: table(random_stones(seed=FIELD_SEED * 100 + k), ["same", "two", "many_small", "even"], k)[0] for k in range(1, 6)}
    out["rules"] = {key: {"name": name, **table(random_stones(faces=q.get("faces", 7)), ["same", "two", "many_small", "even"], mean=CHIP * q.get("scale", 1), flat=q.get("flat", 0.0))[0]} for key, name, q in RULES}
    (RES / "a3740_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    row = lambda d: [*d["lack"], *d["ratio"], d["hits"], d["weight_mean_chip"], d["worse_pct"]]
    head = ["足りない分ポイント", "足りない分の下", "足りない分の上", "倍", "倍の下", "倍の上", "当たった回数の平均", "重さで見た欠けの平均％", "同じ大きさより足りない石％"]
    write(RES / "kinds.csv", ["欠けの大きさ"] + head, [[NAMES[q]] + row(d) for q, d in out["main"].items()] + [[f"いつも{float(q) * 100:g}%"] + row(d) for q, d in out["always"].items() if q != "same"])
    write(RES / "rules.csv", ["置き方", "同じ大きさの足りない分", "(ア)の倍", "(イ)の倍", "均しくばらつく倍"], [[n, d["same"]["lack"][0]] + [d[q]["ratio"][0] for q in ("two", "many_small", "even")] for n, d in [("主な場", out["main"])] + [(x["name"], x) for x in out["rules"].values()] + [(f"作り直し{k}", x) for k, x in out["remake"].items()]])
    write(DATA / "stones.csv", ["石", "同じ大きさの足りない分", "(ア)の足りない分", "(イ)の足りない分", "(ア)の回数", "(イ)の回数"], [[i + 1, v["same"][0][i], v["two"][0][i], v["many_small"][0][i], int(v["two"][1][i]), int(v["many_small"][1][i])] for i in range(len(s[1]))])

    # 図1：石1個の形
    use = ("same", "many_small", "two"); L = np.array([v[q][0] for q in use]); mean = L.mean(1); i = int(np.flatnonzero((abs(L - mean[:, None]) < .5).all(0))[0]); fig, ax = plt.subplots(figsize=(8.8, 3.8))
    for j, (q, fill) in enumerate(zip(use, (LIGHT, "white", "#f7c4ae"))):
        e, k = shapes[q]; p = e[i, :k[i]] - s[0][i, :7].mean(0) + [j * 1.45, 0]; z = np.vstack([p, p[:1]]); o = s[0][i, :7] - s[0][i, :7].mean(0) + [j * 1.45, 0]; o = np.vstack([o, o[:1]])
        ax.plot(*o.T, ":", color=GRAY, lw=1, label="磨く前の形" if j == 0 else None); ax.fill(*z.T, color=fill); ax.plot(*z.T, color=BLUE if q == "same" else ORANGE, lw=1.6)
        ax.text(j * 1.45, -.86, {"same": "いつも0.2%", "many_small": "(イ) 小さい欠けほど多い", "two": "(ア) 0.05%と0.8%"}[q] + f"\n円に足りない分 {round_half_up(L[j, i], 1)}ポイント", ha="center", va="top", fontsize=10)
    ax.set_aspect("equal"); ax.set_xlim(-.85, 3.75); ax.set_ylim(-1.15, .85); ax.axis("off"); ax.legend(frameon=False, loc="upper right", fontsize=9); ax.set_title(f"どれも2割軽くなった同じ石（{i + 1}番）"); save(fig, "a3740_one_stone.png", SRC + "。足りない分が3つとも平均から0.5ポイント以内の、最も小さい番号の石を描いた")

    # 図2：足りない分
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); z = [("same", "いつも\n0.2%", BLUE, {}), ("even", "0〜0.4%に\n均しく", "white", dict(edgecolor=ORANGE, hatch="//")), ("many_small", "(イ) 小さい欠け\nほど多い", "white", dict(edgecolor=ORANGE, linewidth=1.8)), ("two", "(ア) 0.05%と\n0.8%", ORANGE, {})]
    for j, (q, n, c, w) in enumerate(z):
        d = out["main"][q]; ax.bar(j, d["lack"][0], color=c, width=.6, **w); ax.text(j, d["lack"][0] + .12, f"{round_half_up(d['lack'][0], 2):.2f}\n（{round_half_up(d['ratio'][0], 2):.2f}倍）", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels([n for _, n, _, _ in z]); ax.set_ylim(0, 6.2); ax.set_ylabel("円に足りない分（ポイント）"); ax.set_title("欠けの平均はどれも0.2%、減る重さもどれも2割（10,000個の平均）"); save(fig, "a3740_kinds.png", SRC)

    # 図3：重さで見た欠けの平均と、倍
    fig, ax = plt.subplots(figsize=(8.2, 4.8)); w = sorted((x["weight_mean_chip"], x["ratio"][0]) for x in out["always"].values()); ax.plot(*zip(*w), "-o", color=GRAY, ms=5, label="いつも同じ大きさで欠ける（横軸の大きさ）"); ax.plot(.2, 1, "o", color=BLUE, ms=10, label="いつも0.2%")
    for q, n, fc, pos in (("even", "0〜0.4%に均しく", "white", (.03, -.07)), ("many_small", "(イ)", "white", (.02, .0)), ("two_04", "0.05%と0.4%", ORANGE, (.06, -.06)), ("two", "(ア) 0.05%と0.8%", ORANGE, (.02, -.05)), ("two_12", "0.05%と1.2%", ORANGE, (-.02, -.09))):
        d = out["main"][q]; x, y = d["weight_mean_chip"], d["ratio"][0]; ax.plot(x, y, "s", color=ORANGE, mfc=fc, ms=9); ax.annotate(n, (x, y), (x + pos[0], y + pos[1]), fontsize=9, ha="right" if pos[0] < 0 else "left", va="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=.8, shrinkB=5) if q in ("two_04", "even") else None)
    ax.plot([], [], "s", color=ORANGE, label="大小がまざる（1回の平均は0.2%）"); ax.set_xlabel("重さで見た欠けの平均（減った重さ1つ分が、平均で何%の欠けで落ちたか）"); ax.set_ylabel("円に足りない分の倍（いつも0.2%＝1）"); ax.set_xlim(0, 1.15); ax.set_ylim(.6, 1.8); ax.legend(frameon=False, loc="upper left", fontsize=9); ax.set_title("まざる5通りは、重さで見た平均の大きさでいつも欠ける石より丸い"); save(fig, "a3740_weight_mean.png", SRC)


if __name__ == "__main__":
    main()
