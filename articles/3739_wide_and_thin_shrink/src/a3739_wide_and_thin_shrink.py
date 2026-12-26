"""3739 重さが3割減ったとき、いちばん広い幅といちばん狭い幅は、それぞれ何%縮むのか？（石の角の取れ方）

石の断面（平らな形）の場で、150回（始めの広さの0.2%ずつ、計3割）当てる前とあとの2つの幅を石ごとに比べる。
場面だけの乱数は使わない（形と当たる向きは共通の場のもの）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (random_stones, same_stones, tumble, widths, area, basket_mean, mean_band, round_half_up, field_check, rounded, q_inv,
                    FIELD_EXPECTED, FIELD_SEED, CHIP, STONES, RES, DATA, save, BLUE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3739、乱数の種3729）。石の断面だけの計算"
RULES = [("half", "欠け0.1%（回数2倍）", dict(scale=.5)), ("quarter", "欠け0.05%（回数4倍）", dict(scale=.25)), ("double", "欠け0.4%（回数半分）", dict(scale=2)),
         ("faces5", "面が5つ", dict(faces=5)), ("faces9", "面が9つ", dict(faces=9)), ("flat20", "2割の回は平らな面が面ごと欠ける", dict(flat=.2)),
         ("rest", "欠けはそのときの広さの0.2%（150回）", dict(rest=True)), ("rest178", "欠けはそのときの広さの0.2%（178回）", dict(rest=True, hits=178))]


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[round_half_up(x, 6) if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


def shrink(s, k=0, marks=(150,), scale=1, flat=0.0, rest=False, hits=None, **_):
    """回（0.2%に読みかえた回数）ごとの、石ごとの縮み（%）。k は作り直しの番号（0が主な場）"""
    marks = (hits,) if hits else marks; at = {t: round(t / scale) for t in marks}
    _, kept = tumble(s, [CHIP * scale] * max(at.values()), seed=FIELD_SEED * 100 + k if k else FIELD_SEED, flat=flat, rest=rest, marks=tuple(at.values()))
    w0 = widths(*s); out = {}
    for t, i in at.items():
        w = widths(*kept[i]); out[t] = {"wide": 100 * (1 - w[0] / w0[0]), "thin": 100 * (1 - w[1] / w0[1]), "slim": w[0] / w[1], "area": area(*kept[i]), "shape": kept[i]}
    return w0, out


def summary(d):
    a, b = basket_mean(d["wide"]), basket_mean(d["thin"]); left = float(d["area"].mean())
    return {"wide": mean_band(a), "thin": mean_band(b), "diff": mean_band(a - b), "thin_more_pct": float((d["thin"] > d["wide"]).mean() * 100),
            "slim": float(d["slim"].mean()), "loss_pct": 100 * (1 - left), "same_shape": 100 * (1 - np.sqrt(left))}


def outline(ax, v, k, i, dx, color, fill, lw=1.6):
    p = v[i, :k[i]] - v[i, :k[i]].mean(0) + [dx, 0]; q = np.vstack([p, p[:1]])
    ax.fill(q[:, 0], q[:, 1], color=fill, zorder=1); ax.plot(q[:, 0], q[:, 1], color=color, lw=lw, zorder=2); return p


def main():
    got = field_check(); out = {"field_check": {"expected": FIELD_EXPECTED, "got": rounded(got), "all_equal": rounded(got) == FIELD_EXPECTED}}
    s = random_stones(); w0, res = shrink(s, marks=(50, 100, 150, 200, 250)); path = {t: summary(d) for t, d in res.items()}; m = res[150]
    out["main"] = path[150]; out["path"] = path; out["slim_start"] = float((w0[0] / w0[1]).mean())
    out["spread"] = {x: [float(q_inv(m[x], q)) for q in (.1, .5, .9)] for x in ("wide", "thin")}
    ratio = w0[0] / w0[1]; g = np.argsort(np.argsort(ratio)) * 4 // len(ratio)
    out["by_start_ratio"] = [{"group": i + 1, "ratio_start": float(ratio[g == i].mean()), "wide": float(m["wide"][g == i].mean()), "thin": float(m["thin"][g == i].mean()),
                              "thin_more_pct": float((m["thin"] > m["wide"])[g == i].mean() * 100)} for i in range(4)]
    out["remake"] = {k: summary(shrink(random_stones(seed=FIELD_SEED * 100 + k), k)[1][150]) for k in range(1, 6)}
    out["rules"] = {}
    for key, name, a in RULES:
        d = summary(next(iter(shrink(random_stones(faces=a.get("faces", 7)), **a)[1].values()))); out["rules"][key] = {"name": name, **d}
    out["box2"] = summary(shrink(same_stones("box", 4000, 2.0))[1][150])                      # 縦横2対1の四角（参考）
    (RES / "a3739_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    head = ["広い幅の縮み％", "広い幅の下", "広い幅の上", "狭い幅の縮み％", "狭い幅の下", "狭い幅の上", "差ポイント", "差の下", "差の上", "狭い幅の方が縮んだ石％", "長さと幅の比", "軽くなった％", "同じ形のままの縮み％"]
    row = lambda d: [*d["wide"], *d["thin"], *d["diff"], d["thin_more_pct"], d["slim"], d["loss_pct"], d["same_shape"]]
    write(RES / "by_loss.csv", ["当たった回数"] + head, [[t] + row(d) for t, d in path.items()])
    write(RES / "rules.csv", ["置き方"] + head, [["主な場"] + row(path[150])] + [[d["name"]] + row(d) for d in out["rules"].values()] + [[f"作り直し{k}"] + row(d) for k, d in out["remake"].items()] + [["縦横2対1の四角（4000個）"] + row(out["box2"])])
    write(DATA / "stones.csv", ["石", "始めの広い幅", "始めの狭い幅", "広い幅の縮み％", "狭い幅の縮み％"], [[i + 1, w0[0][i], w0[1][i], m["wide"][i], m["thin"][i]] for i in range(len(ratio))])

    # 図1：石1個の前とあと
    a, b = out["main"]["wide"][0], out["main"]["thin"][0]; i = int(np.flatnonzero((abs(m["wide"] - a) < 1.5) & (abs(m["thin"] - b) < 1.5))[0])
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for (v, k), dx, name, fill in ((s, 0, "磨く前", LIGHT), (m["shape"], 1.9, "3割軽くなったあと", LIGHT)):
        p = outline(ax, v, k, i, dx, INK, fill); d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1)); e, f = np.unravel_index(d.argmax(), d.shape)
        ax.plot(*p[[e, f]].T, color=BLUE, lw=2.4, label="いちばん広い幅" if dx == 0 else None)
        n = np.roll(p, -1, 0) - p; n = np.stack([n[:, 1], -n[:, 0]], 1); L = np.hypot(*n.T); ok = L > 1e-12; n = n[ok] / L[ok][:, None]; q = p[ok]
        h = ((q[:, None] - p[None]) * n[:, None]).sum(2); j = h.max(1).argmin(); o = p[h[j].argmax()]; ax.plot(*np.stack([o, o + n[j] * h[j].max()]).T, color=BLUE, lw=2, ls=(0, (4, 2)), label="いちばん狭い幅" if dx == 0 else None)
        ax.text(dx, -0.75, f"{name}\n広い幅 {round_half_up(d.max(), 3):.3f}・狭い幅 {round_half_up(h[j].max(), 3):.3f}", ha="center", va="top", fontsize=10)
    ax.set_aspect("equal"); ax.set_xlim(-0.95, 2.85); ax.set_ylim(-1.2, 0.85); ax.axis("off"); ax.legend(loc="upper center", frameon=False, ncol=2, fontsize=9.5)
    ax.set_title(f"広い幅のほうが大きい割合で縮む（{i + 1}番の石）")
    save(fig, "a3739_one_stone.png", SRC + "。2つの縮みがどちらも平均から1.5ポイント以内の、最も小さい番号の石を描いた")

    # 図2：減る重さごとの縮み
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = [0] + [t * .2 for t in path]
    ax.plot(x, [0] + [d["wide"][0] for d in path.values()], "-o", color=BLUE, label="いちばん広い幅"); ax.plot(x, [0] + [d["thin"][0] for d in path.values()], "-o", color=BLUE, mfc="white", label="いちばん狭い幅")
    z = np.linspace(0, 50, 101); ax.plot(z, 100 * (1 - np.sqrt(1 - z / 100)), ":", color=INK, label="同じ形のまま軽くなったとき（式）")
    for t in (150,):
        for w, dy, va in (("wide", 1.4, "bottom"), ("thin", -1.6, "top")):
            ax.text(t * .2, path[t][w][0] + dy, f"{round_half_up(path[t][w][0], 1)}%", ha="right" if w == "wide" else "left", va=va, fontsize=10)
    ax.set_xlabel("軽くなった割合（始めの重さに対する%）"); ax.set_ylabel("幅の縮み（%）"); ax.set_xlim(0, 52); ax.set_ylim(0, 40); ax.legend(frameon=False, loc="upper left"); ax.set_title("どの重さでも、広い幅のほうが大きい割合で縮む（10,000個の平均）")
    save(fig, "a3739_by_loss.png", SRC)

    # 図3：決まりを変える
    rows = [("主な場", out["main"])] + [(d["name"], d) for q, d in out["rules"].items() if q != "rest"]; fig, ax = plt.subplots(figsize=(8.8, 4.8)); y = np.arange(len(rows))[::-1]
    for j, (n, d) in zip(y, rows):
        c = BLUE if n == "主な場" else GRAY; ax.plot([d["thin"][0], d["wide"][0]], [j, j], color=c, lw=1.5); ax.plot(d["wide"][0], j, "o", color=c, ms=8); ax.plot(d["thin"][0], j, "o", color=c, mfc="white", ms=8)
        ax.text(d["wide"][0] + .4, j, f"{round_half_up(d['wide'][0], 1)}%", va="center", fontsize=9); ax.text(d["thin"][0] - .4, j, f"{round_half_up(d['thin'][0], 1)}%", va="center", ha="right", fontsize=9)
    ax.axvline(out["main"]["same_shape"], color=INK, ls=":", lw=1); ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows], fontsize=9); ax.set_xlim(10, 31); ax.set_ylim(-.7, len(rows) - .3); ax.set_xlabel("3割軽くなったときの幅の縮み（%、軸は10から）")
    ax.plot([], [], "o", color=GRAY, label="いちばん広い幅"); ax.plot([], [], "o", color=GRAY, mfc="white", label="いちばん狭い幅"); ax.plot([], [], ":", color=INK, label="同じ形のまま（16.3%、式）"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.45, -.14), ncol=3)
    ax.set_title("置き方を変えても、広い幅のほうが多く縮む"); save(fig, "a3739_rules.png", SRC, y=-.07)


if __name__ == "__main__":
    main()
