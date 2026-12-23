"""3268 1つの面で5か所だけ厚さを測ると、目標の8割に届かない所がある面の何%を見つけられるのか？（塗りの重ね幅）

共通の場（場の種3261）を使い、でたらめに測る位置はこの場面の種（3268）で足す。
見つける割合は面の%。値の3つ組は［平均, 幅の下, 幅の上］。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *


SRC = f"出典：作成者が置いた架空の塗りの場（乱数の種 {FIELD_SEED}）"
REMAKES = (326101, 326102, 326103, 326104, 326105)      # 場を作り直すときの種
HEAD = 2500                                             # 確かめに使う面の数（主な値と作り直しは10,000面）
SHAPES = (("端で急に薄くなる山（主）", steep), ("端へなだらかに薄くなる山", gentle), ("真ん中が平らに近い山", broad))
HATCH = dict(hatch="///", edgecolor="white", linewidth=0)


def band(v):
    """面ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def ratio(a, b):
    """面ごとの値の平均どうしの比と、面を選び直した幅。割る側が0.05%に届かなければ、比が大きく振れるので None"""
    return list(boot_band(lambda x, y: x / y, a, b)) if np.mean(b) >= .05 else None


def head(F, n=HEAD):
    return {k: v[:n] for k, v in F.items()}


def cell(v):
    return "" if v is None else f"{round_half_up(v, 4):.4f}" if isinstance(v, (float, np.floating)) else str(v)


def write_csv(path, rows):
    """幅つきの値は 名前・名前_lo・名前_hi の3列に分ける。小数は四捨五入で4桁"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, list):
                d.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]})
            else:
                d[k] = v
        flat.append(d)
    keys = list(dict.fromkeys(k for d in flat for k in d))
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for d in flat:
            f.write(",".join(cell(d.get(k)) for k in keys) + "\n")


def err(rows):
    """幅の線の長さ（下の並び・上の並び）"""
    return [[b[0] - b[1] for b in rows], [b[2] - b[0] for b in rows]]


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("終わり", round(time.time() - t0, 1), "秒")
TRIES = 100                                                 # 1つの面で測り直す回数（でたらめに測るとき）


def evenly(gap, n=5):
    """帯を横切る向きに、面の真ん中から両側へ gap ずつ離した n か所"""
    return [int(SIZE // 2 + (i - n // 2) * gap) for i in range(n)]


def found(B, spots):
    """決めた場所のどれか1つでも薄ければ、見つけたと数える（面ごとに0か100）"""
    return 100.0 * B[:, spots].any(1)


def by_chance(B, pos, n=5):
    """でたらめな n か所で見つける割合（面ごと、測り直し100回の平均）"""
    return 100 * np.take_along_axis(B, pos[:len(B), :, :n].reshape(len(B), -1), 1).reshape(len(B), TRIES, n).any(2).mean(1)


def look(F, pos, pitch=P50, shake=SHAKE, shape=steep, line=LINE, n=5):
    """薄い所のある面だけを分母にして、見つける割合を出す"""
    B = coat(F, pitch, shake, shape) < line; has = B.any(1); t = B.mean(1)[has]
    r = {"faces": len(B), "faces_with_thin_pct": float(100 * has.mean()), "chance": band(by_chance(B, pos, n)[has]), "calc": float(100 * (1 - (1 - t) ** n).mean())}
    if n == 5:
        x, y, c = found(B, evenly(200))[has], found(B, evenly(180))[has], by_chance(B, pos, n)[has]
        r.update({"gap200": band(x), "gap180": band(y), "one_spot": band(found(B, [500])[has]), "chance_minus_gap200": band(c - x), "gap180_minus_gap200": band(y - x)})
    return r


def main():
    t0 = time.time(); out = start(); F = make_field(); pos = np.random.default_rng([3268, FIELD_SEED]).integers(0, SIZE, (FACES, TRIES, 20))
    B = coat(F) < LINE; m = look(F, pos); t = B.mean(1)
    m.update({"center_and_corners": band(found(B, [100, 500, 900])), "same_band": band(found(B, [500])), "calc_from_mean_width": float(100 * (1 - (1 - t.mean()) ** 5)),
              "thin": band(100 * t)}); out["main"] = m
    # 測る間隔を5ずつ変える
    gaps = list(range(10, 226, 5)); by = []
    C = coat(F, P25) < LINE; hc = C.any(1); D = coat(F, P67) < LINE; hd = D.any(1); Z = coat(F, shake=0) < LINE; hz = Z.any(1)
    for g in gaps:
        e = evenly(g); by.append({"gap": g, "o50": band(found(B, e)), "o50_calm": band(found(Z, e)[hz]), "o25": band(found(C, e)[hc]), "o67": band(found(D, e)[hd])})
    out["by_gap"] = by; write_csv(RES / "by_gap.csv", by)
    out["by_gap_chance"] = {"o50": m["chance"], "o50_calm": band(by_chance(Z, pos)[hz]), "o25": band(by_chance(C, pos)[hc]), "o67": band(by_chance(D, pos)[hd])}
    rem = []
    for s in REMAKES:
        rem.append({"seed": s, **look(make_field(s), np.random.default_rng([3268, s]).integers(0, SIZE, (FACES, TRIES, 20)))})
    out["remake"] = rem; write_csv(RES / "remake.csv", rem)
    G = head(F); rows = [{"setting": f"{n}か所", **look(G, pos, n=n)} for n in (1, 3, 5, 10, 20)]
    for name, w in (("ぶれ0", dict(shake=0)), ("ぶれ2", dict(shake=2)), ("ぶれ10", dict(shake=10)), ("重ね幅25%", dict(pitch=P25)), ("重ね幅67%", dict(pitch=P67)),
                    ("線を7割", dict(line=.7)), ("線を7割5分", dict(line=.75)), (SHAPES[1][0], dict(shape=gentle)), (SHAPES[2][0], dict(shape=broad))):
        rows.append({"setting": name, **look(G, pos, **w)})
    out["settings"] = rows; write_csv(RES / "settings.csv", rows)
    T = coat(G); v = np.take_along_axis(T, pos[:HEAD, :, :5].reshape(HEAD, -1), 1).reshape(HEAD, TRIES, 5)
    out["five_values"] = {"faces": HEAD, "min_of_five": band(100 * v.min(2).mean(1)), "true_lowest": band(lowest(T)), "mean_of_five_below_line_pct": band(100 * (v.mean(2) < LINE).mean(1))}
    miss = 0
    for i in range(200):
        for r in range(TRIES): miss += any(T[i, p] < LINE for p in pos[i, r, :5])
    out["plain_check"] = {"plain": miss, "fast": int(round(by_chance(T[:200] < LINE, pos).sum()))}

    # 図1：測る場所の決め方
    st = [("でたらめ\nな5か所", m["chance"]), ("等間隔\n（間隔180）", m["gap180"]), ("等間隔\n（間隔200）", m["gap200"]), ("真ん中と\n四隅", m["center_and_corners"]), ("同じ帯に\n沿って5か所", m["same_band"])]
    fig, ax = plt.subplots(figsize=(8, 4.4)); ax.bar(range(5), [q[0] for _, q in st], width=.6, color=BLUE, label="見つける割合（重ね幅50%）"); ax.errorbar(range(5), [q[0] for _, q in st], yerr=err([q for _, q in st]), fmt="none", ecolor=INK, capsize=3, lw=1)
    for i, (_, q) in enumerate(st): ax.text(i, q[2] + 1.2, f"{q[0]:.1f}%", ha="center", fontsize=11)
    ax.plot([-.4, .4], [m["calc"]] * 2, color=GRAY, lw=3, label=f"計算の値（{m['calc']:.1f}%）"); ax.set_xticks(range(5)); ax.set_xticklabels([s for s, _ in st], fontsize=9.5)
    ax.set_ylim(0, 65); ax.set_ylabel("薄い所を見つける割合（面の%）"); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("同じ5か所でも、置き方で見つける割合は大きく変わる")
    save(fig, "a3268_where_to_measure.png", SRC + "。重ね幅50%・ぶれ5・10,000面。細い線は平均の幅")

    # 図2：測る間隔
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True); al = out["by_gap_chance"]
    for ax, k, col, p, tt in ((axs[0], "o50", BLUE, 50, "重ね幅50%（帯の間隔50）"), (axs[1], "o25", ORANGE, 75, "重ね幅25%（帯の間隔75）")):
        ax.plot(gaps, [r[k][0] for r in by], "o-", color=col, lw=1.8, ms=4, label="等間隔に5か所"); ax.axhline(al[k][0], color=INK, ls="--", lw=1.1, label="でたらめな5か所")
        for i, q in enumerate(range(p, 226, p)): ax.axvline(q, color=INK, ls=":", lw=1, label="帯の間隔の整数倍" if i == 0 else None)
        ax.set_title(tt, fontsize=11); ax.set_xlabel("測る間隔"); ax.set_ylim(0, 70); ax.set_xlim(0, 230); ax.legend(frameon=True, fontsize=9, loc="lower center", ncol=1, framealpha=1, edgecolor="white")
    axs[0].set_ylabel("薄い所を見つける割合（面の%）"); fig.suptitle("ぶれ5・主の山の形では、測る間隔が帯の間隔の整数倍だと見つける割合が落ちる", fontsize=13); fig.tight_layout()
    save(fig, "a3268_by_gap.png", SRC + "。ぶれ5・主の山の形・10,000面")

    # 図3：先頭の面の断面と測る場所
    y = 100 * coat(head(F, 1))[0]; fig, axs = plt.subplots(2, 1, figsize=(8.4, 5), sharex=True, sharey=True)
    for ax, g in zip(axs, (200, 180)):
        e = evenly(g); ax.plot(XS, y, color=BLUE, lw=1.4, label="厚さ"); ax.axhline(80, color=INK, ls=":", lw=1.1); ax.fill_between(XS, y, 80, where=y < 80, facecolor=LIGHT, edgecolor=INK, lw=.5, label="8割に届かない所", interpolate=True)
        ax.plot(XS[e], y[e], "o", color=INK, ms=6, label="測る5か所"); ax.set_ylim(40, 165); ax.set_ylabel("厚さ（%）"); ax.set_title(f"間隔{g}" + ("（帯の間隔50の4倍）" if g == 200 else "（帯の間隔50の3.6倍）"), fontsize=11, loc="left"); ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
    axs[1].set_xlabel("帯を横切る向きの位置"); fig.tight_layout(); save(fig, "a3268_first_face.png", SRC + "。重ね幅50%・ぶれ5。先頭の面")
    write_csv(DATA / "first_face_cut.csv", [{"x": float(XS[i]), "thickness": float(y[i])} for i in range(SIZE)])
    write_csv(DATA / "where_to_measure.csv", [{"way": s.replace("\n", ""), "found": q} for s, q in st])
    finish(out, "a3268_main.json", t0)


if __name__ == "__main__":
    main()
