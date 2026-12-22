"""3030 基準の端からはみ出す木を、重なり20年以上でよいとして照らすのと40年以上を求めるのとで、当たる割合は何ポイント違うか（年輪の照合）

共通の場（場の種3021）の10,000回。80年分の木の始まりを基準の361年目に置き、前の40年だけを基準に重ねる。
はみ出しは基準の後ろ側だけに許し、重なった年だけで相関を出す。この場面で足す乱数はない（場の乱数だけを使う）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tree, corr_all, mean_band, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, BASE, DATA, RES, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3030）。"
N = 80
NEEDS = (10, 15, 20, 25, 30, 35, 40)
REMAKE = [302101, 302102, 302103]


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f)
    got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def pct(x):
    """割合（%）の平均・幅の下・幅の上"""
    return list(mean_band(np.asarray(x, dtype=float) * 100.0))


def dif(x, y):
    """同じ回どうしで引いた差（ポイント）"""
    return pct(np.asarray(x, dtype=float) - np.asarray(y, dtype=float))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """3つ組を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def over_all(x, base, need):
    """基準の後ろへはみ出してもよいとして、重なりが need 年以上ある全部の位置の相関と、位置ごとの重なりの年数"""
    n, T = x.shape[1], base.shape[1]
    c = corr_all(x, base)
    lens = np.full(T - need + 1, n)
    ex = []
    for m in range(n - 1, need - 1, -1):
        a = x[:, :m]; b = base[:, T - m:].astype(np.float64)
        a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
        ex.append((a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1)))
        lens[T - m] = m
    return np.concatenate([c, np.stack(ex, 1)], 1), lens


def place(f, inside, share, need=10):
    """基準に inside 年だけ入る木（None なら、まるごと入る木）の、全部の位置の相関・重なりの年数・本当の位置"""
    s = None if inside is None else np.full(len(f["u"]), BASE - inside)
    x, s = tree(f, N, share, start=s)
    c, lens = over_all(x, f["g"][:, :BASE], need)
    return c, lens, s


def pick(c, k):
    """重なり k 年以上の位置だけから選ぶ。位置は古い順なので、前から 基準の年数−k＋1 か所を見る"""
    return c[:, :BASE - k + 1].argmax(1)


def main():
    f = make_field()
    out = {"field_check": check_field(f), "by_need": []}
    rows, hits, shown = [], {}, None
    # 相関を素朴に出した値と照らす（10回・全部の位置）
    x, _ = tree(f, N, start=np.full(len(f["u"]), BASE - 40))
    c, L = over_all(x[:10], f["g"][:10, :BASE], 10)
    out["naive_max_diff"] = float(max(abs(c[r, p] - np.corrcoef(x[r, :L[p]], f["g"][r, p:p + L[p]])[0, 1]) for r in range(10) for p in range(c.shape[1])))
    del x
    for inside, share in ((40, .4), (30, .4), (60, .4), (None, .4), (40, .5), (40, .6)):
        c, L, s = place(f, inside, share)
        w = c * np.sqrt(L)
        ks = NEEDS + ((60, 80) if inside is None else (50, 60) if inside == 60 else ())
        for k in ks:
            p = pick(c, k); h = p == s; miss = ~h
            hits[inside, share, k] = h
            r = {"inside": N if inside is None else inside, "share": share, "need": k, "places": BASE - k + 1, "hit": pct(h), "hit_root": pct(pick(w, k) == s),
                 "miss_in_short_places_pct": pct(L[p[miss]] < 40), "n_miss": int(miss.sum())}
            out["by_need"].append(r)
            rows.append({"inside": r["inside"], "share": share, "need": k, "places": r["places"], **flat("hit", r["hit"]), **flat("hit_root", r["hit_root"]),
                         "miss_in_short_places": r["miss_in_short_places_pct"][0]})
        if inside == 40 and share == .4:
            p20, p40 = pick(c, 20), pick(c, 40)
            edges = np.arange(0, 382, 20); edges[-1] = 381
            cnt = np.histogram(p20[p20 != s], edges)[0]
            i = int(np.flatnonzero((p20 > 360) & (p40 == s))[0])
            shown = {"run": i + 1, "true": int(s[i]) + 1, "picked20": int(p20[i]) + 1, "picked40": int(p40[i]) + 1, "overlap_picked20": int(L[p20[i]]),
                     "corr_true": float(c[i, s[i]]), "corr_picked20": float(c[i, p20[i]])}
            line = c[i, :381].copy()
            sd = c[:, :].std(0)
            out["single_place_sd"] = {"overlap20": float(sd[380]), "overlap30": float(sd[370]), "overlap80_mean": float(sd[:321].mean())}
        del c, w
    H = hits
    out["diff_40_minus_20"] = {k: dif(H[a, b, 40], H[a, b, 20]) for k, a, b in (("inside40", 40, .4), ("inside30", 30, .4), ("inside60", 60, .4), ("whole", None, .4), ("inside40_share05", 40, .5), ("inside40_share06", 40, .6))}
    out["right20_but_wrong40"] = {"inside40": int((H[40, .4, 20] & ~H[40, .4, 40]).sum()), "inside30": int((H[30, .4, 20] & ~H[30, .4, 40]).sum())}
    a, b = out["diff_40_minus_20"]["inside40"][0], -out["diff_40_minus_20"]["inside30"][0]
    out["mix_even_pct"] = a / (a + b) * 100          # 重なり30年の木がこの割合まざると、2つの決め方の当たりが同じになる
    out["whole_80only_minus_20"] = dif(H[None, .4, 80], H[None, .4, 20])
    out["main"] = {"hit20": pct(H[40, .4, 20]), "hit40": pct(H[40, .4, 40]), "diff": out["diff_40_minus_20"]["inside40"]}
    out["example"] = shown
    write_csv(RES / "by_need.csv", rows)
    write_csv(DATA / "miss_positions.csv", [{"first_place": int(e) + 1 if e < 360 else 362, "last_place": int(e2), "misses": int(v)} for e, e2, v in zip(edges, edges[1:], cnt)])
    write_csv(DATA / "example_corr.csv", [{"place": j + 1, "corr": float(v)} for j, v in enumerate(line)])
    del f

    out["remake"] = []
    for sd in REMAKE:
        g = make_field(sd); r = {"seed": sd}
        for inside in (40, 30):
            c, _, s = place(g, inside, .4, 20)
            for k in (20, 40):
                r[f"inside{inside}_need{k}"] = float((pick(c, k) == s).mean() * 100)
        r["diff"] = r["inside40_need40"] - r["inside40_need20"]
        out["remake"].append(r)
        del g, c
    (RES / "a3030_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    G = {(r["inside"], r["share"], r["need"]): r for r in out["by_need"]}
    # ---- 図1：求める重なりと当たる割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for inside, ls, mk, nm in ((60, ":", "^", "本当の重なりが60年"), (40, "-", "o", "本当の重なりが40年（主な場）"), (30, "--", "s", "本当の重なりが30年")):
        q = [G[inside, .4, k] for k in NEEDS]
        ax.plot(NEEDS, [r["hit"][0] for r in q], ls=ls, marker=mk, color=BLUE, mfc=BLUE if inside == 40 else "white", lw=1.8, label=nm)
        for r in q:
            ax.plot([r["need"]] * 2, r["hit"][1:], color=INK, lw=.9)
    ax.text(35.8, 4, "0%（必ず外れる）", fontsize=10)
    for ins, k, dx, dy, ha in ((40, 20, .6, -5, "left"), (40, 40, .6, -1, "left"), (30, 20, -.4, 3.5, "right")):
        ax.text(k + dx, G[ins, .4, k]["hit"][0] + dy, f"{num(G[ins, .4, k]['hit'][0])}%", fontsize=10, ha=ha)
    ax.set_xlim(8, 44); ax.set_ylim(-2, 100); ax.set_yticks(range(0, 101, 20)); ax.set_xticks(NEEDS)
    ax.set_xlabel("位置を選ぶときに求める重なり（年以上）"); ax.set_ylabel("正しい位置を選べた割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("求める重なりを増やすと当たりは上がるが、本当の重なりを超えると0%")
    save(fig, "a3030_hit_by_need.png", SRC + "80年分の木、共有の強さ0.4、10,000本ずつ。細い線は平均の幅")

    # ---- 図2：1回だけの例 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(np.arange(1, 382), line, color=GRAY, lw=1, label="全部の位置の相関")
    ax.axvline(361.5, color=INK, ls=":", lw=1.2)
    ax.plot(shown["true"], shown["corr_true"], "o", color=BLUE, ms=9, label="本当の位置（重なり40年）")
    ax.plot(shown["picked20"], shown["corr_picked20"], "X", color=ORANGE, ms=10, label=f"20年以上で選んだ位置（重なり{shown['overlap_picked20']}年）")
    ax.text(356, -.62, "ここから右の20か所は\n重なりが40年に足りない →", fontsize=9.5, ha="right", va="center")
    ax.set_xlim(0, 390); ax.set_ylim(-.8, 1.0); ax.set_xlabel("木の1番目の輪を置いた位置（基準の1番目の年から数える）"); ax.set_ylabel("重なった年だけの相関")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("端の短い重なりが、本当の位置をわずかに上回った例（1回だけの例）")
    save(fig, "a3030_example.png", SRC + f"10,000回のうち{shown['run']}回目")

    # ---- 図3：外れて選んだ位置 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    v = cnt / cnt.sum() * 100
    ax.bar(np.arange(len(v)), v, color=ORANGE, width=.8, label="外れた木が選んだ位置")
    for i, u in enumerate(v):
        ax.text(i, u + 1, num(u, 1), ha="center", fontsize=9)
    ax.set_xticks(range(len(v))); ax.set_xticklabels([f"{e + 1}〜{e2}" for e, e2 in zip(edges, edges[1:-1])] + ["362〜381"], rotation=60, fontsize=8.5)
    ax.set_ylim(0, 75); ax.set_xlabel("選んだ位置（基準の1番目の年から数える。20か所ずつ）"); ax.set_ylabel("外れた木のうち（%）")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("重なり20年以上で外れた木は、端の短い重なりに集まる")
    save(fig, "a3030_miss_positions.png", SRC + f"外れた{int(cnt.sum()):,}本。本当の位置は361", y=-.17)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
