"""2388 前の位置から今の位置までの線で確かめると止まった壁の見逃しは0になるのに、2つとも動く物どうしでは何%の見逃しが残るのか？（当たり判定）

共通の場の帯の壁ではなく、弾と動く的（敵）の2つの丸を置く（場面の種2388、20万組）。
引く順番（np.random.default_rng(2388)、どれも20万個）：弾の大きさ 一様(2,20)、的の大きさ 一様(2,20)、弾の速さ 一様(50,3000)、
的の速さ 一様(50,3000)、a 一様(−1,1)、位相 ph 一様[0,1)。
弾は y＝0 の上を＋x へ、的は x＝0 の上を＋y へ動く。R＝(大きさの和)/2。弾の中心が (0,0) を通る時刻 T0＝1＋ph/hz、
的が通る時刻 T1＝T0＋a×R·√(v²＋u²)/(v·u)（いちばん近づいたとき中心の距離が R 以下＝全部が本当は当たる組）。
刻み k（時刻 k/hz、k＝1〜）ごとに、①弾の線（前の刻み→今）と的の今の位置の距離≤R、②的の線と弾の今の位置の距離≤R の
どちらかなら当たりと分かる（line）。比べに end（今の位置どうしの距離≤R）と、2つの相対の動きの線（的から見た弾の線と的の中心の距離≤R）。
止まった壁は共通の場（場の種2385）の line。
確かめ：1秒に30・120回、的の速さを弾の0.1倍・1倍に固定、的を止める（的の中心を (0, a×R) に置く）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, seg_point_dist, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2388
N = 200_000
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の面、弾と動く的20万組（乱数 seed 2388）"


def draw(seed=NO, n=N):
    rng = np.random.default_rng(seed)
    s1 = rng.uniform(2, 20, n); s2 = rng.uniform(2, 20, n)
    v = rng.uniform(50, 3000, n); u = rng.uniform(50, 3000, n)
    a = rng.uniform(-1, 1, n); ph = rng.random(n)
    return dict(s1=s1, s2=s2, v=v, u=u, a=a, ph=ph)


def pair(P, hz=60, u_mode="field"):
    """u_mode：field（場のまま）、x0.1・x1（弾の速さの0.1倍・1倍に固定）、stop（的を止める）。
    返り値：見逃し（line・end・相対の線）の bool 配列と、使った u・R"""
    v, a, ph = P["v"], P["a"], P["ph"]
    R = (P["s1"] + P["s2"]) / 2
    u = {"field": P["u"], "x0.1": 0.1 * v, "x1": 1.0 * v, "stop": np.zeros_like(v)}[u_mode]
    T0 = 1.0 + ph / hz
    if u_mode == "stop":
        T1 = None; yc = a * R                       # 的の中心は (0, a·R) に止まる
    else:
        dmax = R * np.sqrt(v * v + u * u) / (v * u)
        T1 = T0 + a * dmax
    dt = 1.0 / hz
    # 弾の中心は |t−T0| が R/v（最大 20/50＝0.4秒）より離れた時刻には (0,0) から R より遠く、どの確かめでも当たりにならない。
    # そこで刻みは T0 の前後0.5秒の範囲だけ回す（k＝1 から T0+2秒まで回した値と同じになることを確かめた）
    k_lo = max(1, int(np.floor((T0.min() - 0.5) * hz)))
    k_hi = int(np.ceil((T0.max() + 0.5) * hz))
    f_line = np.zeros(v.size, bool); f_end = np.zeros(v.size, bool); f_rel = np.zeros(v.size, bool)
    zero = np.zeros(v.size)
    for k in range(k_lo, k_hi + 1):
        t = k * dt; tp = (k - 1) * dt
        bx, bpx = v * (t - T0), v * (tp - T0)                     # 弾：y=0 の上を +x へ
        if T1 is None:
            ty = tpy = yc
        else:
            ty, tpy = u * (t - T1), u * (tp - T1)                 # 的：x=0 の上を +y へ
        f_end |= np.hypot(bx, ty) <= R
        d1 = seg_point_dist(bpx, zero, bx, zero, zero, ty)        # 弾の線 と 的の今の位置
        d2 = seg_point_dist(zero, tpy, zero, ty, bx, zero)        # 的の線 と 弾の今の位置
        f_line |= (d1 <= R) | (d2 <= R)
        d3 = seg_point_dist(bpx, -tpy, bx, -ty, zero, zero)       # 的から見た弾の線（相対の動き）と 的の中心
        f_rel |= d3 <= R
    return ~f_line, ~f_end, ~f_rel, u, R


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 止まった壁（共通の場、60回）の line と end ----
    F = make_field()
    ticks, per = tick_times(60)
    t_in, t_out, _ = slab_interval(F, per)
    f_line, _ = detect(t_in, t_out, ticks, "line")
    f_end, _ = detect(t_in, t_out, ticks, "end")
    wall = {"miss_pct_line": 100.0 * float((~f_line).mean()), "miss_pct_end": 100.0 * float((~f_end).mean())}
    del F, t_in, t_out, f_line, f_end
    print("wall", round(time.time() - t0, 1))

    # ---- 主な問い：2つとも動く（60回） ----
    P = draw()
    ml, me, mr, u, R = pair(P)
    out["main"] = {"n_pairs": N, "hz": 60,
                   "miss_pct_line_pair": 100.0 * ml.mean(), "miss_pct_end_pair": 100.0 * me.mean(),
                   "miss_pct_relative_line_pair": 100.0 * mr.mean(),
                   "miss_pct_line_static_wall": wall["miss_pct_line"], "miss_pct_end_static_wall": wall["miss_pct_end"],
                   "line_miss_but_end_found": int((ml & ~me).sum()),
                   "line_miss_n": int(ml.sum()), "end_miss_n": int(me.sum())}
    # 小さいほうの1刻みの動き÷R で分ける
    kq = np.minimum(P["v"], u) / 60 / R
    bins = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, np.inf)]
    by_move = []
    for lo, hi in bins:
        k = (kq >= lo) & (kq < hi)
        by_move.append({"min_move_over_R_lo": float(lo), "min_move_over_R_hi": "以上" if np.isinf(hi) else float(hi),
                        "n": int(k.sum()), "share_pct": 100.0 * float(k.mean()),
                        "miss_pct_line": 100.0 * float(ml[k].mean()), "miss_pct_end": 100.0 * float(me[k].mean())})
    out["by_min_move"] = by_move
    del ml, me, mr
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    variants = []
    for name, kw in [("共通の置き方（60回、的の速さは場のまま）", dict()),
                     ("1秒に30回", dict(hz=30)), ("1秒に120回", dict(hz=120)),
                     ("的の速さ＝弾の0.1倍", dict(u_mode="x0.1")), ("的の速さ＝弾の1倍", dict(u_mode="x1")),
                     ("的を止める", dict(u_mode="stop"))]:
        if not kw:
            r = {"variant": name, "hz": 60, "miss_pct_line": out["main"]["miss_pct_line_pair"],
                 "miss_pct_end": out["main"]["miss_pct_end_pair"],
                 "miss_pct_relative_line": out["main"]["miss_pct_relative_line_pair"]}
        else:
            a1, a2, a3, _, _ = pair(P, **kw)
            r = {"variant": name, "hz": kw.get("hz", 60), "miss_pct_line": 100.0 * a1.mean(),
                 "miss_pct_end": 100.0 * a2.mean(), "miss_pct_relative_line": 100.0 * a3.mean()}
            del a1, a2, a3
        variants.append(r)
        print(name, round(time.time() - t0, 1))
    variants.append({"variant": "止まった壁（共通の場、200万個）", "hz": 60, "miss_pct_line": wall["miss_pct_line"],
                     "miss_pct_end": wall["miss_pct_end"], "miss_pct_relative_line": wall["miss_pct_line"]})
    out["variants"] = variants

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", variants)
    wcsv(DATA / "miss_by_min_move.csv", by_move)

    # ---- 図1：確かめ方ごとの見逃し ----
    m = out["main"]
    labs = ["止まった壁\n線で確かめる", "2つとも動く\n終わりの位置だけ", "2つとも動く\n線で確かめる", "2つとも動く\n相対の動きの線"]
    vals = [m["miss_pct_line_static_wall"], m["miss_pct_end_pair"], m["miss_pct_line_pair"], m["miss_pct_relative_line_pair"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(4)
    ax.bar(x, vals, 0.58, color=[GREEN, GRAY, BLUE, GREEN])
    for xi, vi in zip(x, vals):
        ax.text(xi, vi + 1, f"{vi:.3f}%", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, 60); ax.set_ylabel("見逃しの割合（%）")
    ax.set_title("線で確かめても、2つとも動くと2割を見逃す（1秒に60回）")
    save(fig, f"a{NO}_miss_by_method.png", SRC + "。止まった壁は共通の場（200万個、seed 2385）")

    # ---- 図2：小さいほうの1刻みの動き÷R ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(by_move)); w = 0.38
    ax.bar(x - w / 2, [r["miss_pct_end"] for r in by_move], w, color=GRAY, label="終わりの位置だけ")
    ax.bar(x + w / 2, [r["miss_pct_line"] for r in by_move], w, color=BLUE, label="線で確かめる")
    for xi, r in zip(x, by_move):
        ax.text(xi + w / 2, r["miss_pct_line"] + 1, f"{r['miss_pct_line']:.1f}", ha="center", va="bottom", fontsize=8.5, color=BLUE)
    tl = [f"{r['min_move_over_R_lo']:.0f}〜{r['min_move_over_R_hi']:.0f}" if not isinstance(r["min_move_over_R_hi"], str)
          else f"{r['min_move_over_R_lo']:.0f}以上" for r in by_move]
    tl = [f"{t}\n（{r['share_pct']:.1f}%）" if r["share_pct"] >= 0.1 else f"{t}\n（{r['share_pct']:.3f}%）"
          for t, r in zip(tl, by_move)]
    ax.set_xticks(x); ax.set_xticklabels(tl, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_xlabel("遅いほうの物が1刻みに動く距離÷R（R＝大きさの和÷2）。かっこは組の割合")
    ax.set_ylabel("見逃しの割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("遅いほうも1刻みに R より大きく動く組ほど、線でも見逃す")
    save(fig, f"a{NO}_miss_by_min_move.png", SRC + "。1秒に60回", y=-0.05)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    yy = np.arange(len(variants))[::-1]; h = 0.27
    ax.barh(yy + h, [r["miss_pct_end"] for r in variants], h, color=GRAY, label="終わりの位置だけ")
    ax.barh(yy, [r["miss_pct_line"] for r in variants], h, color=BLUE, label="線で確かめる")
    ax.barh(yy - h, [r["miss_pct_relative_line"] for r in variants], h, color=GREEN, label="相対の動きの線")
    for y_, r in zip(yy, variants):
        ax.text(r["miss_pct_line"] + 0.8, y_, f"{r['miss_pct_line']:.2f}", va="center", fontsize=8.5, color=BLUE)
        ax.text(r["miss_pct_relative_line"] + 0.8, y_ - h, f"{r['miss_pct_relative_line']:.2f}", va="center", fontsize=8, color=GREEN)
    ax.set_yticks(yy); ax.set_yticklabels([r["variant"] for r in variants], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("見逃しの割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_title("的を止めるか相対の動きで見ると、見逃しは0に戻る", pad=26)
    save(fig, f"a{NO}_variants.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
