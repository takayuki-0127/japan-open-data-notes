"""3219 絵の0.1%・0.3%・1%・3%しかない目立つ色は、選んだ16色の中に近い色が残る絵が、それぞれ何%あるのか？（色数を減らす絵）

30枚の架空の絵（場の種3213）に、目立つ色を丸い1かたまりで入れ、絵の色から16色を選ぶ。始めの色を10通り変えて、
16色の中に目立つ色からずれ0.15以内の色があるかを数える。場面の種（3219）は、遠い色を始めに取る確かめにだけ使う。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"            # 足す順を決めて、流し直しの値をそろえる
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_hand, dist2, start_order, regroup, picked_colors, hand_colors, paint_near, gap, mean_band, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, FIELD_SEED, COLORS, IMAGES, SIDE, RES, DATA, save, BLUE, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空の絵30枚（乱数の種 3213）"
REMAKE = tuple(range(321301, 321306))       # 種を変えた作り直し5通り
VARY = [("ざらつき0.15", dict(noise=.15)), ("色の幅半分", dict(span=.5)), ("なだらか2割", dict(flat=26)), ("なだらか8割", dict(flat=102))]


def tidy_num(z):
    """書き出す値を四捨五入で小数4桁にする（中の入れ物もたどる）"""
    if isinstance(z, dict):
        return {k: tidy_num(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [tidy_num(v) for v in z]
    if isinstance(z, (bool, np.bool_)):
        return bool(z)
    if isinstance(z, (int, np.integer)):
        return int(z)
    return round_half_up(z, 4) if isinstance(z, (float, np.floating)) else z


def fmt(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def share_band(v):
    """割合（%）の平均と幅。幅は0%と100%で止める"""
    m, lo, hi = mean_band(v)
    return m, max(lo, 0.0), min(hi, 100.0)


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(fmt(x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + "\n")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def picture(ax, img, title):
    ax.imshow(np.clip(img, 0, 1), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(True)


def save_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(tidy_num(out), f, ensure_ascii=False, indent=1)


SHARES = [("0.1%", 16), ("0.3%", 49), ("1%", 164), ("3%", 492)]      # 目立つ色の広さ（マスの数）
LINE = .15                                                          # 近い色が残ったとみなす線（色のずれ）
FAR_TURNS = 4                                                       # 遠い色を始めにする確かめの回数


def mark_plan(img, i, seed):
    """目立つ色（でたらめな1,000色のうち、絵のどのマスからもいちばん遠い色）と、入れる場所の順（でたらめな1点に近い順）、
    絵のいちばん近いマスまでの色のずれ"""
    g = np.random.default_rng([seed, 7, i]); cand = g.random((1000, 3)); y0, x0 = g.random(2) * SIDE; px = img.reshape(-1, 3)
    d = np.min([dist2(px[s::16], cand).min(0) for s in range(16)], 0); j = int(d.argmax()); y, x = np.mgrid[0:SIDE, 0:SIDE] + .5
    return cand[j], np.argsort(((y - y0) ** 2 + (x - x0) ** 2).ravel(), kind="stable"), float(np.sqrt(d[j]))


def far_start(px, k, g):
    """始めの色を1つずつ取る。もう取った色からのずれの2乗に比例して選ばれやすくする"""
    at = [int(g.integers(len(px)))]; d = dist2(px, px[at]).ravel()
    for _ in range(k - 1):
        j = int(np.searchsorted(np.cumsum(d), g.random() * d.sum(), side="right")); at.append(min(j, len(px) - 1)); d = np.minimum(d, dist2(px, px[at[-1:]]).ravel())
    return px[at]


def nearest(pal, col):
    """色の一覧 pal の中で、目立つ色 col にいちばん近い色までのずれ"""
    return float(np.sqrt(((pal - col) ** 2).sum(1).min()))


def run(F, seed, turns, H=None):
    """広さごとに、目立つ色から16色のいちばん近い色までのずれ［広さ×枚×回］。H があれば確かめの2通りも数える"""
    n = len(F); own = np.empty((4, n, turns)); hit = np.zeros((4, n, turns), bool); far = np.empty((4, n, FAR_TURNS)); hand = np.empty((4, n)); away = np.empty(n)
    starts = lambda i: [start_order(SIDE * SIDE, i, seed, t)[:COLORS] for t in range(turns)]
    for i in range(n):
        col, at, away[i] = mark_plan(F[i], i, seed); S = starts(i)
        for a, (_, cells) in enumerate(SHARES):
            px = F[i].reshape(-1, 3).copy(); px[at[:cells]] = col
            for t, s in enumerate(S):
                hit[a, i, t] = (px[s] == col).all(1).any(); own[a, i, t] = nearest(regroup(px, px[s]), col)
            if H is not None:
                for t in range(FAR_TURNS):
                    far[a, i, t] = nearest(regroup(px, far_start(px, COLORS, np.random.default_rng([3219, i, t]))), col)
                hand[a, i] = nearest(H[i, hand_colors(px, H[i])], col)
        if H is not None and i % 5 == 4:
            print(f"{i + 1}枚目まで", flush=True)
    return own, hit, far, hand, away


def kept(d, line=LINE):
    """絵ごとの、近い色が残った割合（%）"""
    return 100 * (d <= line).mean(-1)


def main():
    t0 = time.time(); out = {"field_check": check()}
    F, H = make_field(), make_hand(); own, hit, far, hand, away = run(F, FIELD_SEED, 10, H); rows = []
    out["bright_color_to_nearest_cell"] = {"mean": away.mean(), "min": away.min(), "max": away.max()}; out["shares"] = []
    for a, (nm, cells) in enumerate(SHARES):
        k = kept(own[a]); f = kept(far[a]); h = 100.0 * (hand[a] <= LINE); on = own[a] <= LINE
        out["shares"].append({"share": nm, "cells": cells, "cells_pct": 100 * cells / SIDE ** 2, "kept_pct": share_band(k), "kept_images_by_turn": on.sum(0), "images_always_kept": int(on.all(1).sum()), "images_never_kept": int((~on.any(1)).sum()),
                              "kept_pct_line_0.1": share_band(kept(own[a], .1)), "kept_pct_line_0.2": share_band(kept(own[a], .2)),
                              "far_start_kept_pct": share_band(f), "far_start_minus_main": mean_band(f - k), "hand200_kept_pct": share_band(h), "hand200_images": int((hand[a] <= LINE).sum()),
                              "start_hit_pct": 100 * hit[a].mean(), "start_hit_formula_pct": 100 * (1 - (1 - cells / SIDE ** 2) ** COLORS), "runs_hit": int(hit[a].sum()),
                              "runs_hit_and_kept": int((hit[a] & on).sum()), "kept_pct_when_hit": 100 * on[hit[a]].mean() if hit[a].any() else "なし", "kept_pct_when_not_hit": 100 * on[~hit[a]].mean(),
                              "mean_gap_to_bright": own[a].mean()})
        rows += [(nm, i + 1, t + 1, own[a, i, t], int(on[i, t]), int(hit[a, i, t])) for i in range(IMAGES) for t in range(10)]
    write_csv(DATA / "nearest_by_run.csv", ["share", "image", "turn", "gap_to_nearest_of_16", "kept", "start_had_bright"], rows)
    print("主な値", round(time.time() - t0, 1), flush=True)
    whole = {}
    for nm, fn in (("main", lambda px, i: picked_colors(px, COLORS, i)), ("far_start", lambda px, i: regroup(px, far_start(px, COLORS, np.random.default_rng([3219, i, 0]))))):
        whole[nm] = np.array([gap(F[i], p[paint_near(F[i], p)]).mean() for i in range(IMAGES) for p in [fn(F[i].reshape(-1, 3), i)]])
    out["whole_gap_without_bright"] = {"main": mean_band(whole["main"]), "far_start": mean_band(whole["far_start"]), "difference": mean_band(whole["far_start"] - whole["main"])}
    kinds = [("主な絵（10通り）",) + tuple(z for a in range(4) for z in share_band(kept(own[a])))]
    for nm, kw in VARY:
        o = run(make_field(**kw), FIELD_SEED, 2)[0]; kinds.append((nm,) + tuple(z for a in range(4) for z in share_band(kept(o[a])))); print(nm, round(time.time() - t0, 1), flush=True)
    head = ["name"] + [f"kept_{s}{e}" for s, _ in SHARES for e in ("", "_low", "_high")]; out["kinds"] = [dict(zip(head, k)) for k in kinds]; write_csv(RES / "kinds.csv", head, kinds)
    re = []
    for s in REMAKE:
        o = run(make_field(s), s, 2)[0]; re.append((s,) + tuple(kept(o[a]).mean() for a in range(4))); print(s, round(time.time() - t0, 1), flush=True)
    head = ["seed"] + [f"kept_{s}" for s, _ in SHARES]; out["remake"] = [dict(zip(head, r)) for r in re]; write_csv(RES / "remake.csv", head, re)
    out["main_first_two_turns"] = [kept(own[a][:, :2]).mean() for a in range(4)]
    save_json("a3219_main.json", out); print("計算", round(time.time() - t0, 1), flush=True)

    # ---- 図1：広さごとの、近い色が残る割合 ----
    fig, ax = plt.subplots(figsize=(10, 4.9)); S = out["shares"]
    for j, (key, st, lab) in enumerate((("kept_pct", dict(facecolor=BLUE, edgecolor=BLUE), "絵の色から選ぶ（始めの色はでたらめ）"), ("far_start_kept_pct", dict(facecolor="white", edgecolor=BLUE), "絵の色から選ぶ（始めの色を遠い色から取る）"), ("hand200_kept_pct", dict(facecolor="white", edgecolor=GREEN, hatch="///"), "手持ち200色から選ぶ"))):
        for i, s in enumerate(S):
            z = s[key]; x = i + (j - 1) * .28; ax.bar(x, z[0], .25, lw=1.4, label=lab if i == 0 else None, **st); ax.errorbar(x, z[0], [[z[0] - z[1]], [z[2] - z[0]]], fmt="none", ecolor=INK, lw=1, capsize=3)
            ax.text(x, z[2] + 1.5, fmt(z[0], 1) + "%", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{s['share']}（{s['cells']}マス）" for s in S]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("目立つ色の広さ"); ax.set_ylabel("16色の中に近い色が残る割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3); ax.set_title("目立つ色が広いほど近い色が残りやすいが、0.1%と0.3%の値は確かさの幅が広い")
    save(fig, "a3219_kept_by_share.png", SRC + "。近い色＝色のずれ0.15以内。細い線は絵を単位にした95%の幅", y=-.08)

    # ---- 図2：始めの色10通りの1回ごと ----
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, s in enumerate(S):
        c = np.array(s["kept_images_by_turn"]); seen = {}
        for v in c.tolist():
            seen[v] = seen.get(v, 0) + 1
        for v, n in seen.items():
            ax.plot(i + (np.arange(n) - (n - 1) / 2) * .07, [v] * n, "o", color=BLUE, ms=7, label="始めの色1通りごとの枚数" if i == 0 and v == c.min() else None)
        ax.text(i, c.max() + 1.2, f"{c.min()}〜{c.max()}枚" if c.min() < c.max() else f"どれも{c.min()}枚", fontsize=10, va="bottom", ha="center")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{s['share']}（{s['cells']}マス）" for s in S]); ax.set_xlim(-.5, 3.5); ax.set_ylim(-1, 34); ax.set_xlabel("目立つ色の広さ"); ax.set_ylabel("近い色が残った絵（30枚のうち）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("同じ30枚でも、始めに取る16マスしだいで残る枚数が変わる"); save(fig, "a3219_by_start.png", SRC + "。始めの色を10通り変えて、同じ30枚を選び直した")

    # ---- 図3：絵の作り方 ----
    fig, axs = plt.subplots(1, 4, figsize=(12.4, 4.6), sharey=True, gridspec_kw={"wspace": .1}); y = np.arange(len(kinds))[::-1]
    for a, ax in enumerate(axs):
        z = np.array([k[1 + 3 * a:4 + 3 * a] for k in kinds], float); ax.errorbar(z[:, 0], y, xerr=[z[:, 0] - z[:, 1], z[:, 2] - z[:, 0]], fmt="o", color=BLUE, ecolor=INK, elinewidth=1, capsize=3, label="近い色が残る割合")
        r = [q[1 + a] for q in re]; ax.plot(r, [-1] * len(r), "|", color=BLUE, ms=13, mew=1.6, label="作り直し5通りのそれぞれ"); ax.set_xlim(-4, 104); ax.set_xticks([0, 50, 100]); ax.set_title(SHARES[a][0], fontsize=12); ax.grid(axis="x", color=GRAY, lw=.4, alpha=.6)
    axs[0].set_yticks(list(y) + [-1]); axs[0].set_yticklabels([k[0] for k in kinds] + ["作り直し5通り"]); axs[0].set_ylim(-1.6, len(kinds) - .4); fig.supxlabel("16色の中に近い色が残る割合（%）", fontsize=11, y=-.03)
    axs[1].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(1.05, -.17), ncol=2); fig.suptitle("絵の作り方を変えると、残る割合も動く（上の題は目立つ色の広さ）", y=1.0, fontsize=13)
    save(fig, "a3219_kinds.png", SRC + "。主な絵のほかは始めの色2通り。細い線は95%の幅", y=-.13)

    # ---- 図4：見本 ----
    i = int(np.argmax([(np.diff((own[:, z, 0] <= LINE).astype(int)) >= 0).all() * (2 - abs((own[:, z, 0] <= LINE).sum() - 2)) for z in range(IMAGES)])); col, at, _ = mark_plan(F[i], i, FIELD_SEED)
    fig, axs = plt.subplots(2, 4, figsize=(12.4, 6.7), gridspec_kw={"hspace": .18, "wspace": .06})
    for a, (nm, cells) in enumerate(SHARES):
        px = F[i].reshape(-1, 3).copy(); px[at[:cells]] = col; X = px.reshape(SIDE, SIDE, 3); p = picked_colors(px, COLORS, i); picture(axs[0, a], X, f"元の絵（目立つ色{nm}）"); picture(axs[1, a], p[paint_near(X, p)], "選んだ16色：" + ("近い色が残る" if nearest(p, col) <= LINE else "近い色が残らない"))
    out["sample_image"] = i + 1; save_json("a3219_main.json", out)
    save(fig, "a3219_sample.png", SRC + f"。{i + 1}枚目の絵。目立つ色は丸い1かたまりで入れた", y=.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
