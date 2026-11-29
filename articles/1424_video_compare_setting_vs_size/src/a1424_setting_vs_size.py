"""1424 2つの圧縮のやり方を、同じ「画質の設定の数字」で比べるのと、同じ大きさにそろえて比べるのとで、
どちらが良いかの答えは入れかわるのか？（架空のデータ）

作成者が置いた2つの圧縮のやり方（どちらも作成者が書いた簡単な模型）：
  やり方A：前のコマの中で似た所を、1画素ずつ、上下左右12画素まで探す。刻み＝0.5×2^((100−設定)/10)
  やり方B：半画素の位置まで、上下左右4画素まで探す。刻み＝0.5×2^((100−設定)/10−o/2)（基本 o=2：同じ設定の数字でAより刻みが半分）
架空の動画4種類（止まった場面・ゆっくり流れる・手持ちの揺れ・速く流れる）各2本を、刻みを細かく変えて両方で縮め、
①同じ設定の数字での大きさと元との画素の差、②同じ大きさにそろえたときの画素の差、を比べる。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1424_codec import Scene, encode

SEED = 1424
SRC = "架空の動画と作成者が置いた2つの簡単な圧縮の模型（作成者が式と乱数で作成、seed 1424）"
T, H, W = 12, 64, 64
KS = list(range(0, 17))                 # 刻み＝0.5×2^(k/2)
QS = [100 - 5 * k for k in range(2, 15)]  # 画質の設定 90〜30（やり方Aでは k=(100−設定)/5）
OFFSETS = [-2, -1, 0, 1, 2]             # やり方Bの設定の数字のずれ（o）
BASE_O = 2
KINDS = ["止まった場面", "ゆっくり流れる", "手持ちの揺れ", "速く流れる"]
N_SCENE = 2
METHODS = {"A": {"R": 12, "halfpel": False}, "B": {"R": 4, "halfpel": True}}


def r(x, d=4):
    return round(float(x), d)


def step_of(k):
    return 0.5 * 2 ** (k / 2)


def make_video(kind, seed):
    rng = np.random.default_rng(seed)
    sc = Scene(rng, detail=1.0)
    th = rng.uniform(0, 2 * np.pi)
    pan = {"止まった場面": 0.0, "ゆっくり流れる": 1.5, "手持ちの揺れ": 0.0, "速く流れる": 8.0}[kind]
    vx, vy = pan * np.cos(th), pan * np.sin(th)
    sc.add_disc(rng.uniform(20, 44), rng.uniform(20, 44), vx + 0.3, vy + 0.2, rng.uniform(6, 9), rng.uniform(200, 240))
    p = np.zeros((T, 2))
    if kind == "手持ちの揺れ":  # 1422 と同じ形の揺れ（標準偏差1画素、前のコマの0.8倍が残る）
        p[0] = rng.normal(0, 1.0, 2)
        e = rng.normal(0, 1.0 * np.sqrt(1 - 0.8 ** 2), (T, 2))
        for t in range(1, T):
            p[t] = 0.8 * p[t - 1] + e[t]
    fr = []
    for t in range(T):
        img = sc.render(t, vx * t + p[t, 0], vy * t + p[t, 1], H, W) + rng.normal(0, 1.0, (H, W))
        fr.append(np.clip(np.round(img), 0, 255))
    return np.array(fr)


def at_size(curve, logsize):
    """curve：刻みごとの (log大きさ, 画素の差)。その大きさでの画素の差を、近い2点のあいだを直線で読む（範囲外は None）"""
    c = curve.sort_values("logb")
    if logsize < c.logb.min() or logsize > c.logb.max():
        return None
    return float(np.interp(logsize, c.logb, c.rms))


def size_at_rms(curve, rms):
    c = curve.sort_values("rms")
    if rms < c.rms.min() or rms > c.rms.max():
        return None
    return float(np.exp(np.interp(rms, c.rms, c.logb)))


def main():
    t0 = time.time()
    rows = []
    for kind in KINDS:
        for i in range(N_SCENE):
            fr = make_video(kind, SEED * 100 + KINDS.index(kind) * 10 + i)
            for m, cfg in METHODS.items():
                for k in KS:
                    o = encode(fr, step_of(k), R=cfg["R"], halfpel=cfg["halfpel"])
                    rows.append({"kind": kind, "scene": i + 1, "method": m, "k": k, "step": step_of(k),
                                 "bytes": o["bytes"], "rms": o["rms"]})
    df = pd.DataFrame(rows)
    df["logb"] = np.log(df.bytes)
    df.drop(columns="logb").to_csv(DATA / "curves.csv", index=False, float_format="%.4f")

    # ---------- 比べる ----------
    comp = []
    for o_ in OFFSETS:
        for kind in KINDS:
            for i in range(1, N_SCENE + 1):
                cur = df[(df.kind == kind) & (df.scene == i)]
                A, Bc = cur[cur.method == "A"].set_index("k"), cur[cur.method == "B"].set_index("k")
                for q in QS:
                    kA = (100 - q) // 5
                    kB = kA - o_
                    a, b = A.loc[kA], Bc.loc[kB]
                    rb_same_size = at_size(Bc.reset_index(), a.logb)
                    sb_same_rms = size_at_rms(Bc.reset_index(), a.rms)
                    comp.append({"offset": o_, "kind": kind, "scene": i, "q": q, "bytes_A": a.bytes, "bytes_B": b.bytes,
                                 "rms_A": a.rms, "rms_B": b.rms, "rms_B_at_A_size": rb_same_size,
                                 "bytes_B_at_A_rms": sb_same_rms})
    comp = pd.DataFrame(comp)
    comp["same_q_B_better_quality"] = comp.rms_B < comp.rms_A
    comp["same_q_B_smaller"] = comp.bytes_B < comp.bytes_A
    comp["same_size_B_better"] = comp.rms_B_at_A_size < comp.rms_A
    comp["same_rms_B_smaller"] = comp.bytes_B_at_A_rms < comp.bytes_A
    valid = comp.rms_B_at_A_size.notna()
    comp["flip_quality"] = np.where(valid, comp.same_q_B_better_quality != comp.same_size_B_better, np.nan)
    validr = comp.bytes_B_at_A_rms.notna()
    comp["flip_size"] = np.where(validr, comp.same_q_B_smaller != comp.same_rms_B_smaller, np.nan)
    comp.round(4).to_csv(RES / "comparisons.csv", index=False)

    base = comp[comp.offset == BASE_O]
    by_kind = []
    for kind in KINDS:
        s = base[base.kind == kind]
        v = s[s.rms_B_at_A_size.notna()]
        vr = s[s.bytes_B_at_A_rms.notna()]
        by_kind.append({"kind": kind, "n": len(s), "n_same_size": len(v),
                        "same_q_size_ratio_B_A": np.exp(np.mean(np.log(s.bytes_B / s.bytes_A))),
                        "same_q_rms_A": s.rms_A.mean(), "same_q_rms_B": s.rms_B.mean(),
                        "same_q_B_better_quality_share": s.same_q_B_better_quality.mean(),
                        "same_size_rms_A": v.rms_A.mean(), "same_size_rms_B": v.rms_B_at_A_size.mean(),
                        "same_size_B_better_share": v.same_size_B_better.mean(),
                        "same_rms_size_ratio_B_A": np.exp(np.mean(np.log(vr.bytes_B_at_A_rms / vr.bytes_A))),
                        "flip_quality_share": v.flip_quality.mean()})
    by_kind = pd.DataFrame(by_kind)
    by_kind.round(4).to_csv(RES / "by_kind_base.csv", index=False)

    by_off = []
    for o_ in OFFSETS:
        s = comp[comp.offset == o_]
        v = s[s.rms_B_at_A_size.notna()]
        row = {"offset": o_, "q_shift_equiv": 5 * o_, "n_valid": len(v),
               "same_q_B_better_quality_share": s.same_q_B_better_quality.mean(),
               "same_q_B_smaller_share": s.same_q_B_smaller.mean(),
               "same_size_B_better_share": v.same_size_B_better.mean(),
               "flip_quality_share": v.flip_quality.mean()}
        for kind in KINDS:
            vk = v[v.kind == kind]
            row[f"flip_{kind}"] = vk.flip_quality.mean()
            row[f"sameq_Bbetter_{kind}"] = s[s.kind == kind].same_q_B_better_quality.mean()
        by_off.append(row)
    by_off = pd.DataFrame(by_off)
    by_off.round(4).to_csv(RES / "by_offset.csv", index=False)

    vb = base[base.rms_B_at_A_size.notna()]
    main_json = {
        "settings": {"frames": T, "size": [H, W], "methods": METHODS, "qs": QS, "offsets": OFFSETS, "base_offset": BASE_O,
                     "kinds": KINDS, "scenes": N_SCENE, "steps": [r(step_of(k), 4) for k in KS]},
        "base": {"n": int(len(base)), "n_same_size_valid": int(len(vb)),
                 "same_q_B_better_quality_share": r(base.same_q_B_better_quality.mean()),
                 "same_q_B_smaller_share": r(base.same_q_B_smaller.mean()),
                 "same_size_B_better_share": r(vb.same_size_B_better.mean()),
                 "flip_quality_share": r(vb.flip_quality.mean()),
                 "same_q_size_ratio_B_A_all": r(np.exp(np.mean(np.log(base.bytes_B / base.bytes_A))))},
        "by_kind": {x.kind: {k: (r(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in x._asdict().items() if k not in ("Index", "kind")}
                    for x in by_kind.itertuples()},
        "by_offset": {str(x.offset): {"same_q_B_better_quality_share": r(x.same_q_B_better_quality_share),
                                      "same_q_B_smaller_share": r(x.same_q_B_smaller_share),
                                      "same_size_B_better_share": r(x.same_size_B_better_share),
                                      "flip_quality_share": r(x.flip_quality_share),
                                      "flip_by_kind": {k: r(getattr(x, f"flip_{k}")) for k in KINDS}}
                      for x in by_off.itertuples()},
        "example_q50_scene1": {k: {c: r(base[(base.kind == k) & (base.scene == 1) & (base.q == 50)][c].iloc[0])
                                   for c in ["bytes_A", "bytes_B", "rms_A", "rms_B", "rms_B_at_A_size"]} for k in KINDS},
        "same_size_answer_by_kind_all_offsets": {k: r(comp[(comp.kind == k) & comp.rms_B_at_A_size.notna()].same_size_B_better.mean())
                                                 for k in KINDS},
    }
    with open(RES / "a1424_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # ---------- 図1：大きさと画素の差の曲線（種類ごと、1本目） ----------
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=False)
    for ax, kind in zip(axes, KINDS):
        cur = df[(df.kind == kind) & (df.scene == 1)]
        for m, col in [("A", BLUE), ("B", ORANGE)]:
            c = cur[cur.method == m].sort_values("k")
            ax.plot(c.bytes / 1000, c.rms, color=col, lw=1.4, label=f"やり方{m}")
        # 設定50の点
        kA = (100 - 50) // 5
        a = cur[(cur.method == "A") & (cur.k == kA)].iloc[0]
        b = cur[(cur.method == "B") & (cur.k == kA - BASE_O)].iloc[0]
        ax.scatter([a.bytes / 1000], [a.rms], color=BLUE, s=40, zorder=3)
        ax.scatter([b.bytes / 1000], [b.rms], color=ORANGE, s=40, zorder=3, marker="s")
        # ラベルは、もう一方の線から離れる側に置く（線との重なりを避ける）
        for pt, m, col in [(a, "B", BLUE), (b, "A", ORANGE)]:
            o = cur[cur.method == m].sort_values("bytes")
            other = np.interp(np.log(pt.bytes), np.log(o.bytes.values), o.rms.values)
            above = pt.rms >= other
            ax.annotate("設定50", (pt.bytes / 1000, pt.rms), xytext=(6, 4) if above else (-6, -6),
                        textcoords="offset points", fontsize=8, color=col,
                        ha="left" if above else "right", va="bottom" if above else "top")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(plt.FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_title(kind, fontsize=11)
        ax.set_xlabel("大きさ（千バイト、対数の目盛り）")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("元との画素の差（小さいほど元に近い）")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("刻みを変えたときの大きさと画素の差（1本目）。同じ大きさなら、下にある線のやり方が元に近い", fontsize=11, y=1.02)
    save(fig, "a1424_curves.png", SRC, y=-0.06)

    # ---------- 図2：種類ごとの答え（基本の o） ----------
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    x = np.arange(len(KINDS))
    w = 0.36
    v1 = by_kind.same_q_B_better_quality_share * 100
    v2 = by_kind.same_size_B_better_share * 100
    ax.bar(x - w / 2, v1, w, color=LIGHT, label="同じ設定の数字で比べる")
    ax.bar(x + w / 2, v2, w, color=ORANGE, label="同じ大きさにそろえて比べる")
    for xi, a_, b_ in zip(x, v1, v2):
        ax.text(xi - w / 2, a_ + 1.5, f"{round(a_, 2):g}%", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, b_ + 1.5, f"{round(b_, 2):g}%", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(KINDS)
    ax.set_ylim(0, 115)
    ax.set_ylabel("やり方Bのほうが元に近かった割合（%）")
    ax.set_title(f"比べ方で答えが変わるか（設定90〜30の{len(QS)}段×各{N_SCENE}本、Bの設定のずれ o={BASE_O}）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
    save(fig, "a1424_answer_by_kind.png", SRC)

    # ---------- 図3：設定の数字のずれごと ----------
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.plot(by_off.offset, by_off.same_q_B_better_quality_share * 100, marker="o", color=LIGHT, lw=2,
            label="同じ設定の数字で比べて、Bのほうが元に近かった割合")
    ax.plot(by_off.offset, by_off.same_size_B_better_share * 100, marker="s", color=ORANGE,
            label="同じ大きさで比べて、Bのほうが元に近かった割合")
    ax.plot(by_off.offset, by_off.flip_quality_share * 100, marker="^", color=INK, ls="--",
            label="2つの比べ方で答えが入れかわった割合")
    ax.set_xticks(OFFSETS)
    ax.set_xticklabels([f"o={o}\n（Bの刻み×{2 ** (-o / 2):.2f}）" for o in OFFSETS], fontsize=9)
    ax.set_xlabel("やり方Bの設定の数字のずれ（同じ数字でのAの刻みとの比）")
    ax.set_ylabel("割合（%）")
    ax.set_ylim(0, 105)
    ax.set_title("設定の数字の付け方だけを変えると（4種類×2本×13段）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1)
    save(fig, "a1424_by_offset.png", SRC, y=-0.34)
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
