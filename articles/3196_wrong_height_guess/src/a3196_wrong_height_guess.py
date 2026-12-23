"""3196 読み込み前の高さの見込みが±30%外れると、いちばん低い列へ入れたつもりの列の差は何倍になるのか（段違いに並べる画面）

見込みの高さで列を決め、本当の高さで列の差を測って、見込みどおりのときと比べる。
枚数を変えたときの開き方、見込みの高さで測ったときの差、外れの大きさ、全部が同じ向きに外れる場合を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, by_turn, by_low, stack, gap, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, COLS, SETS, FRAMES_MAX, DATA, RES, BLUE, ORANGE, INK)

NO = 3196
OFF = .3                                               # 見込みの外れ（±30%）
SRC = "出典：作成者が置いた架空の枠の並び（乱数の種 3189、見込みの外れの種 3196）。"
REMAKE = (318901, 318902, 318903, 318904, 318905)      # 場を作り直すときの種


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする。幅は0と100で止める"""
    return [100 * t[0], max(100 * t[1], 0.0), min(100 * t[2], 100.0)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: float(m[0]), name + "_lo": float(m[1]), name + "_hi": float(m[2])}


def times(b, a):
    """平均どうしの比 b÷a と幅（並びを選び直した引き直し）"""
    return boot_band(lambda x, y: x / y, b, a)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else "" if r[k] is None else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def guess(H, e=OFF, seed=NO, coin=False):
    """見込みの高さ＝本当の高さ×（1−e〜1＋e のどれも同じ割合）。1枚ずつ別に外れる。coin なら、ちょうど1−e か1＋e のどちらか"""
    v = np.random.default_rng(seed).random((SETS, FRAMES_MAX))[:, :H.shape[1]]
    return H * (1 + (e * np.where(v < .5, -1, 1) if coin else e * (2 * v - 1)))


def line(H, G, c=COLS):
    """G：見込みの高さ。before＝見込みどおり（本当の高さで決める）、after＝見込みで決めて本当の高さで測る、seen＝見込みで決めて見込みの高さで測る"""
    col = by_low(G, c); a = gap(stack(H, by_low(H, c), c)[1]); s = stack(H, col, c)[1]; g = stack(G, col, c)[1]; b = gap(s); t = gap(stack(H, by_turn(H, c), c)[1])
    return {**flat("gap_before", mean_band(a)), **flat("gap_after", mean_band(b)), **flat("times", times(b, a)), **flat("gap_seen", mean_band(gap(g))), **flat("gap_of_errors", mean_band(gap(s - g))),
            **flat("wider_pct", pct(mean_band(b > a))), **flat("turn_gap", mean_band(t)), **flat("smaller_than_turn_pct", pct(mean_band(b < t))), "p10_before": float(q_inv(a, .1)), "median_before": float(q_inv(a, .5)), "p90_before": float(q_inv(a, .9)),
            "p10_after": float(q_inv(b, .1)), "median_after": float(q_inv(b, .5)), "p90_after": float(q_inv(b, .9))}


def main():
    out = {"field_check": check_field()}; H = make_field(); G = guess(H); out["main"] = line(H, G)
    out["main"]["guess_ratio_min_max"] = [float((G / H).min()), float((G / H).max())]
    # ---- 枚数ごと ----
    L = make_field(frames=200); LG = guess(L); count = [{"frames": n, **line(L[:, :n], LG[:, :n])} for n in (10, 30, 60, 100, 200)]
    # ---- 外れの大きさ・外れ方 ----
    size = [{"off_pct": int(round(100 * e)), **line(H, guess(H, e))} for e in (.05, .1, .2, .3, .5)]
    way = [{"way": n, **line(H, g), "same_columns": bool((by_low(g) == by_low(H)).all())} for n, g in (("全部がちょうど+30%", H * 13), ("全部がちょうど−30%", H * 7), ("1枚ずつ別に±30%の間", G), ("1枚ずつ+30%か−30%", guess(H, coin=True)), ("全部を250と見込む", H * 0 + 250))]
    out["same_way_check"] = "全部が同じ割合で外れる場合は、見込みを10倍した整数（本当の高さの13倍・7倍）で決めた。端数の丸めで同じ高さの列の順が変わらないようにするため"
    for r in way[:2]:                                  # 10倍した整数で決めたので、見込みの高さで測った差は10で割って戻す
        for k in ("gap_seen", "gap_seen_lo", "gap_seen_hi"): r[k] /= 10
        for k in ("gap_of_errors", "gap_of_errors_lo", "gap_of_errors_hi"): r[k] = None
    # ---- 列の数・低い枠 ----
    B = make_field(bend=2.0); rob = [{"setting": "主な場（3列・100枚・±30%）", **line(H, G)}] + [{"setting": f"{c}列", **line(H, G, c)} for c in (2, 4, 6)] + [{"setting": "低い枠が多い", **line(B, guess(B))}]
    remake = [{"seed": s, "guess_seed": NO * 100 + i, **line(F, guess(F, seed=NO * 100 + i))} for i, s in enumerate(REMAKE, 1) for F in (make_field(s),)]
    out.update(by_frames=count, by_size=size, by_way=way, robust=rob, remake=remake); dump(out, "a3196_main.json")
    for n, v in (("by_frames", count), ("by_size", size), ("by_way", way), ("robust", rob), ("remake", remake)): write_csv(RES / f"{n}.csv", v)
    a, b = gap(stack(H, by_low(H))[1]), gap(stack(H, by_low(G))[1])
    write_csv(DATA / "sets_gap.csv", [{"set": i + 1, "gap_before": int(a[i]), "gap_after": int(b[i])} for i in range(SETS)])

    # ---- 図1：枚数ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), gridspec_kw={"width_ratios": [1.35, 1]}); ax = axes[0]; t = np.arange(len(count))
    for s, k, f, n in ((-.2, "gap_before", "white", "見込みどおり"), (.2, "gap_after", BLUE, "見込みが±30%の間で外れる")):
        ax.bar(t + s, [r[k] for r in count], width=.36, color=f, edgecolor=BLUE, lw=1.5, yerr=err(count, k), ecolor=INK, error_kw={"elinewidth": 1}, label=n)
        for i, r in enumerate(count): ax.text(i + s, r[k + "_hi"] + 10, show(r[k], 0), ha="center", fontsize=9)
    ax.set_ylim(0, 790); ax.set_ylabel("列の差の平均（本当の高さで測る）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("列の差", fontsize=11.5)
    ax = axes[1]; ax.plot(t, [r["times"] for r in count], "o-", color=BLUE, lw=2, ms=6, label="見込みどおりのときの何倍か"); ax.axhline(1, color=INK, ls=":", lw=1.4)
    for i, r in enumerate(count): ax.text(i - (.08 if i else -.1), r["times"] + .13, show(r["times"], 2), ha="right" if i else "center", fontsize=9.5)
    ax.text(4.35, .82, "1倍（見込みどおり）", ha="right", fontsize=9.5); ax.set_ylim(0, 3.9); ax.set_xlim(-.4, 4.4); ax.set_ylabel("倍"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("何倍か", fontsize=11.5)
    for ax in axes: ax.set_xticks(t); ax.set_xticklabels([f"{r['frames']}枚" for r in count]); ax.set_xlabel("1つの並びの枚数")
    fig.suptitle("見込みが外れると、枚数が増えるほど列の差が開く", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3196_by_frames.png", SRC + "いちばん低い列へ入れる決まり、3列。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図2：外れ方ごと ----
    fig, ax = plt.subplots(figsize=(9.6, 4.5)); q = [{"way": "見込みどおり", **{k: out["main"]["gap_before" + k] for k in ("", "_lo", "_hi")}}] + [{"way": r["way"], **{k: r["gap_after" + k] for k in ("", "_lo", "_hi")}, "times": r["times"]} for r in way]; q = q[::-1]
    for i, r in enumerate(q):
        first = "times" not in r; ax.barh(i, r[""], height=.6, color="white" if first else BLUE, edgecolor=BLUE, lw=1.5, xerr=[[r[""] - r["_lo"]], [r["_hi"] - r[""]]], ecolor=INK, error_kw={"elinewidth": 1})
        ax.text(r["_hi"] + 10, i, show(r[""]) + ("" if first else f"（{show(r['times'], 2)}倍）"), va="center", fontsize=10)
    ax.axvline(out["main"]["gap_before"], color=INK, ls=":", lw=1.4); ax.set_yticks(range(len(q))); ax.set_yticklabels([r["way"] for r in q]); ax.set_xlim(0, 1080); ax.set_xlabel("列の差の平均（本当の高さで測る）")
    ax.bar(0, 0, color="white", edgecolor=BLUE, lw=1.5, label="見込みどおり"); ax.bar(0, 0, color=BLUE, label="見込みで列を決める"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("全部が同じ割合で外れても、列の差は変わらない", fontsize=12.5)
    save(fig, "a3196_by_way.png", SRC + "いちばん低い列へ入れる決まり、3列・100枚。点線は見込みどおりのときの値")

    # ---- 図3：見込みの高さで測った差と、本当の高さで測った差 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.5)); x = [r["frames"] for r in count]
    for k, st, mk, fc, n in (("gap_after", "-", "o", BLUE, "本当の高さで測った列の差"), ("gap_seen", "--", "s", "white", "見込みの高さで測った列の差")):
        ax.plot(x, [r[k] for r in count], st, marker=mk, color=BLUE, mfc=fc, mec=BLUE, lw=2, ms=7, label=n)
        for r in count: ax.text(r["frames"] + 1.5, r[k] + (18 if k == "gap_after" else -38), show(r[k], 0), fontsize=9.5, ha="right" if k == "gap_after" and r["frames"] > 10 else "center")
    ax.set_xlim(0, 212); ax.set_ylim(0, 760); ax.set_xticks(x); ax.set_xlabel("1つの並びの枚数"); ax.set_ylabel("列の差の平均"); ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("見込みの高さで測ると、列の差が開いたことは見えない", fontsize=12.5)
    save(fig, "a3196_seen_by_guess.png", SRC + "見込みの高さで列を決める（±30%の間で1枚ずつ外れる）。3列")


if __name__ == "__main__":
    main()
