"""2609 距離が同じ客を半々に分ける決まりを、先に置いた側へ行く決まりに変えると、あとから置く側のいちばん良い位置と取り分はどれだけ変わるのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客10,000人。売り場を置ける所を50mおき（0, 50, …, 1,000m の21か所）にし、
先に500m（真ん中）に1つ置く。あとから置く側が21か所の各点に置いた取り分を、
距離が同じなら半々の決まり（tie="half"）と、先に置いた側へ行く決まり（tie="first"）で数え、いちばん良い位置と取り分を比べる。
確かめ：先に250m、先の位置21か所全部、置ける所の幅（1m・10m・25m・100m）、場の作り直し make_field(seed=2609×100＋k)（k＝1〜5）。
場面のくり返しの乱数は使わない（共通の場の客に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, response_line, best_response_line, field_check, FIELD_EXPECTED, SPOTS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2609
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画151の共通の場（架空のまっすぐな通り・客10,000人、乱数 seed 2601）"
SP50 = np.arange(0, 1001, 50, dtype=float)
RULES = {"half": "距離が同じなら半々", "first": "先に置いた側へ"}


def reply(x, leader, spots):
    """あとから置く側のいちばん良い位置と取り分（2つの決まり）"""
    out = {}
    for tie in ("half", "first"):
        p, s = best_response_line(x, [leader], spots=spots, tie=tie)
        out[tie] = {"pos": p, "share_pct": s * 100, "leader_share_pct": (1 - s) * 100}
    out["diff_pos_m"] = out["first"]["pos"] - out["half"]["pos"]
    out["diff_share_pt"] = out["first"]["share_pct"] - out["half"]["share_pct"]
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    x = F["x"]
    xs = np.sort(x)

    # ---- 主な比べ：50mおき、先に500m ----
    curve = {tie: response_line(xs, [500.0], SP50, tie) * 100 for tie in ("half", "first")}
    main_s = {"spacing_m": 50, "leader_m": 500.0, **reply(x, 500.0, SP50),
              "share_at_500_half_pct": float(curve["half"][10]), "share_at_500_first_pct": float(curve["first"][10]),
              "share_at_450_pct": float(curve["half"][9]), "share_at_550_pct": float(curve["half"][11]),
              "formula_half_pct": 50.0, "formula_first_pct": 47.5}   # 式（客が一様に連続でいるとき）：重ねて半々50%、450m・550m で47.5%
    out["main"] = main_s

    # ---- 確かめ：先に250m ----
    out["leader_250"] = reply(x, 250.0, SP50)

    # ---- 確かめ：先の位置21か所全部 ----
    by_leader = []
    for L in SP50:
        r = reply(x, float(L), SP50)
        by_leader.append({"leader_m": float(L), "half_pos": r["half"]["pos"], "half_share_pct": r["half"]["share_pct"],
                          "first_pos": r["first"]["pos"], "first_share_pct": r["first"]["share_pct"],
                          "diff_pos_m": r["diff_pos_m"], "diff_share_pt": r["diff_share_pt"]})
    out["by_leader"] = by_leader
    out["leaders_changed"] = [b["leader_m"] for b in by_leader if b["diff_pos_m"] != 0 or abs(b["diff_share_pt"]) > 1e-10]

    # ---- 確かめ：置ける所の幅 ----
    by_sp = []
    for w, L in [(1, 503.0), (1, 500.0), (10, 500.0), (25, 500.0), (50, 500.0), (100, 500.0)]:
        sp = np.arange(0, 1001, w, dtype=float)
        r = reply(x, L, sp)
        by_sp.append({"spacing_m": w, "leader_m": L, "half_pos": r["half"]["pos"], "half_share_pct": r["half"]["share_pct"],
                      "first_pos": r["first"]["pos"], "first_share_pct": r["first"]["share_pct"],
                      "diff_pos_m": r["diff_pos_m"], "diff_share_pt": r["diff_share_pt"],
                      # 式（客が一様に連続でいるとき）：先に置いた側へ行く決まりで、500m の1つ隣（500±w）に置いた取り分
                      "formula_first_pct": (500 - w / 2) / 10 if L == 500.0 else None})
    out["by_spacing"] = by_sp

    # ---- 確かめ：場を作り直す ----
    remake = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        r = reply(Fk["x"], 500.0, SP50)
        remake.append({"seed": NO * 100 + k, "half_pos": r["half"]["pos"], "half_share_pct": r["half"]["share_pct"],
                       "first_pos": r["first"]["pos"], "first_share_pct": r["first"]["share_pct"],
                       "diff_pos_m": r["diff_pos_m"], "diff_share_pt": r["diff_share_pt"]})
    out["remake"] = remake

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for r in rows:
                f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else ("" if r[k] is None else str(r[k])) for k in ks) + "\n")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_leader.csv", by_leader)
    wcsv(RES / "by_spacing.csv", by_sp)
    wcsv(RES / "remake.csv", remake)
    rows = [{"spot_m": float(s), "share_half_pct": float(curve["half"][i]), "share_first_pct": float(curve["first"][i])}
            for i, s in enumerate(SP50)]
    wcsv(DATA / "reply_to_500m_50m.csv", rows)

    # ---- 図1：先に500m、あとから置く側の取り分（21か所） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(SP50, curve["half"], "o-", color=BLUE, label="距離が同じなら半々", ms=5)
    ax.plot(SP50, curve["first"], "s--", color=ORANGE, label="先に置いた側へ", ms=5)
    ax.axvline(500, color=GRAY, lw=0.8, ls=":")
    ax.text(505, 3, "先に置いた売り場（500m）", fontsize=8.5, color=INK)
    for tie, c, dx, dy in [("half", BLUE, 60, 3.5), ("first", ORANGE, 110, 1.5)]:
        p, s = main_s[tie]["pos"], main_s[tie]["share_pct"]
        ax.annotate(f"いちばん良い {p:.0f}m・{s:.2f}%", (p, s), xytext=(p + dx, s + dy), fontsize=9, color=c,
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.8))
    ax.set_xlim(-20, 1020); ax.set_ylim(0, 60)
    ax.set_xlabel("あとから置く位置（m、50mおき）"); ax.set_ylabel("あとから置く側の取り分（%）")
    ax.set_title("先に500m に置かれたとき、あとから置く側の取り分")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    save(fig, f"a{NO}_reply_to_500m.png", SRC + "。置ける所50mおき")

    # ---- 図2：先の位置21か所ごとの、あとから置く側のいちばん良い取り分 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    Ls = [b["leader_m"] for b in by_leader]
    ax.plot(Ls, [b["half_share_pct"] for b in by_leader], "o-", color=BLUE, label="距離が同じなら半々", ms=5)
    ax.plot(Ls, [b["first_share_pct"] for b in by_leader], "s--", color=ORANGE, label="先に置いた側へ", ms=4)
    b5 = by_leader[10]
    ax.annotate(f"変わるのは先が500m のときだけ\n（{b5['half_share_pct']:.2f}% → {b5['first_share_pct']:.2f}%）",
                (500, b5["first_share_pct"]), xytext=(560, 22), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xlim(-20, 1020); ax.set_ylim(0, 105)
    ax.set_xlabel("先に置いた位置（m、50mおき）"); ax.set_ylabel("あとから置く側のいちばん良い取り分（%）")
    ax.set_title("先の位置ごとに見た、2つの決まりの違い")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_by_leader.png", SRC + "。置ける所50mおき")

    # ---- 図3：置ける所の幅と、取り分の差 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    sel = [b for b in by_sp if not (b["spacing_m"] == 1 and b["leader_m"] == 500.0)]
    lab = [f"{b['spacing_m']}mおき\n（先に{b['leader_m']:.0f}m）" for b in sel]
    xx = np.arange(len(sel))
    ax.bar(xx - 0.2, [b["half_share_pct"] for b in sel], 0.38, color=BLUE, label="距離が同じなら半々")
    ax.bar(xx + 0.2, [b["first_share_pct"] for b in sel], 0.38, color=ORANGE, label="先に置いた側へ")
    for i, b in enumerate(sel):
        ax.text(i + 0.2, b["first_share_pct"] + 1, f"{b['first_share_pct']:.2f}%\n({b['first_pos']:.0f}m)", ha="center", fontsize=8)
        ax.text(i - 0.2, b["half_share_pct"] + 1, f"{b['half_share_pct']:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(0, 65); ax.set_ylabel("あとから置く側のいちばん良い取り分（%）")
    ax.set_title("置ける所の幅を変えると、差の大きさが変わる")
    ax.legend(loc="upper right", fontsize=9, frameon=False, ncol=2)
    save(fig, f"a{NO}_by_spacing.png", SRC + "。半々ではどの幅でも先の位置に重ねる")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
