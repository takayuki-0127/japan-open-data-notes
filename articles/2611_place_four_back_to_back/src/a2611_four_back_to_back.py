"""2611 売り場が4つのとき、交互に動かして落ち着く位置では、両端の2つが内側の2つと背中合わせに並び、取り分は4つとも25%になるのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客10,000人。背中合わせ＝250m に2つ・750m に2つ重ねた形（と 249・250・750・751m の並び）の
取り分を数え、そこから交互に動かす（400回まで）。比べに init_positions(4)（125・375・625・875m）からも動かす。
確かめ：等間隔の客（(0.5, 1.5, …, 9,999.5)÷10 m、乱数を使わない）、場の作り直し make_field(seed=2611×100＋k)（k＝1〜5）。
場面のくり返しの乱数は使わない（共通の場の客に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, make_field, shares_line, dynamics, init_positions, field_check, FIELD_EXPECTED, N_CUST, STREET,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2611
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画151の共通の場（架空のまっすぐな通り・客10,000人、乱数 seed 2601）"
B2B = [250.0, 250.0, 750.0, 750.0]
B2B_SPLIT = [249.0, 250.0, 750.0, 751.0]
MOVES = 400
COLS = [BLUE, ORANGE, GREEN, GRAY]


def run(x, init):
    d = dynamics(x, init, moves=MOVES)
    first_move = next((t for t in range(1, d["moves"] + 1) if not np.array_equal(d["pos"][t], d["pos"][t - 1])), None)
    sh = d["share"] * 100
    last100 = sh[-100:] if len(sh) > 100 else sh
    return d, {"init": [float(v) for v in init], "settled": bool(d["settled"]), "moves": int(d["moves"]),
               "final_pos": [float(v) for v in d["pos"][-1]], "final_share_pct": [float(v) for v in sh[-1]],
               "first_move_no": first_move,
               "first_move_pos": None if first_move is None else [float(v) for v in d["pos"][first_move]],
               "last100_min_share_pct": float(last100.min()), "last100_max_share_pct": float(last100.max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    x = F["x"]
    lat = (np.arange(N_CUST) + 0.5) * STREET / N_CUST

    main_s = {"b2b_share_pct": [float(v * 100) for v in shares_line(x, B2B)["share"]],
              "b2b_split_share_pct": [float(v * 100) for v in shares_line(x, B2B_SPLIT)["share"]],
              "lat_b2b_share_pct": [float(v * 100) for v in shares_line(lat, B2B)["share"]],
              "cust_left_of_500_pct": float((x < 500).mean() * 100)}
    dyn = {}
    for tag, xx, init in [("b2b", x, B2B), ("even", x, init_positions(4)), ("lat_b2b", lat, B2B), ("lat_even", lat, init_positions(4))]:
        d, s = run(xx, init)
        dyn[tag] = d
        main_s[f"dyn_{tag}"] = s
    out["main"] = main_s

    remake = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        sh = shares_line(Fk["x"], B2B)["share"] * 100
        _, s = run(Fk["x"], B2B)
        remake.append({"seed": NO * 100 + k, "b2b_share_1": float(sh[0]), "b2b_share_2": float(sh[1]), "b2b_share_3": float(sh[2]),
                       "b2b_share_4": float(sh[3]), "settled": s["settled"], "moves": s["moves"],
                       "first_move_no": s["first_move_no"], "first_move_pos": " ".join(f"{v:.0f}" for v in (s["first_move_pos"] or [])),
                       "final_pos": " ".join(f"{v:.0f}" for v in s["final_pos"])})
    out["remake"] = remake

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for r in rows:
                f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "remake.csv", remake)
    for tag in ("b2b", "even", "lat_even"):
        d = dyn[tag]
        rows = [{"move": t, **{f"pos{i + 1}": float(d["pos"][t][i]) for i in range(4)},
                 **{f"share{i + 1}_pct": float(d["share"][t][i] * 100) for i in range(4)}} for t in range(d["moves"] + 1)]
        wcsv(DATA / f"moves_{tag}.csv", rows)

    # ---- 図1：背中合わせの取り分（置いた客・等間隔の客）。25% からの差で見る ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    sets = [("背中合わせ\n（置いた客）", main_s["b2b_share_pct"], "250・250・750・750m"),
            ("1m ずらした並び\n（置いた客）", main_s["b2b_split_share_pct"], "249・250・750・751m"),
            ("背中合わせ\n（等間隔の客）", main_s["lat_b2b_share_pct"], "250・250・750・750m")]
    w = 0.2
    for j, (lab, v, pos) in enumerate(sets):
        for i in range(4):
            xx = j + (i - 1.5) * w
            dv = v[i] - 25
            ax.bar(xx, dv, w * 0.92, color=COLS[i], label=f"売り場{i + 1}" if j == 0 else None)
            ax.text(xx, dv + (0.03 if dv >= 0 else -0.03), f"{round_half_up(v[i], 2):.2f}%", ha="center",
                    va="bottom" if dv >= 0 else "top", fontsize=7.5)
        ax.text(j, 0.78, pos, ha="center", fontsize=8.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([s[0] for s in sets])
    ax.set_ylim(-0.9, 0.9); ax.set_ylabel("25% からの差（ポイント）")
    ax.set_title("背中合わせの並びの取り分（棒の端の数字は取り分）")
    ax.legend(loc="lower right", ncol=4, fontsize=8.5, frameon=True, framealpha=0.9)
    save(fig, f"a{NO}_b2b_shares.png", SRC + "。等間隔の客は乱数を使わない")

    # ---- 図2：背中合わせから交互に動かしたときの位置 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, tag, tt in [(axes[0], "b2b", "背中合わせから（置いた客）"), (axes[1], "lat_b2b", "背中合わせから（等間隔の客）")]:
        d = dyn[tag]
        t = np.arange(d["moves"] + 1)
        for i in range(4):
            ax.step(t, d["pos"][:, i], where="post", color=COLS[i], lw=1.1, label=f"売り場{i + 1}")
        ax.set_title(tt, fontsize=11.5)
        ax.set_xlabel("動かした回数")
        s = main_s[f"dyn_{tag}"]
        txt = (f"{s['moves']}回で落ち着いた" if s["settled"] else f"{s['moves']}回まで落ち着かない")
        ax.text(0.97, 0.04, txt, transform=ax.transAxes, ha="right", fontsize=9.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRAY, lw=0.6))
    axes[0].set_ylabel("位置（m）"); axes[0].set_ylim(0, 1000)
    axes[1].set_xlim(-0.5, 10)
    axes[0].legend(loc="upper right", fontsize=8.5, ncol=2, frameon=True, framealpha=0.9)
    fig.suptitle("背中合わせから交互に動かすと", y=1.02)
    save(fig, f"a{NO}_moves_from_b2b.png", SRC + "。右は横軸を10回までに広げた")

    # ---- 図3：125・375・625・875m から（置いた客・等間隔の客）の、4つの取り分のいちばん多い・少ない ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, tag, tt in [(axes[0], "even", "125・375・625・875m から（置いた客）"), (axes[1], "lat_even", "125・375・625・875m から（等間隔の客）")]:
        d = dyn[tag]
        t = np.arange(d["moves"] + 1)
        sh = d["share"] * 100
        ax.plot(t, sh.max(axis=1), color=ORANGE, lw=1.2, label="4つのうちいちばん多い取り分")
        ax.plot(t, sh.min(axis=1), color=BLUE, lw=1.2, label="4つのうちいちばん少ない取り分")
        ax.axhline(25, color=INK, lw=0.8, ls=":")
        ax.set_title(tt, fontsize=11.5); ax.set_xlabel("動かした回数")
    axes[0].set_ylabel("取り分（%、各回のあと）"); axes[0].set_ylim(0, 80)
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)
    fig.suptitle("等しい間隔から動かしても、4つとも25% にはならない", y=1.02)
    save(fig, f"a{NO}_shares_from_even.png", SRC + "。点線は25%")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
