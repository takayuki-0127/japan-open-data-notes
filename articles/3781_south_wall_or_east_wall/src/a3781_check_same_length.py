"""3781 の確かめ：南の塀を東の塀と同じ6mにそろえると、月ごとの向きは変わるか（植木の日当たり）

乱数は使わない。塀だけの庭を、1分刻み・12.5cmおきで数える。
"""
import csv
from common import *

WALLS = {"南の塀8m": wall_box(), "南の塀6m（真ん中）": [1, 7, 0, 0, WALL], "南の塀6m（西に寄せる）": [0, 6, 0, 0, WALL], "東の塀6m": wall_box(side="E")}

if __name__ == "__main__":
    mean = lambda box: sun_hours(np.array(box, float).reshape(1, 1, 5), MONTHS, step=1.0, grid=0.125)[0].mean((1, 2))
    none = mean([0, 0, 0, 0, 0]); cut = {n: none - mean(b) for n, b in WALLS.items()}
    with open(RES / "months_same_length.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["月（15日）"] + [f"{n}の減り（時間）" for n in WALLS])
        for k in range(12):
            w.writerow([k + 1] + [f"{cut[n][k]:.6f}" for n in WALLS]); print(k + 1, [round(float(cut[n][k]), 4) for n in WALLS])
