"""3880：2乗に届かない分を、段の端数と、もっと大きい比で確かめる（レビューで足した確かめ）"""
from a3880_block_side import *

BIG = {20: 160, 30: 320, 40: 560, 60: 1200}     # 1辺÷ずれ：積む段の上限
N = 4000                                        # 大きい比で積む塔の数


def between(level):
    """半分が崩れる段を、前の段との間で補った値（端数つき）"""
    n = int(q_inv(level, .5)); a, b = (level <= n - 1).mean(), (level <= n).mean(); return n - 1 + float((.5 - a) / (b - a))


def main_check():
    h = draws()[1]; p = place_on_last(S * h); out = {"half_level_with_fraction": {}, "big_ratio": {}}
    for c in SIDES: out["half_level_with_fraction"][f"{c}cm"] = between(collapse(p, half=5. * c)[0])
    f = out["half_level_with_fraction"]; out["times_6cm_over_2cm_with_fraction"] = f["6cm"] / f["2cm"]
    for r, top in BIG.items():
        rng = np.random.default_rng([3880, r]); lv = []
        for _ in range(N // 500):
            lv.append(collapse(place_on_last(rng.standard_normal((500, top - 1, 2))), half=r / 2)[0])
        m = median_band(np.concatenate(lv)); assert m[2] <= top
        out["big_ratio"][str(r)] = {"towers": N, "half_level": m, "over_square": [v / r ** 2 for v in m]}
    (RES / "a3880_square_check.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main_check()
