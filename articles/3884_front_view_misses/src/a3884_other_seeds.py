"""3884：主な値が作り直した5通りの幅の外に出た所を、別の種10通りで数え直す（レビューで足した確かめ）"""
from a3884_front_view import *

four = lambda v: {k: four(a) for k, a in v.items()} if isinstance(v, dict) else round_half_up(v, 4) if isinstance(v, float) else v
NEW = [(FIELD_SEED * 100 + i, 3884 * 100 + i) for i in range(11, 21)]      # 場の種、場面の種


def values(seed, scene):
    z = draws(seed, high=False)[0]; o = {}
    for s in (3, 4):
        for d in (1, .8):
            p = place_on_last(s * z * np.array([1, d])); a = collapse(p, sides=(0,))[0] <= LEVELS; b = collapse(p, sides=(1,))[0] <= LEVELS; n = (a | b).sum()
            o[f"{s}mm_depth{d}_front"] = (~a & b).sum() / n * 100; o[f"{s}mm_depth{d}_side"] = (a & ~b).sum() / n * 100
    return o


def main_check():
    first = values(FIELD_SEED, 3884); rows = [values(*s) for s in NEW]; out = {}
    for k, m in first.items():
        v = np.array([r[k] for r in rows], float)
        e = 1.96 * v.std(ddof=1) / len(v) ** .5
        out[k] = {"main_seed_3873": float(m), "new_seeds": len(v), "mean": float(v.mean()), "mean_low": float(v.mean() - e), "mean_high": float(v.mean() + e), "min": float(v.min()), "max": float(v.max())}
    (RES / "a3884_other_seeds.json").write_text(json.dumps(four(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main_check()
