"""3882：主な値が作り直した5通りの幅の外に出た所を、別の種20通りで数え直す（レビューで足した確かめ）"""
from a3882_one_big_shift import *

four = lambda v: {k: four(a) for k, a in v.items()} if isinstance(v, dict) else round_half_up(v, 4) if isinstance(v, float) else v
NEW = [(FIELD_SEED * 100 + i, 3882 * 100 + i) for i in range(11, 31)]      # 場の種、場面の種


def values(seed, scene):
    z = draws(seed, high=False)[0]; o = {}; d = depth_fall(z)
    for big in (8, 12, 16):
        for at in (2, 4, 6, 10, 14, 18):
            a, b = pair(z, at, big, depth=d)[:2]; a, b = a.mean() * 100, b.mean() * 100
            o[f"{big}mm_level{at}_keep"], o[f"{big}mm_level{at}_back"], o[f"{big}mm_level{at}_gap"] = a, b, b - a
    return o


def main_check():
    first = values(FIELD_SEED, 3882); rows = [values(*s) for s in NEW]; out = {}
    for k, m in first.items():
        v = np.array([r[k] for r in rows], float)
        e = 1.96 * v.std(ddof=1) / len(v) ** .5
        out[k] = {"main_seed_3873": float(m), "new_seeds": len(v), "mean": float(v.mean()), "mean_low": float(v.mean() - e), "mean_high": float(v.mean() + e), "min": float(v.min()), "max": float(v.max())}
    (RES / "a3882_other_seeds.json").write_text(json.dumps(four(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main_check()
