"""共通：フォント・保存先・響きの長さの共通の場（場の種3417）"""
from pathlib import Path
import atexit, ctypes, logging, math, shutil, subprocess, tempfile, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"
PURPLE = "#7b5ea7"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3417） ----------------
# 架空の直方体の部屋の1点から、音の線をでたらめな向きに出す。線は秒速343mでまっすぐ進み、面に当たるたびに
# その面の吸う割合だけ強さが減ってはね返る。部屋の中の全部の線の強さを1ミリ秒ごとに足し、下がり方を読む。
# 音の波としての動き（低い音のこもり）と、空気が吸う分は入れていない。
FIELD_SEED = 3417
SPEED = 343.0                            # 音の速さ（m/秒）
STEP = 0.001                             # 強さを見る刻み（秒）
LINES = 4000                             # 1回に出す線の本数
REPS = 100                               # 計算し直す回数
ROOM, LONG = (8.0, 6.0, 3.0), (20.0, 4.0, 3.0)      # 縦・横・高さ（m）
SRC, SRC_LONG = (2.0, 2.0, 1.5), (1.0, 2.0, 1.5)    # 音を出す場所（m）
# 吸う割合の順：縦の手前の壁・縦の奥の壁・横の手前の壁・横の奥の壁・床・天井
EVEN = (0.2,) * 6                        # 全部の面が0.2
FLOOR = (0.05, 0.05, 0.05, 0.05, 0.8, 0.05)         # 床だけが吸う（広さで重みを付けた平均は0.25）
SMOOTH, DIFFUSE = 0.0, 1.0               # 散らす割合：なめらか（鏡のようにはね返る）／いつも散らす
FALL = 24 * math.log(10) / SPEED         # 式の係数（約0.161）

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "mean_absorb_floor": 0.25,
    "formula_add_even": 0.6445,
    "formula_left_even": 0.5776,
    "formula_add_floor": 0.5156,
    "formula_left_floor": 0.448,
    "even_smooth_first3": [0.7517, 0.7581, 0.7541],
    "even_smooth_mean": 0.7581,
    "even_smooth_sd": 0.006,
    "even_smooth_level100ms": -9.7799,
    "even_diffuse_first3": [0.6067, 0.6069, 0.6048],
    "even_diffuse_mean": 0.6054,
    "even_diffuse_sd": 0.0012,
    "even_diffuse_level100ms": -9.7284,
    "floor_smooth_first3": [2.5457, 2.5064, 2.4908],
    "floor_smooth_mean": 2.5188,
    "floor_smooth_sd": 0.0853,
    "floor_smooth_level100ms": -10.3681,
    "floor_diffuse_first3": [0.4056, 0.4099, 0.4101],
    "floor_diffuse_mean": 0.4072,
    "floor_diffuse_sd": 0.0109,
    "floor_diffuse_level100ms": -14.4653,
    "formula_add_long": 0.636,
    "long_smooth_first3": [1.1929, 1.2017, 1.2295],
    "long_smooth_mean": 1.2242,
    "long_smooth_sd": 0.0441,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols から fn(列…) で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）。
    fn は列そのものを受け取る（平均の比・標準偏差の比など）。列どうしは同じ回で対にして選び直す"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i] for x in c])
    return float(fn(*c)), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def ratio_of_means(a, b):
    return a.mean() / b.mean()


# ---- 式（部屋の広さと吸う割合だけから出す） ----
def faces(room):
    """6つの面の広さ（m²）。並びは吸う割合と同じ"""
    x, y, z = room; return np.array([y * z, y * z, x * z, x * z, x * y, x * y])


def mean_absorb(room, absorb):
    """広さで重みを付けた、吸う割合の平均"""
    s = faces(room); return float((s * np.asarray(absorb)).sum() / s.sum())


def formula_add(room, absorb):
    """足す形の式：係数×体積÷（面の広さ×吸う割合の合計）"""
    return FALL * float(np.prod(room)) / (faces(room).sum() * mean_absorb(room, absorb))


def formula_left(room, absorb):
    """残る割合の形の式：係数×体積÷（面の広さの合計×（−ln（1−吸う割合の平均）））"""
    return FALL * float(np.prod(room)) / (faces(room).sum() * -math.log(1 - mean_absorb(room, absorb)))


# ---- 音の線を追う（速い版：C） ----
C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
static uint64_t mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double draw(uint64_t *s) { double u = (mix(*s) >> 11) * 0x1.0p-53; *s += 0x9E3779B97F4A7C15ULL; return u; }
#define TWO_PI 6.283185307179586
/* E［回×刻み］：その時刻の線の強さの合計÷本数。za<zb なら、縦の位置が za〜zb にある線だけを足す */
void trace(const double *room, const double *absorb, const double *board, const double *boarded, double scatter,
           const double *src, double speed, double step, int lines, int reps, uint64_t seed, int steps,
           double floor_w, double za, double zb, double *E) {
    double end = steps * step;
    for (int r = 0; r < reps; r++, E += steps) {
        for (int n = 0; n < lines; n++) {
            uint64_t s = mix(mix(mix(seed) + (uint64_t)r) + (uint64_t)n);
            double x[3] = {src[0], src[1], src[2]}, d[3], w = 1, t = 0, u = draw(&s), v = draw(&s);
            d[2] = 1 - 2 * u; u = sqrt(1 - d[2] * d[2]); d[0] = u * cos(TWO_PI * v); d[1] = u * sin(TWO_PI * v);
            if (zb <= za) E[0] += 1;
            for (;;) {
                double go = 1e300; int a = 0;
                for (int k = 0; k < 3; k++) {
                    double g = d[k] > 0 ? (room[k] - x[k]) / d[k] : d[k] < 0 ? -x[k] / d[k] : 1e300;
                    if (g < go) { go = g; a = k; }
                }
                double t2 = t + go / speed;
                if (zb > za)
                    for (int i = (int)ceil(t / step); i < steps && i * step < t2; i++) {
                        double p = x[0] + d[0] * speed * (i * step - t);
                        if (p >= za && p < zb) E[i] += w;
                    }
                if (t2 >= end) break;
                int side = d[a] > 0, face = 2 * a + side;
                for (int k = 0; k < 3; k++) x[k] += d[k] * go;
                x[a] = side ? room[a] : 0; t = t2;
                /* 板のある面：面の長い方の辺（縦、なければ横）に沿って、boarded の割合までが板 */
                int along = a == 0 ? 1 : 0;
                double ab = x[along] < boarded[face] * room[along] ? board[face] : absorb[face];
                double w2 = w * (1 - ab);
                if (w2 < floor_w) w2 = 0;
                int i = (int)ceil(t / step);
                if (zb <= za && i < steps) E[i] += w2 - w;
                w = w2;
                if (w == 0) break;
                double q = draw(&s), h = draw(&s), g = draw(&s);
                if (q < scatter) {
                    double c = sqrt(1 - h), f = sqrt(h);        /* 面の向きに寄った、散り方 */
                    d[a] = side ? -c : c;
                    d[(a + 1) % 3] = f * cos(TWO_PI * g); d[(a + 2) % 3] = f * sin(TWO_PI * g);
                } else d[a] = -d[a];
            }
        }
        if (zb <= za) for (int i = 1; i < steps; i++) E[i] += E[i - 1];
        for (int i = 0; i < steps; i++) E[i] /= lines;
    }
}
"""
_LIB = None


def fast_lib():
    """C を作って読み込む。gcc がなければ False"""
    global _LIB
    if _LIB is None:
        _LIB = False; gcc = shutil.which("gcc") or shutil.which("cc")
        if gcc:
            d = Path(tempfile.mkdtemp(prefix="room_")); atexit.register(shutil.rmtree, d, True)
            (d / "p.c").write_text(C_SOURCE, encoding="utf-8")
            r = subprocess.run([gcc, "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(d / "p.so"), str(d / "p.c"), "-lm"])
            if r.returncode == 0:
                _LIB = ctypes.CDLL(str(d / "p.so"))
    return _LIB


# ---- 音の線を追う（numpy の版。答えは同じで遅い。gcc がないときに使う） ----
def _mix(z):
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def trace_slow(room, absorb, board, boarded, scatter, src, lines, reps, seed, steps, floor_w, zone):
    room, absorb, board, boarded = (np.asarray(v, float) for v in (room, absorb, board, boarded))
    out = np.zeros((reps, steps)); grid = np.arange(steps)
    for r in range(reps):
        s = _mix(_mix(_mix(np.array([seed], np.uint64)) + np.uint64(r)) + np.arange(lines, dtype=np.uint64))

        def draw():
            nonlocal s
            u = (_mix(s) >> np.uint64(11)) * 2.0 ** -53; s = s + np.uint64(0x9E3779B97F4A7C15); return u
        x = np.tile(np.asarray(src, float), (lines, 1)); w = np.ones(lines); t = np.zeros(lines)
        u, v = draw(), draw(); z = 1 - 2 * u; h = np.sqrt(1 - z * z)
        d = np.stack([h * np.cos(2 * np.pi * v), h * np.sin(2 * np.pi * v), z], 1); E = out[r]
        if zone is None:
            E[0] = lines
        while len(w):
            n = np.arange(len(w))
            go = np.where(d > 0, (room - x) / d, np.where(d < 0, -x / d, 1e300)); a = go.argmin(1); go = go[n, a]
            t2 = t + go / SPEED
            if zone is not None:
                for i in range(len(w)):
                    k = grid[int(math.ceil(t[i] / STEP)):int(min(steps, math.ceil(t2[i] / STEP)))]
                    p = x[i, 0] + d[i, 0] * SPEED * (k * STEP - t[i])
                    E[k[(p >= zone[0]) & (p < zone[1])]] += w[i]
            side = d[n, a] > 0; face = 2 * a + side; x = x + d * go[:, None]
            x[n, a] = np.where(side, room[a], 0); along = np.where(a == 0, 1, 0)
            ab = np.where(x[n, along] < boarded[face] * room[along], board[face], absorb[face])
            w2 = w * (1 - ab); w2[w2 < floor_w] = 0; i = np.ceil(t2 / STEP).astype(np.int64)
            if zone is None:
                ok = (t2 < steps * STEP) & (i < steps); np.add.at(E, i[ok], (w2 - w)[ok])
            q, h, g = draw(), draw(), draw(); far = q < scatter
            c, f = np.where(side, -1, 1) * np.sqrt(1 - h), np.sqrt(h); e = d.copy(); e[n, a] = -d[n, a]
            e[far, a[far]] = c[far]; e[far, (a[far] + 1) % 3] = (f * np.cos(2 * np.pi * g))[far]
            e[far, (a[far] + 2) % 3] = (f * np.sin(2 * np.pi * g))[far]
            keep = (t2 < steps * STEP) & (w2 > 0); x, d, w, t, s = x[keep], e[keep], w2[keep], t2[keep], s[keep]
        if zone is None:
            np.cumsum(E, out=E)
    return out / lines


def trace(room=ROOM, absorb=EVEN, scatter=SMOOTH, src=None, lines=LINES, reps=REPS, seed=FIELD_SEED, seconds=4.0,
          board=None, boarded=None, zone=None, slow=False):
    """音の強さ［回×刻み］を返す（出した瞬間の合計が1）。zone=(a,b) なら縦の位置が a〜b にある線だけの合計。
    board と boarded（面ごとの板の吸う割合と、面のうち板が占める割合）を渡すと、当たった場所で吸う割合が変わる"""
    src = src or (SRC_LONG if tuple(room) == LONG else SRC); steps = int(round(seconds / STEP))
    if not (len(room) == len(src) == 3 and len(absorb) == 6):
        raise ValueError("部屋と場所は3つ、吸う割合は6つの値で渡す")
    board, boarded = board or absorb, boarded or (0.0,) * 6; floor_w = 1e-10
    lib = False if slow else fast_lib()
    if not lib:
        return trace_slow(room, absorb, board, boarded, scatter, src, lines, reps, seed, steps, floor_w, zone)
    p = lambda v: np.ascontiguousarray(v, float).ctypes.data_as(ctypes.POINTER(ctypes.c_double)); D = ctypes.c_double
    keep = [np.array(v, float) for v in (room, absorb, board, boarded, src)]; E = np.zeros((reps, steps))
    za, zb = zone or (0.0, 0.0)
    lib.trace(p(keep[0]), p(keep[1]), p(keep[2]), p(keep[3]), D(scatter), p(keep[4]), D(SPEED), D(STEP), int(lines),
              int(reps), ctypes.c_uint64(seed), steps, D(floor_w), D(za), D(zb), p(E))
    return E


# ---- 響きの長さを読む ----
def level(E):
    """出した瞬間を0とした音の強さ（デシベル）"""
    E = np.atleast_2d(E); return 10 * np.log10(np.maximum(E, 1e-300) / E[:, :1])


def read_time(E, top=5.0, bottom=35.0):
    """top〜bottom デシベル下がる間の点に直線を当て、その傾きで60デシベル下がるまでの秒数（回ごと）"""
    out = []
    for y in level(E):
        k = np.nonzero((y <= -top) & (y >= -bottom))[0]
        if y[-1] > -bottom:
            raise ValueError("最後まで追っても %.0f デシベル下がらない。seconds を長くする" % bottom)
        out.append(-60 / np.polyfit(k * STEP, y[k], 1)[0])
    return np.array(out)


def time_down(E, down=60.0):
    """down デシベル下がった時刻（秒、回ごと。刻みの間はまっすぐつなぐ）"""
    out = []
    for y in level(E):
        k = int(np.argmax(y <= -down))
        if y[k] > -down:
            raise ValueError("最後まで追っても %.0f デシベル下がらない。seconds を長くする" % down)
        out.append(STEP * (k - (-down - y[k]) / (y[k - 1] - y[k])) if k else 0.0)
    return np.array(out)


def field_check():
    """共通の場の確かめの値（丸める前）"""
    g = {"mean_absorb_floor": mean_absorb(ROOM, FLOOR), "formula_add_even": formula_add(ROOM, EVEN),
         "formula_left_even": formula_left(ROOM, EVEN), "formula_add_floor": formula_add(ROOM, FLOOR),
         "formula_left_floor": formula_left(ROOM, FLOOR)}
    for nm, ab in (("even", EVEN), ("floor", FLOOR)):
        for sn, sc in (("smooth", SMOOTH), ("diffuse", DIFFUSE)):
            E = trace(ROOM, ab, sc); T = read_time(E); t = nm + "_" + sn
            g[t + "_first3"] = [float(v) for v in T[:3]]; g[t + "_mean"] = float(T.mean()); g[t + "_sd"] = float(T.std(ddof=1))
            g[t + "_level100ms"] = float(level(E.mean(0))[0, 100])
    T = read_time(trace(LONG, EVEN, SMOOTH)); g["formula_add_long"] = formula_add(LONG, EVEN)
    g["long_smooth_first3"] = [float(v) for v in T[:3]]; g["long_smooth_mean"] = float(T.mean()); g["long_smooth_sd"] = float(T.std(ddof=1))
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
