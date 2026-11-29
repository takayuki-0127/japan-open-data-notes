"""1423 作成者が置いた簡単な動画の圧縮の模型と、架空の動画の作り方（共通部分）"""
import numpy as np

B = 8
ALPHA = 0.5


def _dct_matrix(n=B):
    k = np.arange(n)
    C = np.sqrt(2 / n) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    C[0] /= np.sqrt(2)
    return C


C8 = _dct_matrix()
ONES8 = np.ones(B, np.float32)
UV = np.add.outer(np.arange(B), np.arange(B))
# 斜めの順（ゆるい波から細かい波へ）
ZZ = np.array(sorted(range(B * B), key=lambda i: (UV.flat[i], i // B if UV.flat[i] % 2 else i % B)))


def step_matrix(s):
    return s * (1 + ALPHA * UV)


def to_blocks(img):
    H, W = img.shape
    return img.reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(-1, B, B)


def from_blocks(bl, H, W):
    return bl.reshape(H // B, W // B, B, B).transpose(0, 2, 1, 3).reshape(H, W)


def eg_bits(n):
    """0以上の整数を、長さの変わる符号で書いたときのビット数"""
    return 2 * np.floor(np.log2(np.asarray(n, float) + 1)) + 1


def seg_bits(v):
    v = np.asarray(v)
    return eg_bits(np.where(v > 0, 2 * v - 1, -2 * v))


def coef_bits(qz):
    """qz: (nb,64) 斜めの順に並べた丸めたあとの値。ブロックごとのビット数（0の続く数と値の組＋終わりの印2ビット）"""
    nb = qz.shape[0]
    bits = np.zeros(nb)
    bi, pos = np.nonzero(qz)
    if len(bi):
        prev = np.empty_like(pos)
        prev[0] = -1
        prev[1:] = np.where(bi[1:] == bi[:-1], pos[:-1], -1)
        run = pos - prev - 1
        lv = np.abs(qz[bi, pos]) - 1
        np.add.at(bits, bi, eg_bits(run) + eg_bits(lv) + 1)
    return bits + 2


def transform_quant(res_blocks, S):
    co = C8 @ res_blocks @ C8.T
    qz = np.round(co / S)
    rec = C8.T @ (qz * S) @ C8
    return qz.reshape(len(qz), -1)[:, ZZ], rec


def encode(frames, s, R=8, halfpel=False, intra_every=None, return_detail=False):
    """frames: (T,H,W) 0〜255。s：丸めの刻みの元。R：前のコマの中で似た所を探す広さ（画素）。
    halfpel：半画素の位置まで探す。戻り値：合計バイト・コマごとのビット・元との画素の差（二乗平均の平方根）"""
    T, H, W = frames.shape
    S = step_matrix(s)
    nby, nbx = H // B, W // B
    rec = np.zeros_like(frames, dtype=float)
    fbits = np.zeros(T)
    vec_bits_total = 0.0
    nvec_nonzero = 0
    for t in range(T):
        cur = frames[t].astype(float)
        if t == 0 or (intra_every and t % intra_every == 0):
            qz, r = transform_quant(to_blocks(cur - 128), S)
            fbits[t] = coef_bits(qz).sum() + 8
            rec[t] = np.clip(from_blocks(r, H, W) + 128, 0, 255)
            continue
        ref = rec[t - 1]
        if halfpel:
            P = 2 * R + 2
            pad = np.pad(ref, P, mode="edge")
            up = np.zeros((2 * pad.shape[0] - 1, 2 * pad.shape[1] - 1))
            up[::2, ::2] = pad
            up[1::2, ::2] = (pad[:-1] + pad[1:]) / 2
            up[:, 1::2] = (up[:, :-1:2] + up[:, 2::2]) / 2
            rng_ = 2 * R

            def cand(dy, dx):
                y0, x0 = 2 * P + dy, 2 * P + dx
                return up[y0:y0 + 2 * H:2, x0:x0 + 2 * W:2]
        else:
            P = R
            pad = np.pad(ref, P, mode="edge")
            rng_ = R

            def cand(dy, dx):
                return pad[P + dy:P + dy + H, P + dx:P + dx + W]
        ds = np.arange(-rng_, rng_ + 1)
        nd = len(ds)
        c32 = cur.astype(np.float32)
        if halfpel:
            full, step, base = up, 2, 2 * P
        else:
            full, step, base = pad, 1, P
        src_img = full.astype(np.float32)
        cols = (base + ds)[:, None] + step * np.arange(W)[None, :]
        sad = np.empty((nd, nby, nd, nbx), np.float32)
        for j, dy in enumerate(ds):
            rows = src_img[base + dy:base + dy + step * H:step]
            d = np.abs(rows[:, cols] - c32[:, None, :])  # (H, 横のずれ, W)
            d = d.reshape(nby, B, nd * W).sum(1)  # かたまりの縦8画素を足す
            sad[j] = d.reshape(nby, nd, nbx, B) @ ONES8  # 横8画素を足す
        sad = sad.transpose(1, 3, 0, 2).reshape(nby * nbx, nd * nd).astype(float)
        mag = (np.abs(ds)[:, None] + np.abs(ds)[None, :]).ravel()
        key = np.round(sad, 2) + 1e-4 * mag[None]  # 差がほぼ同じなら動きの小さい方
        k = key.argmin(1)
        bv = np.stack([ds[k // nd], ds[k % nd]], 1)
        by_, bx_ = np.divmod(np.arange(nby * nbx), nbx)
        ii = np.arange(B)
        yy = base + step * (by_[:, None, None] * B + ii[None, :, None]) + bv[:, 0, None, None]
        xx = base + step * (bx_[:, None, None] * B + ii[None, None, :]) + bv[:, 1, None, None]
        pred = full[yy, xx]
        cb = to_blocks(cur)
        qz, r = transform_quant(cb - pred, S)
        predv = np.vstack([[0, 0], bv[:-1]])
        dv = bv - predv
        vb = seg_bits(dv[:, 0]) + seg_bits(dv[:, 1])
        allzero = ~qz.any(1)
        same = (dv == 0).all(1)
        skip = allzero & same
        bb = np.where(skip, 1, 1 + vb + np.where(allzero, 1, coef_bits(qz)))
        fbits[t] = bb.sum()
        vec_bits_total += vb[~skip].sum()
        nvec_nonzero += int((bv != 0).any(1).sum())
        rec[t] = np.clip(from_blocks(pred + r, H, W), 0, 255)
    rms = float(np.sqrt(np.mean((rec - frames) ** 2)))
    out = {"bytes": fbits.sum() / 8, "frame_bits": fbits, "rms": rms}
    if return_detail:
        out.update(rec=rec, vec_bits=vec_bits_total, vec_nonzero=nvec_nonzero,
                   rms_frame=np.sqrt(((rec - frames) ** 2).mean((1, 2))))
    return out


class Scene:
    """続いた絵（なめらかな波の重ね合わせ）と動く円。どの位置でも同じ式で描けるので、半画素ずれた絵も作れる"""

    def __init__(self, rng, detail=1.0, K=160, contrast=40.0, fmax=0.42):
        f = np.sqrt(rng.uniform(0.004 ** 2, fmax ** 2, K))  # 細かい波ほど多い
        th = rng.uniform(0, 2 * np.pi, K)
        self.fx, self.fy = f * np.cos(th), f * np.sin(th)
        amp = f ** (-1.0 / detail)  # detail が大きいほど細かい波が強い
        self.amp = amp / np.sqrt((amp ** 2).sum() / 2) * contrast
        self.ph = rng.uniform(0, 2 * np.pi, K)
        self.discs = []

    def add_disc(self, x0, y0, vx, vy, rad, val):
        self.discs.append((x0, y0, vx, vy, rad, val))

    def render(self, t, cx, cy, H, W):
        x = np.arange(W) + cx
        y = np.arange(H) + cy
        ax = 2 * np.pi * np.outer(self.fx, x) + self.ph[:, None]
        ay = 2 * np.pi * np.outer(self.fy, y)
        img = 128 + (np.cos(ay).T * self.amp) @ np.cos(ax) - (np.sin(ay).T * self.amp) @ np.sin(ax)
        if self.discs:
            yy, xx = np.meshgrid(y, x, indexing="ij")
            for x0, y0, vx, vy, rad, val in self.discs:
                d = np.hypot(xx - (x0 + vx * t), yy - (y0 + vy * t)) - rad
                a = np.clip(0.5 - d, 0, 1)  # 縁は1画素でなめらかに
                img = img * (1 - a) + val * a
        return img


def capture(img, grain, rng):
    return np.clip(np.round(img + rng.normal(0, grain, img.shape) if grain > 0 else np.round(img)), 0, 255)
