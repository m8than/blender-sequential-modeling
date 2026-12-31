"""Picture helper for modelkit, runs in its own Python (Blender's has no onnxruntime).
cut   IN OUT.png [x0 y0 x1 y1]   object cut out of any background (BiRefNet lite, MIT)
depth IN OUT.npy                 relative nearness 0..1 per pixel (Depth Anything V2 small, Apache 2.0)
block DEPTH.npy MASK.npy OUT.npy  is something standing in front of the object?
warp  IN.npz OUT.npz             smooth 2D warp that carries silhouette `src` onto silhouette `dst`
setup                            download the two models"""
import os
import sys

import numpy as np

HOME = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache"), "BlenderMcp", "vision", "models")
URL = {"birefnet_lite.onnx": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
       "depth_small.onnx": "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"}
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def net(name, im, w, h):
    import onnxruntime as ort
    from PIL import Image
    s = ort.InferenceSession(os.path.join(HOME, name), providers=["CPUExecutionProvider"])
    x = (np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255 - MEAN) / STD
    return s.run(None, {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[-1].squeeze().astype(np.float32)


def size_to(a, w, h):
    from PIL import Image
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((w, h), Image.BICUBIC), np.float32)


def cut(src, dst, box=None):
    from PIL import Image
    from scipy.ndimage import uniform_filter
    im = Image.open(src).convert("RGB")
    W, H = im.size
    b = (0, 0, W, H)
    if box:
        m = 0.06 * max(box[2] - box[0], box[3] - box[1])
        b = (max(0, int(box[0] - m)), max(0, int(box[1] - m)), min(W, int(box[2] + m)), min(H, int(box[3] + m)))
    c = im.crop(b)
    a = 1 / (1 + np.exp(-net("birefnet_lite.onnx", c, 1024, 1024)))
    a = size_to(a, *c.size).clip(0, 1)
    # sharpen the soft edge along the real edge in the picture (guided filter)
    g = np.asarray(c, np.float32) @ np.array([.3, .59, .11], np.float32) / 255
    r = 2 * max(1, round(max(c.size) / 700)) + 1
    f = lambda q: uniform_filter(q, r)
    mg, ma = f(g), f(a)
    k = (f(g * a) - mg * ma) / (f(g * g) - mg * mg + 2e-4)
    q = (f(k) * g + f(ma - k * mg)).clip(0, 1)
    a = np.where((a > 0.02) & (a < 0.98), q, a)
    al = np.zeros((H, W), np.uint8)
    al[b[1]:b[3], b[0]:b[2]] = (a * 255).round().astype(np.uint8)
    if (al > 127).mean() < 0.004:
        sys.exit("no clear object found in the picture")
    o = im.copy()
    o.putalpha(Image.fromarray(al))
    o.save(dst)


def depth(src, dst):
    from PIL import Image
    im = Image.open(src).convert("RGB")
    W, H = im.size
    k = 1036 / max(W, H)
    d = net("depth_small.onnx", im, max(14, round(W * k / 14) * 14), max(14, round(H * k / 14) * 14))
    np.save(dst, (d - d.min()) / max(1e-6, float(d.max() - d.min())))


def warp(src, dst):
    """Demons registration on signed distance fields: w(x) with dst(x + w) = src(x), smooth, from coarse to fine."""
    from scipy.ndimage import binary_closing, binary_opening, distance_transform_edt as edt, gaussian_filter as blur, map_coordinates as at
    z = np.load(src)
    A, B, limit = z["src"] > 0, z["dst"] > 0, float(z["limit"])
    n = max(A.shape)
    ball = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    B = binary_opening(binary_closing(B, ball(2)), ball(max(2, round(0.006 * n))))  # whiskers and stray hairs are not the body
    sdf = lambda m: (edt(~m) - edt(m)).astype(np.float32)
    a, b = sdf(A), sdf(B)
    yy, xx = np.mgrid[0:A.shape[0], 0:A.shape[1]].astype(np.float32)
    w = np.zeros((2,) + A.shape, np.float32)
    gy, gx = np.gradient(blur(b, 1.0))
    # start with the shift and size that match the outer boxes
    box = lambda m: (np.where(m.any(1))[0][[0, -1]], np.where(m.any(0))[0][[0, -1]])
    (ay, ax), (by, bx) = box(A), box(B)
    s = [np.clip((q[1] - q[0]) / max(1, p[1] - p[0]), 0.85, 1.18) for p, q in ((ay, by), (ax, bx))]
    if bool(z["boxes"]):
        w[0] = (yy - ay.mean()) * (s[0] - 1) + by.mean() - ay.mean()
        w[1] = (xx - ax.mean()) * (s[1] - 1) + bx.mean() - ax.mean()
    for sig, its in ((0.060 * n, 60), (0.032 * n, 80), (0.016 * n, 100), (0.008 * n, 80)):
        cap = 1.6 * sig
        near = np.exp(-(np.minimum(np.abs(a), 4 * sig) / (0.9 * sig)) ** 2)  # the outline leads, the inside follows
        nb = blur(near, sig) + 1e-3
        for _ in range(its):
            p = [yy + w[0], xx + w[1]]
            d = np.clip(a - at(b, p, order=1, mode="nearest"), -cap, cap)
            q = np.stack([at(gy, p, order=1, mode="nearest"), at(gx, p, order=1, mode="nearest")])
            q /= np.maximum(np.hypot(*q), 0.35)
            for i in (0, 1):
                w[i] += 0.8 * blur(d * q[i] * near, sig) / nb
        for i in (0, 1):
            w[i] = blur(w[i], 0.35 * sig)
    m = np.maximum(np.hypot(*w) / limit, 1.0)
    w /= m
    C = at(B.astype(np.float32), [yy + w[0], xx + w[1]], order=1) > 0.5
    np.savez(dst, w=w, match=float((A & C).sum() / max(1, (A | C).sum())), before=float((A & B).sum() / max(1, (A | B).sum())))


def block(depth_, mask_, out):
    """Does something stand in front of the lower half of the object (plants, a ridge, a table edge)? Writes [share of the lower outline, from, to] with from..to = 0..1 across the picture."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt as edt
    D, m = np.load(depth_), np.load(mask_)
    m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((D.shape[1], D.shape[0]), Image.BILINEAR)) > 127
    H, W = m.shape
    ys, xs = np.where(m)
    s = max(np.ptp(ys), np.ptp(xs)) + 1
    far, idx = edt(~m, return_indices=True)
    yy, xx = np.where((far > 0.0072 * s) & (far < 0.0168 * s))
    by, bx = idx[0][yy, xx], idx[1][yy, xx]
    iy, ix = np.clip((yy + (by - yy) * 2.2).round().astype(int), 0, H - 1), np.clip((xx + (bx - xx) * 2.2).round().astype(int), 0, W - 1)
    ok = m[iy, ix] & (yy > ys.min() + 0.5 * np.ptp(ys))
    hit = (D[yy, xx] - D[iy, ix] > 0.08) & ok
    q = np.percentile(xx[hit], (5, 95)) / W if hit.any() else (0, 0)
    np.save(out, np.array([hit.sum() / max(1, ok.sum()), q[0], q[1]], np.float32))


def setup():
    import urllib.request
    os.makedirs(HOME, exist_ok=True)
    for n, u in URL.items():
        p = os.path.join(HOME, n)
        if not os.path.exists(p):
            print("downloading", n)
            urllib.request.urlretrieve(u, p + ".part")
            os.replace(p + ".part", p)
    print("ready:", HOME)


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "cut":
        cut(a[0], a[1], [float(v) for v in a[2:6]] or None)
    else:
        {"depth": depth, "warp": warp, "block": block, "setup": setup}[c](*a)
