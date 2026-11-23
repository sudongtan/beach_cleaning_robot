"""Material classifier logic as plain Python (numpy only, no ROS): classifier:=clip | own (C4).

Both variants turn a close-up crop of the held item into one probability per material.
  - clip: mean text embedding of each material's prompts, cosine similarity to the crop's image
    embedding, softmax with the model's logit scale (the usual CLIP prompt ensemble).
  - own: colour and shine features of the crop and a nearest-centroid classifier on them.
The threshold check follows bench/metrics.py: contamination is the share of residual items among
the items sent to the recyclable bin.
"""

import numpy as np

BRIGHT, GREY = 0.9, 0.2                 # shine: value above and saturation below these


def crop(image, box):
    """The part of image (h, w, ...) inside box {'u': [left, right], 'v': [top, bottom]}, as image fractions."""
    h, w = image.shape[:2]
    return image[int(box['v'][0] * h):int(box['v'][1] * h), int(box['u'][0] * w):int(box['u'][1] * w)]


def softmax(x):
    x = np.asarray(x, float)
    e = np.exp(x - x.max())
    return e / e.sum()


def normalize(x, axis=-1):
    return x / np.clip(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12, None)


def text_ensemble(prompt_features, groups):
    """One unit vector per group from the unit prompt embeddings; groups: [prompt indices] per material."""
    return np.stack([normalize(normalize(prompt_features[g]).mean(axis=0)) for g in groups])


def clip_probs(image_feature, class_features, logit_scale):
    return softmax(logit_scale * (class_features @ normalize(np.asarray(image_feature, float))))


def hsv(rgb):
    """Hue, saturation, value in 0..1 of an RGB uint8 image (h, w, 3)."""
    c = np.asarray(rgb, float) / 255.0
    v, m = c.max(axis=2), c.min(axis=2)
    d = v - m
    s = np.divide(d, v, out=np.zeros_like(d), where=v > 0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    safe = np.where(d > 0, d, 1.0)
    h = np.select([v == r, v == g], [(g - b) / safe % 6.0, (b - r) / safe + 2.0], (r - g) / safe + 4.0) / 6.0
    return np.where(d > 0, h, 0.0), s, v


def color_features(rgb):
    """Feature vector of a crop: hue (circular mean), saturation, value, shine, grey share, edge energy."""
    h, s, v = hsv(rgb)
    a = 2.0 * np.pi * h
    grey = v.astype(float)
    return np.array([np.average(np.cos(a), weights=s + 1e-6), np.average(np.sin(a), weights=s + 1e-6),
                     s.mean(), s.std(), v.mean(), v.std(), ((v > BRIGHT) & (s < GREY)).mean(), (s < GREY).mean(),
                     np.abs(np.diff(grey, axis=0)).mean(), np.abs(np.diff(grey, axis=1)).mean()])


class NearestCentroids:
    """Standardized features, one centroid per class; probabilities from the softmax of -distance^2 / 2."""

    def __init__(self, classes, mean, std, centroids):
        self.classes, self.mean, self.std, self.centroids = list(classes), mean, std, centroids

    @classmethod
    def fit(cls, X, y, classes):
        X, y = np.asarray(X, float), np.asarray(y)
        mean, std = X.mean(axis=0), X.std(axis=0)
        std = np.where(std > 1e-9, std, 1.0)
        z = (X - mean) / std
        return cls(classes, mean, std, np.stack([z[y == c].mean(axis=0) for c in classes]))

    def probs(self, x):
        z = (np.asarray(x, float) - self.mean) / self.std
        return softmax(-0.5 * ((self.centroids - z) ** 2).sum(axis=1))

    def save(self, path):
        np.savez(path, classes=np.array(self.classes), mean=self.mean, std=self.std, centroids=self.centroids)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls([str(c) for c in d['classes']], d['mean'], d['std'], d['centroids'])


def best(probs, classes):
    """(material, confidence) of one probability vector."""
    i = int(np.argmax(probs))
    return classes[i], float(probs[i])


def confusion(y_true, y_pred, classes):
    """Counts: rows are true classes, columns predicted classes."""
    index = {c: i for i, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(y_true, y_pred):
        m[index[t], index[p]] += 1
    return m


def to_bins(pred, conf, threshold, rules, fallback):
    """The bin of each prediction under config/sorting_rules.yaml: low confidence goes to the fallback."""
    return [rules[p] if c >= threshold else fallback for p, c in zip(pred, conf)]


def contamination(y_true, bins, rules):
    """(share of residual items among the items in the recyclable bin, or None, number in that bin)."""
    inside = [t for t, b in zip(y_true, bins) if b == 'recyclable']
    if not inside:
        return None, 0
    return sum(rules[t] == 'residual' for t in inside) / len(inside), len(inside)


def choose_threshold(y_true, pred, conf, rules, fallback, limit, grid=None):
    """The lowest threshold with contamination <= limit (keeps the most items in the recyclable
    bin), else None. Pure residual output at the top of the grid doesn't count as meeting the limit."""
    for th in (np.arange(0.0, 1.0, 0.01) if grid is None else grid):
        rate, n = contamination(y_true, to_bins(pred, conf, th, rules, fallback), rules)
        if n and rate <= limit:
            return float(th)
    return None


def split_views(rows):
    """(calibration, judged) rows of a crop manifest: within each item, even-numbered views calibrate."""
    order = {}
    for r in sorted(rows, key=lambda r: (r['item'], r['view'])):
        order.setdefault(r['item'], []).append(r)
    cal = [r for views in order.values() for r in views[::2]]
    return cal, [r for views in order.values() for r in views[1::2]]
