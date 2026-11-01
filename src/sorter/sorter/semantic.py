"""Optional: a vision-language model scores each cluster's image crop against the names of the objects left on the table
(zero-shot, no training), and the scores lower the cost of likely pairs in perception.assign. Off by default
(`-p semantic:=true` or SORTER_SEMANTIC=1 in run.sh); any failure to load it leaves the geometric matching in charge.

Model: SigLIP 2 (google/siglip2-base-patch16-224). Weights are fetched by setup.sh, the run itself needs no network.
Colour is not used on its own: the model sees the RGB crop, and its score only adds to the size-based cost.
"""
import numpy as np

from .perception import project

MODEL = "google/siglip2-base-patch16-224"
PAD = 10   # pixels around the projected cluster


def label(name):
    words = [w for w in name.replace("_", " ").split() if not w.isdigit() and len(w) > 1]
    return "a photo of " + " ".join(words[:6]).lower()


class Semantic:
    def __init__(self, log):
        self.ok = False
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.proc = AutoProcessor.from_pretrained(MODEL)
            self.model = AutoModel.from_pretrained(MODEL).to(self.device).eval()
            self.ok = True
            log(f"semantic classifier loaded on {self.device}")
        except Exception as e:   # no weights, no torch: fall back to the geometry
            log(f"semantic classifier off: {type(e).__name__}: {e}")

    def matrix(self, rgb, K, T, clusters, names):
        """(n_clusters, n_names) probabilities, or None."""
        if not self.ok or not names:
            return None
        h, w = rgb.shape[:2]
        crops = []
        for c in clusters:
            uv, _ = project(c.points, T, K)
            u0, v0 = np.clip(uv.min(0) - PAD, 0, [w - 1, h - 1]).astype(int)
            u1, v1 = np.clip(uv.max(0) + PAD, 0, [w - 1, h - 1]).astype(int)
            crops.append(rgb[v0:max(v1, v0 + 8), u0:max(u1, u0 + 8)])
        try:
            inputs = self.proc(text=[label(n) for n in names], images=crops, padding="max_length", max_length=64,
                               return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**inputs).logits_per_image
            return logits.softmax(-1).cpu().numpy()
        except Exception:
            return None
