"""The two material classifiers behind one call, probs(rgb crop) -> one probability per material (no ROS,
also used by training/material_eval.py). open_clip and torch are imported only by the clip variant."""

from pathlib import Path

from perception.material_logic import NearestCentroids, clip_probs, color_features, normalize, text_ensemble


class ClipBackend:

    def __init__(self, cfg, materials):
        import open_clip
        import torch
        self.torch = torch
        torch.set_num_threads(cfg['threads'])
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(cfg['model'], pretrained=cfg['pretrained'])
        self.model.eval()
        tokenizer = open_clip.get_tokenizer(cfg['model'])
        prompts = [p for m in materials for p in cfg['prompts'][m]]
        groups, n = [], 0
        for m in materials:
            groups.append(list(range(n, n + len(cfg['prompts'][m]))))
            n += len(cfg['prompts'][m])
        with torch.no_grad():
            text = normalize(self.model.encode_text(tokenizer(prompts)).numpy())
        self.classes, self.logit_scale = text_ensemble(text, groups), float(self.model.logit_scale.exp())

    def probs(self, rgb):
        from PIL import Image
        batch = self.preprocess(Image.fromarray(rgb)).unsqueeze(0)
        with self.torch.no_grad():
            return clip_probs(self.model.encode_image(batch).numpy()[0], self.classes, self.logit_scale)


class OwnBackend:

    def __init__(self, cfg, materials, repo):
        path = Path(repo) / cfg['model']
        if not path.is_file():
            raise RuntimeError(f'{path} is missing: train it with training/material_eval.py --save')
        self.model = NearestCentroids.load(path)
        if set(self.model.classes) != set(materials):
            raise RuntimeError(f'{path} has classes {self.model.classes}, expected {materials}')
        self.order = [self.model.classes.index(m) for m in materials]

    def probs(self, rgb):
        return self.model.probs(color_features(rgb))[self.order]
