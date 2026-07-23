from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


def resolve_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class CLIPEncoder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        pretrained: str = DEFAULT_PRETRAINED,
        device: str | None = None,
    ):
        import open_clip

        self.model_name = model_name
        self.pretrained = pretrained
        self.device = resolve_device(device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    @property
    def dim(self) -> int:
        return self.model.text_projection.shape[1]

    def encode_text(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                tokens = self.tokenizer(texts[i : i + batch_size]).to(self.device)
                feats = self.model.encode_text(tokens)
                out.append(torch.nn.functional.normalize(feats, dim=-1).cpu())
        return torch.cat(out).numpy().astype(np.float32)

    def encode_image(self, image_paths: list[str], batch_size: int = 16) -> np.ndarray:
        from PIL import Image

        if not image_paths:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(image_paths), batch_size):
                batch = []
                for p in image_paths[i : i + batch_size]:
                    with Image.open(p) as img:
                        batch.append(self.preprocess(img.convert("RGB")))
                pixels = torch.stack(batch).to(self.device)
                feats = self.model.encode_image(pixels)
                out.append(torch.nn.functional.normalize(feats, dim=-1).cpu())
        return torch.cat(out).numpy().astype(np.float32)

    def save(self, path: str | Path) -> str:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "model_name": self.model_name,
                "pretrained": self.pretrained,
            },
            out / "clip.pt",
        )
        return str(out)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "CLIPEncoder":
        ckpt_file = Path(path) / "clip.pt"
        if not ckpt_file.exists():
            return cls(model_name=str(path), device=device)
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        encoder = cls(ckpt["model_name"], ckpt["pretrained"], device=device)
        encoder.model.load_state_dict(ckpt["state_dict"])
        encoder.model.eval()
        return encoder
