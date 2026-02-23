from __future__ import annotations
import numpy as np
import torch
import cv2

class Enhancer:
    """
    Enhancement view generator x^e = E(x).
    Input/Output: torch.Tensor image in [0,1], shape (B,C,H,W) or (C,H,W).
    """
    def __init__(self, mode: str = "identity"):
        self.mode = mode

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return x

        # Simple CLAHE on luminance (quick & dirty baseline)
        if self.mode == "clahe":
            return self._clahe(x)

        raise ValueError(f"Unknown enhancer mode: {self.mode}")

    def _clahe(self, x: torch.Tensor) -> torch.Tensor:
        single = False
        if x.dim() == 3:
            x = x.unsqueeze(0)
            single = True

        b, c, h, w = x.shape
        x_np = (x.clamp(0,1).permute(0,2,3,1).cpu().numpy() * 255).astype(np.uint8)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        out = []
        for i in range(b):
            img = x_np[i]
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
            l, a, bb = cv2.split(lab)
            l2 = clahe.apply(l)
            lab2 = cv2.merge([l2, a, bb])
            bgr2 = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
            rgb2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)
            out.append(rgb2)

        out = np.stack(out, axis=0).astype(np.float32) / 255.0
        out_t = torch.from_numpy(out).permute(0,3,1,2).to(x.device)

        return out_t.squeeze(0) if single else out_t
