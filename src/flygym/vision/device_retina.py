"""On-device pooling of FlyGym eye frames using the CPU retina's optical map."""

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from flygym.vision.retina import Retina


class DeviceRetina:
    """Cache one Retina's lookup tables on the same device as the eye frames.

    Input is channel-last RGB, either uint8 or the renderer's normalized float32.
    Leading dimensions (e.g. world, then left/right eye) are preserved. Results
    have the float64 dtype of Retina.fisheye_image_to_hex_pxls.
    """

    def __init__(self, retina: "Retina", device: torch.device | str) -> None:
        self.image_shape = (retina.nrows, retina.ncols, 3)
        self._image_size = retina.nrows * retina.ncols * 3
        self.n_ommatidia = retina.num_ommatidia_per_eye
        corrected_ids = retina.ommatidia_id_map.ravel()
        lookup = retina._fisheye_lookup
        valid = (corrected_ids > 0) & (lookup >= 0)
        receptors = corrected_ids[valid].astype(np.int64) - 1
        lanes = retina.pale_type_mask[receptors].astype(np.int64)

        # Keep repeated source pixels: each corresponds to a separate optical ray.
        self.source = torch.as_tensor(3 * lookup[valid] + 1 + lanes, device=device)
        self.destination = torch.as_tensor(2 * receptors + lanes, device=device)
        counts = retina.num_pixels_per_ommatidia
        # Pixels whose fisheye lookup falls outside the frame still count here.
        self.divisor = torch.as_tensor(
            255.0 * np.maximum(counts, 1)[:, None], device=device
        )
        self.sum_dtype = (
            torch.int32
            if counts.max(initial=0) <= np.iinfo(np.int32).max // 255
            else torch.int64
        )

    def pool(self, frames: torch.Tensor) -> torch.Tensor:
        """Pool each frame, keeping all intermediate tensors and results on device."""
        if frames.device != self.source.device:
            raise ValueError(
                f"Expected frames on {self.source.device}, got {frames.device}"
            )
        if frames.shape[-3:] != self.image_shape:
            raise ValueError(
                f"Expected RGB frames ending in {self.image_shape}, got {frames.shape}"
            )
        if frames.dtype not in (torch.uint8, torch.float32):
            raise TypeError("Expected uint8 RGB or normalized float32 renderer RGB")

        batch_shape = frames.shape[:-3]
        flat = frames.reshape(-1, self._image_size)
        samples = flat.index_select(1, self.source)
        if frames.dtype == torch.float32:
            # Match the Warp renderer's *255 then uint8 conversion on sampled pixels.
            samples = (samples * 255).to(torch.uint8)
        sums = torch.zeros(
            (flat.shape[0], 2 * self.n_ommatidia),
            dtype=self.sum_dtype,
            device=frames.device,
        )
        sums.scatter_add_(
            1, self.destination.expand_as(samples), samples.to(self.sum_dtype)
        )
        return sums.reshape(*batch_shape, self.n_ommatidia, 2) / self.divisor
