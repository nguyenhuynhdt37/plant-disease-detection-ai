"""Archive layer and kernel measurements using the R01 observer and metrics."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ..experiment_runner import kernel_type
from ..gradient_metrics import gradient_metrics
from .projection import project


KERNEL_METRICS = ("interior_norm", "boundary_norm", "total_norm", "dot", "cosine", "cancellation",
                  "angle_deg", "boundary_gradient_ratio", "reconstruction_abs", "reconstruction_rel")


@dataclass
class Archive:
    config: dict
    rows: list = field(default_factory=list)
    kernel_ids: list = field(default_factory=list)
    kernel_sizes: list = field(default_factory=list)
    kernel_values: list = field(default_factory=list)

    def record(self, observer, context, *, components=False, keep_kernels=False):
        measured = observer.pop()
        if measured.keys() != observer.layers.keys():
            raise RuntimeError("Snapshot/training arm must observe every trainable convolution.")
        for depth, (name, layer) in enumerate(observer.layers.items()):
            part = measured[name]
            actual = layer.weight.grad
            spatial = part.spatial
            h, w = spatial.interior.shape
            info = {
                **context, "layer": name, "depth": depth, "kernel_type": kernel_type(layer), "groups": layer.groups,
                "channels": layer.out_channels, "input_h": part.input_hw[0], "input_w": part.input_hw[1],
                "output_h": h, "output_w": w, "position_count_i": spatial.interior_count,
                "position_count_b": spatial.boundary_count, "padding_taps": spatial.padding_elements,
                "kernel_taps": spatial.sampled_elements,
                "boundary_position_ratio": spatial.boundary_count / (h * w),
                "padding_element_ratio": spatial.padding_elements / spatial.sampled_elements,
            }
            full = self._metrics(part.interior, part.boundary, actual, part)
            err = full["reconstruction_abs"][0].item()
            reference = full["autograd_norm"][0].item()
            tolerance = self.config["reconstruction_atol"] + self.config["reconstruction_rtol"] * reference
            if not np.isfinite(err) or err > tolerance:
                raise RuntimeError(f"Gradient reconstruction exceeds {tolerance:g} ({err:g}): {info}")
            self._row(info, "full", full, keep_kernels and spatial.boundary_count > 0)
            if not components or spatial.interior_count == 0 or spatial.boundary_count == 0:
                continue
            weight = layer.weight.detach().cpu().double()
            info["zero_weight_kernels"] = int(weight.flatten(1).square().sum(1).eq(0).sum())
            radial_i, tangent_i = project(part.interior, weight)
            radial_b, tangent_b = project(part.boundary, weight)
            # Projections are used only to compute statistics.
            radial = self._metrics(radial_i, radial_b, radial_i + radial_b, part)
            tangent = self._metrics(tangent_i, tangent_b, tangent_i + tangent_b, part)
            info["radial_compensation"] = self._ratio(radial["total_norm"][0],
                                                      radial["interior_norm"][0] + radial["boundary_norm"][0])
            info["tangent_interior_fraction"] = self._ratio(tangent["interior_norm"][0], full["interior_norm"][0])
            info["tangent_boundary_fraction"] = self._ratio(tangent["boundary_norm"][0], full["boundary_norm"][0])
            info["tangent_dot_fraction_abs"] = self._ratio(tangent["dot"][0].abs(), radial["dot"][0].abs() + tangent["dot"][0].abs())
            if not torch.allclose(full["dot"], radial["dot"] + tangent["dot"], rtol=1e-9, atol=1e-12):
                raise RuntimeError(f"Dot decomposition failed: {info}")
            self._row(info, "radial", radial, keep_kernels)
            self._row(info, "tangent", tangent, keep_kernels)
            gr_i, gt_i = project(part.interior, weight, whole_layer=True)
            gr_b, gt_b = project(part.boundary, weight, whole_layer=True)
            self._row(info, "radial_layer_axis", self._metrics(gr_i, gr_b, gr_i + gr_b, part), False)
            self._row(info, "tangent_layer_axis", self._metrics(gt_i, gt_b, gt_i + gt_b, part), False)

    def _ratio(self, numerator, denominator):
        return (numerator / denominator).item() if denominator > self.config["epsilon"] else np.nan

    def _metrics(self, i, b, reference, part):
        return gradient_metrics(i, b, reference, part.interior_positions, part.boundary_positions, self.config["epsilon"])

    def _row(self, info, component, metrics, keep_kernels):
        row = info | {"component": component}
        row["record_id"] = f"{info['run_id']}|{info['layer']}|{component}"
        row.update({name: values[0].item() for name, values in metrics.items()})
        row["eligible_channels"] = int(metrics["cosine"][1:].isfinite().sum())
        row["kernel_conflict_rate"] = metrics["conflict"][1:].nanmean().item()
        if component != "full":
            for key in ("reconstruction_abs", "reconstruction_rel", "autograd_norm"):
                row[key] = np.nan
        self.rows.append(row)
        if keep_kernels:
            self.kernel_ids.append(row["record_id"])
            self.kernel_sizes.append(row["channels"])
            values = np.column_stack([metrics[name][1:].numpy() for name in KERNEL_METRICS]).astype(np.float32)
            if component != "full":
                values[:, -2:] = np.nan
            self.kernel_values.append(values)

    def save(self, data_path, kernel_path=None):
        pd.DataFrame(self.rows).to_csv(data_path, index=False, compression={"method": "gzip", "mtime": 0})
        if self.kernel_values and kernel_path is not None:
            np.savez_compressed(
                kernel_path, ids=np.asarray(self.kernel_ids), offsets=np.r_[0, np.cumsum(self.kernel_sizes)],
                columns=np.asarray(KERNEL_METRICS), values=np.concatenate(self.kernel_values),
            )
