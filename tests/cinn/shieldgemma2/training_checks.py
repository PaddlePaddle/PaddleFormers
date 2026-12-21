# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Audit full-model FP32 gradients and real updates on each model path."""

import json

PATH_PREFIXES = {
    "vision": "model.vision_tower.",
    "projector": "model.multi_modal_projector.",
    "text": "model.language_model.layers.",
}


class TrainingChecks:
    def __init__(self, model, verify_every_step):
        import paddle
        from run_classification import parameter_samples

        self.paddle = paddle
        self.parameter_samples = parameter_samples
        self.initial_samples = parameter_samples(model.named_parameters())
        self.verify_every_step = verify_every_step
        self.checked_steps = []
        self.gradient_dtypes = set()
        self.gradient_count = 0
        self.absent = []
        self.witnesses = {}

    def gradients(self, model, step):
        if step and not self.verify_every_step:
            return
        paddle = self.paddle
        gradients = {
            name: parameter.grad for name, parameter in model.named_parameters() if parameter.grad is not None
        }
        self.gradient_count = len(gradients)
        if not gradients or not all(bool(paddle.isfinite(value).all()) for value in gradients.values()):
            raise FloatingPointError(f"missing or nonfinite full-model gradients at step {step}")
        self.gradient_dtypes.update(str(value.dtype) for value in gradients.values())
        if self.gradient_dtypes != {"paddle.float32"}:
            raise ValueError("all full-model gradients must remain FP32")
        self.checked_steps.append(step)
        if step == 0:
            self.absent = [name for name, parameter in model.named_parameters() if parameter.grad is None]
            for label, prefix in PATH_PREFIXES.items():
                for name, gradient in gradients.items():
                    if name.startswith(prefix):
                        magnitude = float(paddle.abs(gradient).sum())
                        if magnitude > 0:
                            self.witnesses[label] = {"parameter": name, "first_gradient_abs_sum": magnitude}
                            break
                if label not in self.witnesses:
                    raise ValueError(f"no real nonzero gradient through {label}")

    def finish(self, model, optimizer, output):
        import numpy as np

        paddle = self.paddle
        samples = self.parameter_samples(model.named_parameters())
        final_parameters = {}
        for name, parameter in model.named_parameters():
            finite = bool(paddle.isfinite(parameter).all())
            if not finite:
                raise FloatingPointError(f"nonfinite final parameter: {name}")
            final_parameters[name] = {
                "finite": finite,
                "dtype": str(parameter.dtype),
                "sample_changed": not np.array_equal(self.initial_samples[name], samples[name]),
            }
        sample_changes = {name: float(np.max(np.abs(samples[name] - self.initial_samples[name]))) for name in samples}
        changes, update_witnesses = {}, {}
        for label, prefix in PATH_PREFIXES.items():
            candidates = [(name, delta) for name, delta in sample_changes.items() if name.startswith(prefix)]
            name, delta = max(candidates, key=lambda entry: entry[1])
            changes[label] = delta
            update_witnesses[label] = {"parameter": name, "sample_max_abs_change": delta}
        states = sorted(
            {str(value.dtype) for value in optimizer.state_dict().values() if isinstance(value, paddle.Tensor)}
        )
        if states != ["paddle.float32"]:
            raise ValueError("full-model AdamW tensor states must remain FP32")
        report = {
            "gradient_checks_enabled": self.verify_every_step,
            "gradient_count": self.gradient_count,
            "gradient_dtypes": sorted(self.gradient_dtypes),
            "gradient_checked_steps": self.checked_steps,
            "first_step_absent_gradient_parameters": self.absent,
            "parameter_dtypes": sorted({str(parameter.dtype) for parameter in model.parameters()}),
            "optimizer_state_dtypes": states,
            "parameters_changed": any(delta > 0 for delta in changes.values()),
            "updated_parameters_finite": True,
            "final_parameters": final_parameters,
            "parameter_check_scope": "all finite; first64 per parameter for updates",
            "path_gradient_witnesses": self.witnesses,
            "path_update_witnesses": update_witnesses,
            "watched_parameter_changes": changes,
            "sample_max_abs_parameter_changes": sample_changes,
            "path_updates_verified": all(delta > 0 for delta in changes.values()),
        }
        with output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if not report["path_updates_verified"]:
            raise ValueError(
                "positive learning rate did not update samples on every model path; see training-audit.json"
            )
        return report
