"""
Custom Trainer for gaze-supervised MLM pre-training.

Differences from the default HF Trainer:
- Handles scanpath-specific inputs (fixation_token_pos, scanpath_lengths,
  fixprop_targets, fixprop_mask) that are not in the model's HF arg-parser.
- Computes component losses (standard MLM, scanpath MLM, fixation properties)
  and logs each one separately.
- Reports perplexity on the validation set (exp of the standard MLM loss).
- Saves only the best-val-perplexity checkpoint.
"""
import math
import os
import warnings
from typing import Optional

import numpy as np
import torch
from transformers import Trainer
from transformers.trainer_pt_utils import reissue_pt_warnings
from transformers.utils import logging

logger = logging.get_logger(__name__)


SCANPATH_KEYS = (
    "fixation_token_pos",
    "scanpath_lengths",
    "fixprop_targets",
    "fixprop_mask",
)


class GazeMLMTrainer(Trainer):
    """Trainer for the two-branch gaze-supervised MLM model."""

    def _save_checkpoint(self, model, trial, metrics=None):
        """Only save the best-val checkpoint."""
        if metrics is not None and self.args.metric_for_best_model is not None:
            metric_to_check = self.args.metric_for_best_model
            if not metric_to_check.startswith("eval_"):
                metric_to_check = f"eval_{metric_to_check}"
            metric_value = metrics.get(metric_to_check)
            if metric_value is None:
                return

            operator = np.greater if self.args.greater_is_better else np.less
            if (
                self.state.best_metric is None
                or self.state.best_model_checkpoint is None
                or operator(metric_value, self.state.best_metric)
            ):
                output_dir = self.args.output_dir
                self.state.best_metric = metric_value
                self.state.best_model_checkpoint = output_dir

                self.save_model(output_dir)
                if self.is_world_process_zero():
                    torch.save(
                        self.optimizer.state_dict(),
                        os.path.join(output_dir, "optimizer.pt"),
                    )
                    with warnings.catch_warnings(record=True) as caught:
                        torch.save(
                            self.lr_scheduler.state_dict(),
                            os.path.join(output_dir, "scheduler.pt"),
                        )
                    reissue_pt_warnings(caught)
                    self.state.save_to_json(
                        os.path.join(output_dir, "trainer_state.json")
                    )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Forward pass with scanpath inputs, log per-component losses."""
        labels = inputs.pop("labels", None)
        sp_inputs = {k: inputs.pop(k, None) for k in SCANPATH_KEYS}

        outputs = model(
            input_ids=inputs.get("input_ids"),
            attention_mask=inputs.get("attention_mask"),
            token_type_ids=inputs.get("token_type_ids"),
            labels=labels,
            **sp_inputs,
        )

        loss = outputs.loss

        # Log component losses. Use running sums so periodic logs show the average
        # component losses across the logging interval.
        try:
            if getattr(outputs, "loss_mlm_standard", None) is not None:
                self._log_running("loss_mlm_standard", outputs.loss_mlm_standard.detach())
            if getattr(outputs, "loss_mlm_scanpath", None) is not None:
                self._log_running("loss_mlm_scanpath", outputs.loss_mlm_scanpath.detach())
            if getattr(outputs, "loss_fixprops", None) is not None:
                self._log_running("loss_fixprops", outputs.loss_fixprops.detach())
        except Exception:
            pass

        if return_outputs:
            return loss, outputs
        return loss

    def _log_running(self, name: str, value: torch.Tensor):
        if not hasattr(self, "_component_loss_sums"):
            self._component_loss_sums = {}
            self._component_loss_counts = {}
        self._component_loss_sums[name] = (
            self._component_loss_sums.get(name, 0.0) + float(value.item())
        )
        self._component_loss_counts[name] = self._component_loss_counts.get(name, 0) + 1

    def log(self, logs: dict, *args, **kwargs):
        """Inject component-loss averages on each logging step."""
        if hasattr(self, "_component_loss_sums") and self._component_loss_sums:
            for name, total in self._component_loss_sums.items():
                count = max(1, self._component_loss_counts.get(name, 1))
                logs[name] = total / count
            self._component_loss_sums = {}
            self._component_loss_counts = {}
        return super().log(logs, *args, **kwargs)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Evaluate only the standard branch (drop scanpath inputs)."""
        labels = inputs.pop("labels", None)
        for k in SCANPATH_KEYS:
            inputs.pop(k, None)

        with torch.no_grad():
            outputs = model(
                input_ids=inputs.get("input_ids"),
                attention_mask=inputs.get("attention_mask"),
                token_type_ids=inputs.get("token_type_ids"),
                labels=labels,
            )

        loss = outputs.loss
        if prediction_loss_only:
            return (loss, None, None)
        return (loss, outputs.logits, labels)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ):
        """Default eval + add perplexity = exp(standard MLM loss)."""
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        loss_key = f"{metric_key_prefix}_loss"
        if loss_key in metrics:
            try:
                metrics[f"{metric_key_prefix}_perplexity"] = math.exp(metrics[loss_key])
            except OverflowError:
                metrics[f"{metric_key_prefix}_perplexity"] = float("inf")
        return metrics
