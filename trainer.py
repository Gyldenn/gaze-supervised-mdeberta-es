"""
Custom Trainer for gaze-supervised MLM pre-training.

Differences from the default HF Trainer:
- Handles scanpath-specific inputs (fixation_token_pos, scanpath_lengths,
  fixprop_targets, fixprop_mask) that are not in the model's HF arg-parser.
- Computes component losses (standard MLM, scanpath MLM, fixation properties)
  separately in BOTH training and evaluation, logging each one individually.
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

COMPONENT_LOSS_NAMES = (
    "loss_mlm_standard",
    "loss_mlm_scanpath",
    "loss_fixprops",
)


class GazeMLMTrainer(Trainer):
    """Trainer for the two-/three-branch gaze-supervised MLM model."""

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

    # ── Training loop: per-component logging ──────────────────────────────

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Forward pass with scanpath inputs, accumulate per-component losses."""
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

        # Running sums so each log step reports the mean component loss.
        try:
            for name in COMPONENT_LOSS_NAMES:
                val = getattr(outputs, name, None)
                if val is not None:
                    self._track_running(name, val.detach())
        except Exception:
            pass

        if return_outputs:
            return loss, outputs
        return loss

    def _track_running(self, name: str, value: torch.Tensor):
        if not hasattr(self, "_train_loss_sums"):
            self._train_loss_sums = {}
            self._train_loss_counts = {}
        self._train_loss_sums[name] = (
            self._train_loss_sums.get(name, 0.0) + float(value.item())
        )
        self._train_loss_counts[name] = self._train_loss_counts.get(name, 0) + 1

    def log(self, logs: dict, *args, **kwargs):
        """Inject component-loss averages on each training logging step."""
        if hasattr(self, "_train_loss_sums") and self._train_loss_sums:
            for name, total in self._train_loss_sums.items():
                count = max(1, self._train_loss_counts.get(name, 1))
                logs[name] = total / count
            self._train_loss_sums = {}
            self._train_loss_counts = {}
        return super().log(logs, *args, **kwargs)

    # ── Evaluation loop: run ALL branches, track per-component eval losses ──

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Evaluate all branches (standard + scanpath + fixprops if attached).

        Returns outputs.loss_mlm_standard as the 'loss' metric so that
        eval_loss and eval_perplexity keep their usual semantics (standard
        MLM). Component losses are tracked via accumulators and surfaced in
        the metrics dict by `evaluate()`.
        """
        labels = inputs.pop("labels", None)
        sp_inputs = {k: inputs.pop(k, None) for k in SCANPATH_KEYS}

        with torch.no_grad():
            outputs = model(
                input_ids=inputs.get("input_ids"),
                attention_mask=inputs.get("attention_mask"),
                token_type_ids=inputs.get("token_type_ids"),
                labels=labels,
                **sp_inputs,
            )

        # Acumular component losses para el promedio de la época
        if not hasattr(self, "_eval_loss_sums"):
            self._eval_loss_sums = {}
            self._eval_loss_counts = {}
        for name in COMPONENT_LOSS_NAMES:
            val = getattr(outputs, name, None)
            if val is not None:
                self._eval_loss_sums[name] = (
                    self._eval_loss_sums.get(name, 0.0) + float(val.detach().item())
                )
                self._eval_loss_counts[name] = (
                    self._eval_loss_counts.get(name, 0) + 1
                )

        # La "loss" que HF usa para eval_loss/perplexity debe ser SOLO la estándar.
        standard_loss = outputs.loss_mlm_standard
        if standard_loss is None:
            standard_loss = outputs.loss  # fallback por las dudas

        if prediction_loss_only:
            return (standard_loss, None, None)
        return (standard_loss, outputs.logits, labels)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ):
        """Default eval + perplexity + per-component eval losses."""
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        # Perplexity from the standard MLM loss (eval_loss)
        loss_key = f"{metric_key_prefix}_loss"
        if loss_key in metrics:
            try:
                metrics[f"{metric_key_prefix}_perplexity"] = math.exp(metrics[loss_key])
            except OverflowError:
                metrics[f"{metric_key_prefix}_perplexity"] = float("inf")

        # Component-loss averages computed across the eval dataset
        if hasattr(self, "_eval_loss_sums"):
            for name, total in self._eval_loss_sums.items():
                count = max(1, self._eval_loss_counts.get(name, 1))
                metrics[f"{metric_key_prefix}_{name}"] = total / count
            self._eval_loss_sums = {}
            self._eval_loss_counts = {}

        return metrics
