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

import numpy as np
import torch
from transformers import Trainer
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
    """Trainer for the two-/three-branch gaze-supervised MLM model.

    Atributos opcionales (seteados desde train.py):
      - probe_evaluator: ProbeEvaluator | None — si está, cada evaluate() con
        prefix == probe_metric_prefix agrega `{prefix}_probe_score` (accuracy
        de un linear probe sobre embeddings congelados). Usado como
        metric_for_best_model.
      - probe_metric_prefix: str = "eval" — prefix en el que computar el probe.
    """

    probe_evaluator = None
    probe_metric_prefix = "eval"

    def _save_checkpoint(self, model, trial):
        """Guardar SOLO el mejor checkpoint, directo a output_dir (sin rotar
        checkpoint-NNN, ahorra disco: 1 copia de ~500MB en vez de una por save).

        Contrato transformers 5.x: `_determine_best_metric(metrics, trial)` ya
        corrió ANTES de esta llamada y, si este step es un nuevo best, dejó
        `state.best_global_step == state.global_step`. Si no lo es, no hay nada
        que guardar. (El override anterior esperaba `metrics=` en la firma —
        contrato de transformers 4.x — por lo que en 5.x nunca guardaba y el
        "best model" terminaba siendo el último step.)
        """
        if self.args.metric_for_best_model is not None:
            if self.state.best_global_step != self.state.global_step:
                return  # este step no es un nuevo best → no guardar

        output_dir = self.args.output_dir
        self.state.best_model_checkpoint = output_dir

        self.save_model(output_dir)
        if self.is_world_process_zero():
            # NO se guardan optimizer.pt/scheduler.pt: el best checkpoint es
            # para inferencia/eval, no para resumir training, y el estado del
            # optimizer (~1GB en fp32) duplicaría el footprint en disco.
            self.state.save_to_json(
                os.path.join(output_dir, "trainer_state.json")
            )
            logger.info(
                f"[best-checkpoint] step {self.state.global_step}: nuevo best "
                f"({self.args.metric_for_best_model}={self.state.best_metric}) "
                f"→ guardado en {output_dir}"
            )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Forward pass with scanpath inputs.

        Component running averages over training batches se acumulan SOLO si
        `track_running_components=True` (atributo del trainer, default False).
        Cuando el run usa `log_train_eval=True`, los componentes ya se miden
        via eval explícito sobre el train set al cierre del epoch — el running
        average es redundante y se desactiva para mantener el log_history
        limpio.
        """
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

        if getattr(self, "track_running_components", False):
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
        v = float(value.item())
        # Solo batches finitos: un único batch NaN/Inf (p.ej. overflow numérico
        # puntual) envenenaba el promedio del período entero.
        if not math.isfinite(v):
            return
        self._train_loss_sums[name] = self._train_loss_sums.get(name, 0.0) + v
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

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Evaluate all branches (standard + scanpath + fixprops if attached).

        Returns outputs.loss (la loss compuesta total: L_mlm_std + λ₁·L_scanpath
        + λ₂·L_fixprops) como métrica principal, para que `eval_loss` refleje
        la suma de los componentes activos. Las componentes individuales se
        acumulan por separado y se surface-ean en el dict de métricas en
        `evaluate()` (eval_loss_mlm_standard, eval_loss_mlm_scanpath, eval_loss_fixprops).

        `eval_perplexity` se calcula explícitamente a partir del componente
        estándar (loss_mlm_standard) — es la única "perplexity" que conserva
        sentido teórico (exp del CE estándar). Ver `evaluate()` abajo.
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

        if not hasattr(self, "_eval_loss_sums"):
            self._eval_loss_sums = {}
            self._eval_loss_counts = {}
        for name in COMPONENT_LOSS_NAMES:
            val = getattr(outputs, name, None)
            if val is not None:
                v = float(val.detach().item())
                # Promedio solo sobre batches finitos: antes un único batch NaN
                # (CE 0/0 o overflow fp16) propagaba NaN a TODA la métrica de
                # la pasada de eval (sum-poisoning) — ver resultados_sprint.md §1.
                if not math.isfinite(v):
                    continue
                self._eval_loss_sums[name] = (
                    self._eval_loss_sums.get(name, 0.0) + v
                )
                self._eval_loss_counts[name] = (
                    self._eval_loss_counts.get(name, 0) + 1
                )

        # `eval_loss` = loss compuesta (suma ponderada de los componentes activos).
        # Es lo que se usa para early stopping y best checkpoint.
        total_loss = outputs.loss
        if total_loss is None:
            total_loss = outputs.loss_mlm_standard

        # SIEMPRE descartamos logits/labels (preds=None). El Trainer, si no, los
        # acumula a lo largo de TODO el eval set para compute_metrics; con vocab
        # 250k de XLM-R eso es (N_eval × T × 250k) en fp32 → OOM (lo que mató a
        # exp3). No los usamos: las métricas salen de los componentes acumulados
        # en _eval_loss_sums + el probe. Equivale a prediction_loss_only=True.
        return (total_loss, None, None)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ):
        """Default eval + per-component eval losses + perplexity.

        Métricas reportadas:
          - eval_loss: loss compuesta total (suma ponderada de los componentes
            activos). Es la métrica principal — se usa para early stopping y
            best checkpoint.
          - eval_loss_mlm_standard, eval_loss_mlm_scanpath, eval_loss_fixprops:
            componentes individuales (sin ponderar por λ).
          - eval_perplexity: exp(eval_loss_mlm_standard). Es la perplexity
            "honesta" del MLM estándar — la única que mantiene interpretación
            teórica (exp de CE). NO es exp(eval_loss) porque eval_loss ya no
            es CE puro.
        """
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        # Surface-ear las componentes individuales primero
        component_keys_added = []
        if hasattr(self, "_eval_loss_sums"):
            for name, total in self._eval_loss_sums.items():
                count = max(1, self._eval_loss_counts.get(name, 1))
                key = f"{metric_key_prefix}_{name}"
                metrics[key] = total / count
                component_keys_added.append(key)
            self._eval_loss_sums = {}
            self._eval_loss_counts = {}

        # Perplexity desde la componente estándar (no desde el eval_loss compuesto).
        std_key = f"{metric_key_prefix}_loss_mlm_standard"
        if std_key in metrics:
            try:
                ppl_key = f"{metric_key_prefix}_perplexity"
                metrics[ppl_key] = math.exp(metrics[std_key])
                component_keys_added.append(ppl_key)
            except OverflowError:
                metrics[f"{metric_key_prefix}_perplexity"] = float("inf")

        # Linear-probe score (selección de best model alineada a downstream).
        # Solo en el prefix de selección para no computarlo dos veces cuando
        # eval_dataset es un dict (la recursión de HF llama evaluate() por
        # sub-dataset con prefixes eval_val/eval_train y después el outer).
        if (
            self.probe_evaluator is not None
            and metric_key_prefix == self.probe_metric_prefix
        ):
            probe_key = f"{metric_key_prefix}_probe_score"
            metrics[probe_key] = self.probe_evaluator.score(self.model)
            component_keys_added.append(probe_key)
            logger.info(
                f"[probe] step {self.state.global_step}: "
                f"{probe_key} = {metrics[probe_key]:.4f}"
            )
            # EarlyStoppingCallback evalúa metric_for_best_model en su
            # on_evaluate, que ya disparó DENTRO de super().evaluate() — antes
            # de que el probe exista en metrics (por eso loggea "early stopping
            # is disabled" y no cuenta). Re-disparamos SOLO los callbacks de
            # early stopping con las métricas ya enriquecidas; mutan
            # self.control.should_training_stop in-place.
            from transformers import EarlyStoppingCallback
            for cb in self.callback_handler.callbacks:
                if isinstance(cb, EarlyStoppingCallback):
                    cb.on_evaluate(self.args, self.state, self.control,
                                   metrics=metrics)

        # Backfill al log_history: super().evaluate() ya llamó self.log() con las
        # métricas BÁSICAS (eval_loss, eval_runtime, etc.) — sin nuestras componentes
        # individuales (eval_loss_mlm_standard, etc.). Agregamos las componentes
        # al último entry del log_history para que summary.py pueda graficarlas.
        # Esto no aplica a la rama dict-eval recursiva: en ese caso, el último
        # entry corresponde al sub-dataset que acabamos de evaluar.
        if component_keys_added and self.state.log_history:
            last_entry = self.state.log_history[-1]
            # Verificar que sea efectivamente el entry de eval que acabamos de crear
            # (debe tener metric_key_prefix_runtime, marca la eval).
            runtime_key = f"{metric_key_prefix}_runtime"
            if runtime_key in last_entry:
                for k in component_keys_added:
                    if k in metrics:
                        last_entry[k] = metrics[k]

        return metrics
