"""
Entry point for self-supervised gaze-supervised MLM pre-training of mDeBERTa.

Usage:
    python train.py  # uses defaults from config.py
    python train.py --mode 2 --lambda_scanpath 0.5 --lambda_fixprops 0.3
    python train.py --model_name microsoft/mdeberta-v3-base --num_epochs 20
"""
import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from datetime import datetime

import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    EarlyStoppingCallback,
    TrainingArguments,
)

from config import GazeMLMConfig
from dataset import ScanpathMLMCollator, ScanpathMLMDataset
from model import GazeSupervisedMLMDeberta
from trainer import GazeMLMTrainer
from utils import count_parameters, set_seed
from summary import write_training_summary

logger = logging.getLogger(__name__)


def parse_args() -> GazeMLMConfig:
    """CLI overrides for the GazeMLMConfig dataclass."""
    default = GazeMLMConfig()
    parser = argparse.ArgumentParser()
    for f, v in asdict(default).items():
        if isinstance(v, bool):
            parser.add_argument(f"--{f}", type=lambda x: x.lower() == "true", default=v)
        elif f == "fixprops_used":
            # Lista de nombres de medidas (strings), no floats
            parser.add_argument(f"--{f}", type=str, nargs="+", default=list(v) if v else None)
        elif f == "fixprop_weights":
            # None permitido; si se pasa, floats
            parser.add_argument(
                f"--{f}",
                type=float,
                nargs="+",
                default=list(v) if v else None,
            )
        elif isinstance(v, (tuple, list)):
            parser.add_argument(f"--{f}", type=float, nargs="+", default=list(v))
        elif v is None:
            parser.add_argument(f"--{f}", type=str, default=None)
        else:
            parser.add_argument(f"--{f}", type=type(v), default=v)
    ns = parser.parse_args()

    cfg = GazeMLMConfig(**vars(ns))
    if cfg.fixprops_used is not None and not isinstance(cfg.fixprops_used, tuple):
        cfg.fixprops_used = tuple(cfg.fixprops_used)
    if cfg.fixprop_weights is not None and not isinstance(cfg.fixprop_weights, tuple):
        cfg.fixprop_weights = tuple(cfg.fixprop_weights)
    return cfg


def main():
    cfg = parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )
    logger.info(f"Config: {cfg}")

    set_seed(cfg.seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    logger.info("Loading datasets...")
    ds_kwargs = dict(
        tokenizer=tokenizer,
        max_seq_length=cfg.max_seq_length,
        max_scanpath_length=cfg.max_scanpath_length,
        normalize_fixprops=cfg.normalize_fixprops,
        fixprops_used=cfg.fixprops_used,
    )
    train_dataset = ScanpathMLMDataset(data_path=cfg.train_file, **ds_kwargs)
    val_dataset = ScanpathMLMDataset(data_path=cfg.val_file, **ds_kwargs)
    test_dataset = None
    if cfg.test_file and os.path.exists(cfg.test_file):
        test_dataset = ScanpathMLMDataset(data_path=cfg.test_file, **ds_kwargs)

    num_fixprops = train_dataset.num_fixprops

    logger.info(f"Loading base model: {cfg.model_name}")
    hf_config = AutoConfig.from_pretrained(cfg.model_name)
    # Forzar fp32 — Trainer's fp16 grad-scaler requiere weights en fp32 al
    # inicio (transformers nuevos cargan en fp16 por default y rompe).
    model = GazeSupervisedMLMDeberta.from_pretrained(
        cfg.model_name,
        config=hf_config,
        mode=cfg.mode,
        lambda_scanpath=cfg.lambda_scanpath,
        lambda_fixprops=cfg.lambda_fixprops,
        num_fixprops=num_fixprops,
        fixprop_weights=cfg.fixprop_weights,
        torch_dtype=torch.float32,
    )
    # mode == 0: baseline MLM puro, sin scanpath ni fixprops
    # mode == 1: MLM + rama scanpath
    # mode == 2: MLM + rama scanpath + cabeza fixprops
    if cfg.mode >= 1:
        model.add_scanpath_module(dropout=cfg.gru_dropout)
        logger.info(f"Mode {cfg.mode}: scanpath module attached")
    if cfg.mode == 2:
        model.add_fixprop_head()
        logger.info("Mode 2: fixation-property head added")
    logger.info(f"Trainable params: {count_parameters(model):,}")

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        eval_strategy=cfg.eval_strategy,
        save_strategy=cfg.save_strategy,
        load_best_model_at_end=True,
        metric_for_best_model="perplexity",
        greater_is_better=False,
        logging_steps=cfg.logging_steps,
        seed=cfg.seed,
        remove_unused_columns=False,
        report_to="none",
    )

    data_collator = ScanpathMLMCollator(
        tokenizer=tokenizer, mlm_probability=cfg.mlm_probability
    )

    callbacks = []
    if cfg.early_stopping_patience and cfg.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)
        )

    trainer = GazeMLMTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    logger.info("*** Training ***")
    train_result = trainer.train()
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_model()

    logger.info("*** Evaluating on validation ***")
    val_metrics = trainer.evaluate()
    val_metrics["eval_samples"] = len(val_dataset)
    trainer.log_metrics("eval", val_metrics)
    trainer.save_metrics("eval", val_metrics)

    test_metrics = None
    if test_dataset is not None:
        logger.info("*** Evaluating on test ***")
        test_metrics = trainer.evaluate(
            eval_dataset=test_dataset, metric_key_prefix="test"
        )
        test_metrics["test_samples"] = len(test_dataset)
        trainer.log_metrics("test", test_metrics)
        trainer.save_metrics("test", test_metrics)

    # ── Resumen final: curvas de loss + summary.txt + mejor modelo ──
    logger.info("*** Writing training summary ***")
    write_training_summary(
        output_dir=cfg.output_dir,
        cfg=cfg,
        trainer=trainer,
        train_metrics=metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
    logger.info(f"Summary saved to {cfg.output_dir}/")


if __name__ == "__main__":
    main()
