"""Gaze-supervised encoders (RoBERTa / mDeBERTa) with optional scanpath GRU + fixprop head."""
from transformers import AutoConfig

from gaze_mlm.model.gaze_mlm import GazeMLMOutput, GazeSupervisedMLMDeberta
from gaze_mlm.model.gaze_mlm_bert import GazeSupervisedMLMBert
from gaze_mlm.model.gaze_mlm_roberta import GazeSupervisedMLMRoberta
from gaze_mlm.model.scanpath_encoder import ScanpathEncoder, build_scanpath_one_hot

# model_type (del config.json del checkpoint/HF hub) → clase gaze
_GAZE_CLASSES = {
    "roberta": GazeSupervisedMLMRoberta,
    "xlm-roberta": GazeSupervisedMLMRoberta,
    "bert": GazeSupervisedMLMBert,
    "deberta-v2": GazeSupervisedMLMDeberta,
}


def get_gaze_model_class(model_name_or_path: str):
    """Resuelve la clase gaze correcta según el `model_type` del config.

    Funciona tanto para nombres del HF hub (bertin-project/bertin-roberta-base-spanish,
    microsoft/mdeberta-v3-base) como para directorios de checkpoints propios
    (result/expN_*), que guardan su config.json con el model_type original.
    """
    cfg = AutoConfig.from_pretrained(model_name_or_path)
    cls = _GAZE_CLASSES.get(cfg.model_type)
    if cls is None:
        raise ValueError(
            f"model_type '{cfg.model_type}' sin clase gaze registrada "
            f"({model_name_or_path}). Soportados: {sorted(_GAZE_CLASSES)}"
        )
    return cls


__all__ = [
    "GazeSupervisedMLMDeberta",
    "GazeSupervisedMLMRoberta",
    "GazeSupervisedMLMBert",
    "get_gaze_model_class",
    "GazeMLMOutput",
    "ScanpathEncoder",
    "build_scanpath_one_hot",
]
