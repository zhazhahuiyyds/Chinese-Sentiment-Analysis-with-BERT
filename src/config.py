from dataclasses import dataclass, field
from typing import Optional, Dict


@dataclass
class ProjectConfig:
    model_name: str = "outputs/wwm/best"
    num_labels: int = 3
    max_length: int = 256
    lr: float = 0.05
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    num_epochs: int = 3
    batch_size: int = 16
    gradient_accumulation: int = 1
    seed: int = 42
    output_dir: str = "outputs/wwm"
    dataset_dir: str = "data/sample"
    text_column: str = "text"
    label_column: str = "label"
    fp16: bool = False
    bf16: bool = False
    logging_steps: int = 50
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    metric_for_best_model: str = "f1"
    greater_is_better: bool = True
    load_best_model_at_end: bool = True
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None

    # Three-class naming
    id2label: Dict[int, str] = field(default_factory=lambda: {0: "负面", 1: "正面", 2: "中性"})
    label2id: Dict[str, int] = field(default_factory=lambda: {"负面": 0, "正面": 1, "中性": 2})

    # Tokenization options
    tokenize_by_word: bool = True
    segmenter: str = "jieba"

    # Simple tuning options
    tune: bool = False
    tune_trials: int = 6
    tune_max_epochs: int = 2
    tune_include_lr: bool = False


