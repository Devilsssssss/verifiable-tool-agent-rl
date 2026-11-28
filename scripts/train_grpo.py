from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from toolrl.chat_compat import add_response_schema, get_training_chat_template
from toolrl.environment import environment_class_for_contract
from toolrl.formatting import INPUT_FORMAT, sort_template_json
from toolrl.io import read_jsonl
from toolrl.prompts import (
    INPUT_CONTRACTS,
    LEGACY_INPUT_CONTRACT,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="GRPO for a stateful retail tool agent")
    parser.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument(
        "--reward-mode", choices=("sparse", "shaped", "strict_shaped", "state_shaped"), required=True
    )
    parser.add_argument("--train", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--train-sampling-strategy")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--generation-batch-size", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--input-contract", choices=INPUT_CONTRACTS, default=LEGACY_INPUT_CONTRACT
    )
    args = parser.parse_args()
    if args.max_steps < 1 or args.num_generations < 2:
        raise ValueError("require positive max_steps and at least two generations")

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    train_path = args.train or ROOT / f"data/generated/grpo_train_{args.reward_mode}.jsonl"
    rows = read_jsonl(train_path)
    if args.max_train_samples is not None:
        rows = rows[: args.max_train_samples]
    dataset = Dataset.from_list(rows)
    row_contracts = {row.get("input_contract", LEGACY_INPUT_CONTRACT) for row in rows}
    if row_contracts != {args.input_contract}:
        raise ValueError(
            f"training rows use input contracts {sorted(row_contracts)}, "
            f"but --input-contract is {args.input_contract}"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer = add_response_schema(tokenizer)
    patched_template = get_training_chat_template(tokenizer, required=True)
    if patched_template is not None:
        tokenizer.chat_template = patched_template
    sort_template_json(tokenizer)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base_model, str(args.sft_adapter), is_trainable=True)
    model.config.use_cache = False
    config = GRPOConfig(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        generation_batch_size=args.generation_batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_tool_calling_iterations=8,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        loss_type="dapo",
        scale_rewards="group",
        mask_truncated_completions=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        logging_steps=1,
        save_steps=25,
        save_only_model=True,
        report_to="none",
        seed=args.seed,
        use_vllm=False,
        **({"train_sampling_strategy": args.train_sampling_strategy} if args.train_sampling_strategy else {}),
    )
    trainer = GRPOTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        environment_factory=environment_class_for_contract(args.input_contract),
    )
    initial_lora = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_" in n}
    result = trainer.train()
    trainer.save_model(str(args.output_dir))
    trainer.state.save_to_json(str(args.output_dir / "trainer_state.json"))
    tokenizer.save_pretrained(args.output_dir)
    manifest = {
        "stage": "grpo",
        "base_model": args.model_id,
        "sft_adapter": str(args.sft_adapter),
        "reward_mode": args.reward_mode,
        "scoring_protocol": next(
            (row.get("scoring_protocol") for row in rows if row.get("scoring_protocol")),
            "strict-v2-target-inspection",
        ),
        "train_samples": len(dataset),
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "num_generations": args.num_generations,
        "generation_batch_size": args.generation_batch_size,
        "max_completion_length": args.max_completion_length,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "input_format": INPUT_FORMAT,
        "input_contract": args.input_contract,
        "train_path": str(train_path),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "sft_adapter_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(args.sft_adapter.glob("adapter*"))
            if path.is_file()
        },
        "optimizer_steps": trainer.state.global_step,
        "train_metrics": result.metrics,
        "gradient_accumulation": args.gradient_accumulation,
        "max_tool_calling_iterations": 8,
        "beta": args.beta,
        "train_sampling_strategy": args.train_sampling_strategy,
        "lora_weight_delta_l2": sum(float((p.detach().cpu() - initial_lora[n]).square().sum()) for n, p in model.named_parameters() if n in initial_lora) ** 0.5,
        "nonzero_reward_std_steps": sum(float(row.get("reward_std", 0) or 0) > 0 for row in trainer.state.log_history),
        "total_logged_steps": len(trainer.state.log_history),
        "mean_reward_std": sum(float(row.get("reward_std", 0) or 0) for row in trainer.state.log_history) / max(1, len(trainer.state.log_history)),
        "mean_grad_norm": sum(float(row.get("grad_norm", 0) or 0) for row in trainer.state.log_history) / max(1, len(trainer.state.log_history)),
        "log_history_keys": sorted({key for row in trainer.state.log_history for key in row}),
        "loss_type": "dapo",
        "scale_rewards": "group",
        "mask_truncated_completions": True,
        "libraries": {
            name: version(name)
            for name in ("torch", "transformers", "trl", "datasets", "peft", "pyarrow")
        },
    }
    (args.output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
