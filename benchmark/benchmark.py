import os
import sys
from dotenv import load_dotenv
from vllm import SamplingParams
load_dotenv(override=True)

vllm_debug_arguments = {}
if "debugpy" in sys.modules:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    vllm_debug_arguments = {
        "enforce_eager": True
    }

import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import pandas as pd


_amc_template = (
    "Please take your time to thoroughly analyze and solve the following high-school math competition "
    "problem step by step. Your approach should be detailed, ensuring that each step of your reasoning "
    "is clearly explained to minimize errors and maximize understanding.\n"
    "[PROBLEM_START]\n"
    "{question}\n"
    "[PROBLEM_END]\n"
    "While solving, consider all possible scenarios and subtleties involved in the problem. Each "
    "step should build upon the previous one logically, leading to a cohesive solution.\n"
    "Once you arrive at the solution, please present the final answer enclosed in \" \". Ensure the "
    "answer is displayed using appropriate LaTeX formatting to maintain mathematical precision "
    "and clarity."
)

PROMPTS = {
    "AMC": _amc_template,
    "default": "{question}",
}

def load_data(dataset_path: str, question_column: str) -> pd.DataFrame:
    """
    Load dataset from file or HuggingFace hub.
    
    Args:
        dataset_path: Path to local file or HuggingFace dataset name
        question_column: Name of the column containing questions
    
    Returns:
        DataFrame with the dataset
    """
    # Try loading as local file first
    if Path(dataset_path).exists():
        df = pd.read_parquet(dataset_path)
    else:
        raise ValueError(f"Dataset path '{dataset_path}' does not exist locally.")
    
    if question_column not in df.columns:
        raise ValueError(f"Column '{question_column}' not found in dataset. Available columns: {df.columns.tolist()}")
    
    return df

def prepare_prompts(df: pd.DataFrame, question_column: str, prompt_template: str = None) -> List[str]:
    """
    Prepare prompts from dataset.
    
    Args:
        df: DataFrame with questions
        question_column: Name of the column containing questions
        prompt_template: Template for formatting prompts (use {question} as placeholder)
    
    Returns:
        List of formatted prompts
    """
    if prompt_template is None:
        # Default: just use the question as-is
        prompts = df[question_column].tolist()
    else:
        # Apply template
        prompts = [prompt_template.format(question=q) for q in df[question_column]]
    
    return prompts

def run_benchmark(
    model_name: str,
    dataset_path: str,
    question_column: str,
    max_model_len: int,
    prompt_template: str = None,
    output_folder: str = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    debug: bool = False,
    self_consistency: int = None,
    seed: int = 1234,
) -> Dict[str, Any]:
    """
    Run benchmark on dataset using vLLM.
    
    Args:
        model_name: Name or path of the model
        dataset_path: Path to dataset file or HuggingFace dataset name
        question_column: Name of the column containing questions
        max_model_len: Maximum model context length
        prompt_template: Optional template for formatting prompts
        output_folder: Optional folder to save results (filename auto-generated)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate per prompt
        debug: If True, sample only 10 rows from the dataset
        self_consistency: Number of samples for self-consistency (default: None, disabled)
        seed: Random seed for self-consistency sampling (default: 1234)
    
    Returns:
        Dictionary with benchmark results
    """
    print(f"Loading dataset from: {dataset_path}")
    df = load_data(dataset_path, question_column)
    
    if debug:
        print("DEBUG MODE: Sampling 10 rows from dataset")
        df = df.sample(n=min(10, len(df)), random_state=42)
    
    print(f"Loaded {len(df)} examples")
    
    print(f"Preparing prompts...")
    prompts = prepare_prompts(df, question_column, prompt_template)
    
    print("Setting up max_num_batched_tokens...")
    max_num_batched_tokens = 32768
    if "gemma" in model_name.lower() or "mistral" in model_name.lower():
        max_num_batched_tokens = 2048
    elif "qwen" in model_name.lower():
        max_num_batched_tokens = 8192

    if "gemma" in model_name.lower():
        print("Applying Gemma-2 FA bug workaround")
        vllm_debug_arguments["attention_backend"] = "TRITON_ATTN"

    print(f"Initializing vLLM with model: {model_name}")
    llm = LLM(
        model=model_name,
        max_model_len=max_model_len,
        trust_remote_code=True,
        enable_prefix_caching=False,
        # max_num_seqs=1024,
        # max_num_batched_tokens=max_num_batched_tokens,
        tensor_parallel_size=2,
        # gpu_memory_utilization=0.96,
        **vllm_debug_arguments,
    )
    
    sampling_params_kwargs = {
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if self_consistency:
        sampling_params_kwargs.update({
            "n": self_consistency,
            "top_p": 0.95,
            "top_k": -1,
            "seed": seed
        })
        print(f"Self-consistency enabled: n={self_consistency}, temperature=0.7, top_p=0.95, seed={seed}")

    sampling_params = SamplingParams(
        **(sampling_params_kwargs)
    )
    
    print(f"Running inference on {len(prompts)} prompts...")
    start_time = time.time()
    
    outputs = llm.generate(prompts, sampling_params)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # Extract generated texts
    if self_consistency:
        # Each output has n generated texts (list of lists)
        generated_texts = [[out.text for out in output.outputs] for output in outputs]
    else:
        generated_texts = [output.outputs[0].text for output in outputs]
    
    # Calculate statistics
    total_tokens_generated = sum(
        sum(len(out.token_ids) for out in output.outputs) for output in outputs
    )
    avg_tokens_per_output = total_tokens_generated / (len(outputs) * (self_consistency or 1))
    throughput = len(outputs) / total_time
    tokens_per_second = total_tokens_generated / total_time
    
    results = {
        "model_name": model_name,
        "dataset_path": dataset_path,
        "num_examples": len(prompts),
        "total_time_seconds": total_time,
        "throughput_examples_per_second": throughput,
        "total_tokens_generated": total_tokens_generated,
        "avg_tokens_per_output": avg_tokens_per_output,
        "tokens_per_second": tokens_per_second,
        "max_model_len": max_model_len,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if self_consistency:
        results["self_consistency_n"] = self_consistency
        results["self_consistency_seed"] = seed
        results["self_consistency_top_p"] = 0.95
        results["self_consistency_top_k"] = -1
    
    print("\n" + "="*50)
    print("BENCHMARK RESULTS")
    print("="*50)
    for key, value in results.items():
        print(f"{key}: {value}")
    print("="*50 + "\n")
    
    # Generate output path from output folder or default
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_safe_name = model_name.replace("/", "_").replace("-", "_")
    dataset_name = Path(dataset_path).stem
    debug_suffix = "_debug" if debug else ""
    sc_suffix = f"_sc{self_consistency}" if self_consistency else ""
    
    if output_folder:
        output_dir = Path(output_folder)
    else:
        output_dir = Path("benchmark/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / f"{model_safe_name}_{dataset_name}{sc_suffix}{debug_suffix}_{timestamp}.parquet"
    output_df = df.copy()
    output_df['generated_text'] = generated_texts
    
    output_df.to_parquet(output_file, index=False)
    
    print(f"Results saved to: {output_file}")
    
    # Save benchmark stats
    stats_path = output_dir / f"{output_file.stem}{debug_suffix}_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Stats saved to: {stats_path}")
    
    return results

def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark models on datasets using vLLM",
    )
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name or path (HuggingFace model or local path)"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to dataset file (Parquet)"
    )
    
    parser.add_argument(
        "--question-column",
        type=str,
        required=True,
        help="Name of the column containing questions/prompts"
    )
    
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum model context length"
    )
    
    parser.add_argument(
        "--prompt-template",
        type=str,
        default=None,
        help=f"Template for formatting prompts. Use {{question}} as placeholder for the question. Can be a key from PROMPTS dict: {list(PROMPTS.keys())} or a custom template string."
    )
    
    parser.add_argument(
        "--output-folder",
        type=str,
        default=None,
        help="Folder to save results (filename will be auto-generated based on model name and timestamp). If not provided, defaults to 'benchmark/results/'."
    )
    
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0)"
    )
    
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum tokens to generate per prompt (default: 8192)"
    )
    
    parser.add_argument(
        "--self-consistency",
        type=int,
        default=None,
        help="Number of samples for self-consistency decoding. When set, uses temperature=0.7, top_p=0.95, top_k=-1. (default: None, disabled)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for self-consistency sampling (default: 1234)"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: sample only 10 rows from the dataset"
    )
    
    args = parser.parse_args()

    return args

def main(args):

    # Handle prompt template - check if it's a key in PROMPTS
    prompt_template = args.prompt_template
    if prompt_template and prompt_template in PROMPTS:
        prompt_template = PROMPTS[prompt_template]
        print(f"Using prompt template: {prompt_template}")
    
    run_benchmark(
        model_name=args.model,
        dataset_path=args.dataset,
        question_column=args.question_column,
        max_model_len=args.max_model_len,
        prompt_template=prompt_template,
        output_folder=args.output_folder,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        debug=args.debug,
        self_consistency=args.self_consistency,
        seed=args.seed,
    )


if __name__ == "__main__":
    from vllm import LLM, SamplingParams

    args = parse_args()

    # Gemma-2 FA bug: https://github.com/vllm-project/vllm/issues/25502
    if "gemma-2" in args.model.lower():
        print("Setting VLLM_FLASH_ATTN_VERSION=2 to workaround Gemma-2 FA bug")
        os.environ["VLLM_FLASH_ATTN_VERSION"] = "2"
    
    main(args)