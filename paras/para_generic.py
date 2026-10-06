import os
import pickle
import argparse
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

from openai import OpenAI
from datasets import load_dataset

from utils.paraphrase import (
    generate_with_retries,
    parse_sentences,
    augment_dataset
)

from utils.prompts import (
    paraphrase_math_prompt_template
)

# Load .env file
load_dotenv()

# Argument Parsing
def parse_arguments():
    parser = argparse.ArgumentParser(description="Paraphrase datasets using LLM.")
    
    parser.add_argument(
        "--model", 
        type=str, 
        default="gpt-5-2025-08-07",
        help="Name of the model to use."
    )
    parser.add_argument(
        "--provider", 
        type=str, 
        choices=["local", "openai"], 
        default="openai",
        help="Backend provider: 'local' (localhost:8000) or 'openai' (default API)."
    )
    parser.add_argument(
        "--debug", 
        action="store_true", 
        help="Enable debug mode: process only the first five problems and save files with _debug suffix."
    )

    parser.add_argument("--output-dir", default="paras/data/gpt-5", help="Destination for AMC paraphrases and generation logs.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Client Setup
    if args.provider == "local":
        print(f"Connecting to Local vLLM at http://localhost:8000/v1 with model {args.model}")
        client = OpenAI(
            base_url="http://localhost:8000/v1",
            api_key="EMPTY"
        )
    else:
        print(f"Connecting to OpenAI API with model {args.model}")
        # Expects OPENAI_API_KEY in environment variables
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY_PARA"))

    base_sampling_params = {
        "temperature": 0,
        "max_tokens": 4096,
        "model": args.model
    }

    # Manual corrections
    if "gpt" in args.model.lower():
        del base_sampling_params["max_tokens"]
        del base_sampling_params["temperature"]

    # Data Loading
    amc = load_dataset("furonghuang-lab/Easy2Hard-Bench", "E2H-AMC", cache_dir=os.getenv("HF_DATASETS_CACHE"))

    amc_train = amc["train"].to_pandas()
    amc_eval = amc["eval"].to_pandas()

    assert (amc_train.columns == amc_eval.columns).all()

    # Merge them together, and add a column to identify the split
    amc_train["split"] = "train"
    amc_eval["split"] = "eval"

    amc_df = pd.concat([amc_train, amc_eval], ignore_index=True)



    # --- DEBUG MODE HANDLING ---
    file_suffix = ""
    max_retries = 10
    if args.debug:
        debug_limit = 5
        print("\n!!! DEBUG MODE ENABLED: Processing only the first five problems !!!\n")
        file_suffix = "_debug"
        
        amc_df = amc_df.iloc[:debug_limit]
        max_retries = 2

    # Generate Prompts
    amc_prompts = [paraphrase_math_prompt_template.format(question=problem) for problem in amc_df["problem"].tolist()]

    total_prompts = len(amc_prompts)
    all_prompts = amc_prompts
    print(f"Total prompts to process: {total_prompts}")


    final_results, retry_counts, audit_logs = generate_with_retries(
        client, all_prompts, base_sampling_params, parse_sentences,
        expected_count=10, max_retries=max_retries,
        base_temp=0.01, temp_inc=0.03
    )

    # Save raw results with suffix
    with open(output_dir / f"raw-paraphrase-generic{file_suffix}.pkl", "wb") as f:
        pickle.dump(final_results, f)

    with open(output_dir / f"retry-counts-generic{file_suffix}.pkl", "wb") as f:
        pickle.dump(retry_counts, f)

    with open(output_dir / f"audit-logs-generic{file_suffix}.pkl", "wb") as f:
        pickle.dump(audit_logs, f)

    amc_expanded_df = augment_dataset(amc_df, final_results, retry_counts, problem_col='problem')

    # Save expanded datasets with suffix
    amc_expanded_df.to_parquet(output_dir / f"amc_expanded{file_suffix}.parquet")
    
    print(f"Processing complete. Files saved with suffix '{file_suffix}'.")
