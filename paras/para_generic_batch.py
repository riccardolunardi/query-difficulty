import os
import time
import json
import pickle
import argparse
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

from openai import OpenAI
from datasets import load_dataset

from utils.paraphrase import (
    parse_sentences,
    augment_dataset
)

from utils.prompts import (
    paraphrase_math_prompt_template
)

def create_batch_file(all_prompts, base_params, filename="batch_input.jsonl"):
    """Creates a .jsonl file for the OpenAI Batch API."""
    with open(filename, "w") as f:
        for i, prompt in enumerate(all_prompts):
            # Each line must have a custom_id to track results later
            request = {
                "custom_id": f"request-{i}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": base_params["model"],
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant that paraphrases problems accurately."},
                        {"role": "user", "content": prompt}
                    ],
                }
            }
            f.write(json.dumps(request) + "\n")
    return filename

def run_batch_job(client: OpenAI, file_path: str) -> str:
    """Uploads file and triggers the batch job."""
    # 1. Upload the file
    batch_input_file = client.files.create(
        file=open(file_path, "rb"),
        purpose="batch"
    )
    
    # 2. Create the batch
    batch_job = client.batches.create(
        input_file_id=batch_input_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h"
    )
    print(f"Batch Job Created: {batch_job.id}")
    return batch_job.id

def monitor_and_download(client: OpenAI, batch_id: str) -> list:
    """Wait for completion and retrieve results."""
    while True:
        status = client.batches.retrieve(batch_id)
        print(f"Status: {status.status}... ", end="\r")
        if status.status == "completed":
            break
        elif status.status in ["failed", "expired", "cancelled"]:
            raise Exception(f"Batch failed with status: {status.status}")
        time.sleep(30) # Check every 30 seconds

    # Download results
    file_response = client.files.content(status.output_file_id)
    results = [json.loads(line) for line in file_response.text.splitlines()]
    # Sort results by custom_id to maintain original order
    results.sort(key=lambda x: int(x['custom_id'].split('-')[1]))
    return results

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
        "--debug", 
        action="store_true", 
        help="Enable debug mode: process only the first five problems and save files with _debug suffix."
    )

    parser.add_argument("--output-dir", default="paras/data/gpt-5", help="Destination for AMC paraphrases and generation logs.")
    return parser.parse_args()


if __name__ == "__main__":
    
    # Load .env file
    load_dotenv()
    args = parse_arguments()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Connecting to OpenAI API with model {args.model}")
    # Expects OPENAI_API_KEY in environment variables
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY_PARA"))

    base_sampling_params = {
        "model": args.model
    }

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


    # 1. Prepare and Upload
    jsonl_filename = str(output_dir / f"batch_input{file_suffix}.jsonl")
    create_batch_file(all_prompts, base_sampling_params, jsonl_filename)
    
    # 2. Execute
    batch_id = run_batch_job(client, jsonl_filename)
    
    # 3. Wait and Retrieve (Note: In a real prod environment, you'd 
    #    save the batch_id and exit the script here, then run a separate 
    #    'downloader' script later).
    raw_responses = monitor_and_download(client, batch_id)

    # 4. Parse Results
    final_results = []
    for resp in raw_responses:
        content = resp['response']['body']['choices'][0]['message']['content']
        parsed, _ = parse_sentences(content)
        # Handle cases where parsing fails (No immediate retries in Batch API)
        final_results.append(parsed if len(parsed) == 10 else None)


    # Save raw results with suffix
    with open(output_dir / f"raw-paraphrase-generic{file_suffix}.pkl", "wb") as f:
        pickle.dump(final_results, f)

    amc_expanded_df = augment_dataset(amc_df, final_results, problem_col='problem')

    # Save expanded datasets with suffix
    amc_expanded_df.to_parquet(output_dir / f"amc_expanded{file_suffix}.parquet")
    
    print(f"Processing complete. Files saved with suffix '{file_suffix}'.")