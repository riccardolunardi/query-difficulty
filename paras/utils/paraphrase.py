
import re
import copy
import pandas as pd

from tqdm import tqdm
from openai import OpenAI

def parse_sentences(text):
    r"""
    Parses sentences while ignoring decimals (e.g., 0.20, 4.5).
    
    Regex Explanation:
    (?:^|\n)    -> Must be at the start of the string OR after a newline
    \s* -> Allow optional indentation spaces
    (\d+)       -> Capture the Number (Group 1)
    \.          -> Literal Dot
    (?!\d)      -> NEGATIVE LOOKAHEAD: The next char MUST NOT be a digit. 
                   This prevents splitting on "0.20" or "4.5".
    """
    
    # 1. THE SPLIT
    # This splits the text only when a number is found at the start of a line
    # AND is not part of a decimal number.
    pattern = r'(?:^|\n)\s*([1-9]|10)\.(?!\d)'
    tokens = re.split(pattern, text)

    parsed_array = []
    errors = []
    
    # tokens[0] is everything before "1." (likely empty or headers)
    if tokens[0].strip():
        # You might want to ignore "---" or titles, but let's log it just in case.
        pass 

    expected_number = 1
    
    # Loop starts at 1 because tokens[0] is the pre-text
    # usage: range(start, stop, step) -> Step 2 because split keeps the delimiter
    for i in range(1, len(tokens), 2):
        num_str = tokens[i]
        content_raw = tokens[i+1] if i+1 < len(tokens) else ""
        
        current_number = int(num_str)
        clean_content = content_raw.strip()
        
        # --- VALIDATION ---
        
        # 1. Sequence Check
        # If the regex accidentally matched "2023." inside a text, this will likely trigger 
        # because the number won't match the expected sequence (e.g., 1, 2, 2023...)
        if current_number != expected_number:
            errors.append(f"Sequence Error: Expected {expected_number}, but found {current_number}. (Check context around: '{clean_content[:30]}...')")
            expected_number = current_number

        parsed_array.append(clean_content)
        expected_number += 1

    return parsed_array, errors



def generate_with_retries(client: OpenAI, all_prompts, sampling_params_dict, parse_func, 
                          expected_count=10, max_retries=10, 
                          base_temp=0.01, temp_inc=0.03, 
                          batch_size=None):
    """
    Args:
        batch_size (int, optional): If set, splits the pending prompts into smaller 
                                    chunks for each API call. Default is None (process all at once).
    """
    
    final_results = [None] * len(all_prompts)
    retry_counts = [0] * len(all_prompts)
    audit_logs = []
    is_local = "openai" not in client.base_url.host

    if not is_local:
        print("Warning: Using OpenAI API may incur costs. Monitor your usage accordingly.")
        print("Setting batch_size to 1 for API calls.")
        batch_size = 1
    
    pending_indices = list(range(len(all_prompts)))
    current_temperature = base_temp

    for attempt in range(max_retries + 1):
        if not pending_indices:
            print("Success: All prompts generated valid responses.")
            break
        
        print(f"Attempt {attempt}: Processing {len(pending_indices)} prompts (Temp: {current_temperature:.2f})...")

        # Configure parameters for this attempt
        current_params = copy.deepcopy(sampling_params_dict)
        if is_local:
            current_params["temperature"] = current_temperature
            n_candidates = 1 if attempt == 0 else 5
            current_params["n"] = n_candidates
        else:
            n_candidates = 1

        next_pending_indices = []

        # --- BATCHING LOGIC START ---
        # If batch_size is None, we just take the length of pending_indices (one big batch)
        # Otherwise, we use the provided integer.
        current_batch_size = batch_size if batch_size is not None else len(pending_indices)

        # Iterate over pending_indices in chunks
        for chunk_start in tqdm(range(0, len(pending_indices), current_batch_size), desc="Processing Batches", total=(len(pending_indices) + current_batch_size - 1) // current_batch_size):
            chunk_indices = pending_indices[chunk_start : chunk_start + current_batch_size]
            chunk_prompts = [all_prompts[i] for i in chunk_indices]

            # Call API for this specific chunk
            if is_local:
                response = client.completions.create(
                    prompt=chunk_prompts,
                    **current_params
                )
            else:
                response = client.chat.completions.create(
                    messages=[{"role": "system", "content": "You are a helpful assistant that paraphrases problems accurately."}] + [{"role": "user", "content": prompt} for prompt in chunk_prompts],
                    **current_params
                )

            # Process the response for this chunk
            # The logic inside here works exactly as before, but mapped to the chunk
            for i, original_idx in enumerate(chunk_indices):
                
                # Calculate slice within THIS chunk's response
                start_idx = i * n_candidates
                end_idx = start_idx + n_candidates
                relevant_choices = response.choices[start_idx:end_idx]
                
                if is_local:
                    candidates = [c.text for c in relevant_choices]
                else:
                    candidates = [c.message.content.strip() for c in relevant_choices]

                # Audit logging
                audit_logs.append({
                    "attempt": attempt,
                    "original_index": original_idx,
                    "prompt": all_prompts[original_idx],
                    "generated_texts": candidates
                })

                found_valid = False
                
                # Validation Logic
                for text_candidate in candidates:
                    parsed_array, errors = parse_func(text_candidate)
                    # Clean empty strings if necessary
                    if parsed_array:
                        parsed_array = [item for item in parsed_array if isinstance(item, str) and item.strip() != ""]

                    if len(parsed_array) == expected_count:
                        final_results[original_idx] = parsed_array
                        found_valid = True
                        break 
                
                if not found_valid:
                    retry_counts[original_idx] += 1
                    next_pending_indices.append(original_idx)
        
        # --- BATCHING LOGIC END ---

        pending_indices = next_pending_indices
        current_temperature += temp_inc

    if pending_indices:
        print(f"Warning: Failed to generate valid answers for {len(pending_indices)} prompts.")
    
    return final_results, retry_counts, audit_logs

def augment_dataset(df, final_results, retry_counts=[], 
                    problem_col='problem', 
                    variant_col='variant', 
                    attempt_col='attempt'):
    """
    Expands a dataset by adding paraphrases as new rows.
    
    Args:
        df (pd.DataFrame): The original dataframe (e.g., amc_train).
        final_results (list): List of lists containing the paraphrases (aligned with df).
        retry_counts (list): List of integers representing retry counts (aligned with df).
        problem_col (str): Name of the column containing the text to be replaced.
        variant_col (str): Name for the new variant index column.
        attempt_col (str): Name for the new attempt count column.
        
    Returns:
        pd.DataFrame: The expanded dataframe (11x size of input).
    """
    expanded_data = []
    
    # Ensure inputs are aligned
    if len(df) != len(final_results) or len(df) != len(retry_counts):
        print(f"Warning: Input lengths mismatch. DF: {len(df)}, Results: {len(final_results)}, Retries: {len(retry_counts)}")

    # Iterate through the original dataframe
    # using enumerate to grab the corresponding results by index
    for idx, (_, row) in enumerate(df.iterrows()):
        
        # --- 1. Add Original Row (Variant 0) ---
        original_entry = row.to_dict()
        original_entry[variant_col] = 0
        original_entry[attempt_col] = 0 # Original requires 0 generation attempts
        expanded_data.append(original_entry)
        
        # --- 2. Add Paraphrases (Variants 1-N) ---
        # Check if we have valid results for this index
        if idx < len(final_results) and final_results[idx] is not None:
            paraphrases = final_results[idx]
            
            if retry_counts:
                current_attempts = retry_counts[idx]
            else:
                current_attempts = 0
            
            for i, para_text in enumerate(paraphrases):
                new_entry = row.to_dict()
                
                # Overwrite the text and add tracking info
                new_entry[problem_col] = para_text
                new_entry[variant_col] = i + 1
                new_entry[attempt_col] = current_attempts
                
                expanded_data.append(new_entry)

    # Create the final DataFrame
    expanded_df = pd.DataFrame(expanded_data)
    
    print(f"Expansion complete. Original rows: {len(df)} -> New rows: {len(expanded_df)}")
    return expanded_df
