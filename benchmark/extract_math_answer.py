import os
import argparse
from pathlib import Path
import pandas as pd

from vllm import LLM
from vllm.sampling_params import SamplingParams

from xfinder.eval import Evaluator
from xfinder.modules.answer_extractor import Extractor
from xfinder.modules.answer_comparator import Comparator

class EvaluatorVLLM(Evaluator):
    def __init__(self, model):
        self.extractor = Extractor(
            model_name=model_name,
            inference_mode="api",
            model_path_or_url="",
            temperature=0,
            max_tokens=100,
        )

        self.comparator = Comparator()
        self.llm: LLM = model

    def evaluate_items(self, items):
        input_prompts = []
        for item in items:
            # cut the llm_output to the last 3000 characters to avoid exceeding token limits
            if len(item["llm_output"]) > 3000:
                item["llm_output"] = item["llm_output"][-3000:]

            formatted_query = f'Question: """{item["question"]}"""\n\nOutput sentences: """{item["llm_output"]}"""\n\nAnswer range: {item["standard_answer_range"]}\n\nKey extracted answer: '
            input_prompts.append(formatted_query)

        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=100,
        )

        extracted_answers = self.llm.generate(prompts=input_prompts, sampling_params=sampling_params)

        evaluations = []
        for i, item in enumerate(items):
            extracted_answer = extracted_answers[i].outputs[0].text.strip()
            evaluation_result = self.comparator.compare(
                (item['key_answer_type'], item['standard_answer_range'], extracted_answer, item['correct_answer'])
            )
            evaluations.append(evaluation_result)

        return evaluations

def process_row(row):
    question_text = row['problem']
    answer_text = row['answer']
    key_answer_type = "math"
    standard_answer_range = "a(n) number / set / vector / matrix / interval / expression / function / equation / inequality"
    answer_detail = row["solution"]
    llm_output = row["generated_text"]

    return {
        'question': question_text,
        'key_answer_type': key_answer_type,
        'standard_answer_range': standard_answer_range,
        'answer_detail': answer_detail,
        'correct_answer': answer_text,
        'llm_output': llm_output
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process parquet files with xFinder model")
    parser.add_argument("--input", required=True, help="Path to input parquet file")
    args = parser.parse_args()

    # Generate output filename from input
    # The results should be in the same folder as the input, but in a subfolder called "extracted"
    input_path = args.input
    input_path_obj = Path(input_path)
    output_folder = input_path_obj.parent / "extracted"
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / input_path_obj.name
    
    df = pd.read_parquet(input_path)

    model_name = "IAAR-Shanghai/xFinder-llama38it"

    llm = LLM(
        model=model_name,
        trust_remote_code=True,
        enable_prefix_caching=True,
        max_num_batched_tokens=32768,
        download_dir=os.getenv("HF_HOME"),
    )

    processed_data = [process_row(row) for _, row in df.iterrows()]

    evaluator = EvaluatorVLLM(model=llm)

    extractions = evaluator.evaluate_items(processed_data)

    extracted_answers, corrects = zip(*[(e[-3], e[-1]) for e in extractions])

    df["extracted_answer"] = extracted_answers
    df["correct_answer"] = corrects

    df.to_parquet(output_path, index=False)
