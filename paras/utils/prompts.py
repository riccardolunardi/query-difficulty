# Prompt used to generate the AMC paraphrases.
paraphrase_math_prompt_template = (
    "Paraphrase the following math problem 10 times, preserving its original meaning and avoiding negations. "
    "If the math problem is question, ensure the paraphrases keep it in question form; if it is fill-in-the-blank, maintain that structure. "
    "Each paraphrase must be unique, numbered, and placed on a new line.\n"
    "[PROBLEM_START]\n{question}\n[PROBLEM_END]\n"
    "Output each paraphrase as follows:\n"
    "1.\n2.\n3.\n...\n10.\n"
)
