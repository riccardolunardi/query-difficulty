from dotenv import load_dotenv
load_dotenv(override=True)

import os
import sys
if "debugpy" in sys.modules:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import re
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import joblib
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.linear_model import LinearRegression

from probes import compute_regression_metrics

RIDGE_RANGE = [10, 100, 1000]
TRAIN_FRACTION = 0.70
DEV_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_STATE = 42


def build_train_dev_test_split(
    indices: np.ndarray, random_state: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_idx, temp_idx = train_test_split(
        indices, train_size=TRAIN_FRACTION, random_state=random_state
    )
    dev_share_of_temp = DEV_FRACTION / (DEV_FRACTION + TEST_FRACTION)
    dev_idx, test_idx = train_test_split(
        temp_idx, train_size=dev_share_of_temp, random_state=random_state
    )
    return train_idx, dev_idx, test_idx

# python probing/train_probes.py --model-name "meta-llama/Llama-3.2-1B-Instruct" --dataset "paras/data/gpt-5/probing/amc_probing.parquet" --batch-size 2 --apply-chat-template

def select_paraphrase_columns(columns, requested=None):
    """Select wording columns while rejecting metadata and invalid selections."""
    available = [column for column in columns if re.fullmatch(r"paraphrase_\d+", column)]
    selected = list(requested) if requested is not None else available
    if not selected:
        raise ValueError("No paraphrase columns selected.")
    if len(selected) != len(set(selected)):
        raise ValueError("Paraphrase columns must not contain duplicates.")
    invalid = [column for column in selected if column not in available]
    if invalid:
        raise ValueError(f"Unknown or non-wording columns: {invalid}; available: {available}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        type=str,
        default="Llama-3.2-1B-Instruct",
        help="TransformerLens model name to load.",
    )
    parser.add_argument(
        "--base-model-name",
        type=str,
        default=None,
        help="TransformerLens-supported base architecture for a local/fine-tuned model.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset to load.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device to use for computation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size for computing activations.",
    )
    parser.add_argument(
        "--num-train-examples",
        type=int,
        help="Optional cap on the number of examples used from the training split; dev and unseen splits remain separate.",
    )
    parser.add_argument(
        "--token-pos",
        type=int,
        default=-1,
        help="Token position to extract activations from (negative for counting from end).",
    )
    parser.add_argument(
        "--apply-chat-template",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the tokenizer chat template to prompts when available.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="probing/artifacts/[MODEL_NAME]/paraphrased_probes_validation",
        help="Directory to save trained probes and results.",
    )
    parser.add_argument(
        "--cached-activations",
        type=str,
        default="probing/artifacts/[MODEL_NAME]/paraphrases_probes/paraphrases_activations_29.joblib",
        help="Path to cached activations file (joblib). If provided, activations will be loaded from here.",
    )
    parser.add_argument(
        "--regressor",
        type=str,
        default="ridge",
        help="Type of regressor to use: 'ridge' or 'linear'.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=100,
        help="Regularization strength for Ridge regression.",
    )
    parser.add_argument(
        "--best-ridge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run with alpha=10, 100, 1000 and save only the best run.",
    )
    parser.add_argument(
        "--cutoff-aware",
        type=str,
        choices=["none"],
        default="none",
        help="Retained for compatibility with result filenames; only none is supported.",
    )
    parser.add_argument(
        "--similarity-aware",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train and test the model only on samples with similarity. The dataset must be already filtered.",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["difficulty_regression"],
        default="difficulty_regression",
        help="Predict difficulty using regression probes.",
    )
    parser.add_argument(
        "--group-by-question-id",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If enabled, split by question_id so the same question_id never appears in both train and test.",
    )
    parser.add_argument(
        "--paraphrase-columns",
        nargs="+",
        default=None,
        help="Wording columns to train and evaluate; default: all paraphrase_* columns. Use paraphrase_0 paraphrase_1 for collapsed similarity datasets.",
    )
    args = parser.parse_args()

    import torch
    from gpu_regressor import TorchRidge
    # os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    # CUDA Checks
    device = "cuda" # if torch.cuda.is_available() and (args.device == "cuda" or int(args.device)) else "cpu"
    print(f"Using device: {device}")
    
    # Formatting output paths
    model_alias = args.model_name.split("/")[-1]
    args.output_dir = args.output_dir.replace("[MODEL_NAME]", model_alias)
    if args.cached_activations and "[MODEL_NAME]" in args.cached_activations:
        args.cached_activations = args.cached_activations.replace(
            "[MODEL_NAME]", model_alias
        )
    os.makedirs(args.output_dir, exist_ok=True)

    # Load paraphrased dataset
    print(f"Loading {args.dataset} dataset...")
    df = pd.read_parquet(args.dataset)
    alias_dataset = Path(args.dataset).stem.split("_")[0]

    paraphrases = select_paraphrase_columns(df.columns, args.paraphrase_columns)

    print(f"Found paraphrases: {paraphrases}")

    train_difficulties = df["difficulty"].tolist()
    print(f"Loaded {len(train_difficulties)} samples.")

    regression_labels = np.array(train_difficulties).astype(float)

    # Activations
    activations = {}
    if args.cached_activations and os.path.exists(args.cached_activations):
        print(f"Loading cached activations from {args.cached_activations}...")
        activations = joblib.load(args.cached_activations)

    # Ensure cached activations align with dataframe row positions.
    for paraphrase, layer_acts in activations.items():
        for layer, acts in layer_acts.items():
            if len(acts) != len(df):
                raise ValueError(
                    f"Activation/data length mismatch for '{paraphrase}' layer {layer}: "
                    f"len(acts)={len(acts)} vs len(df)={len(df)}. "
                    "Cached activations must be generated from the same row order as the dataset."
                )

    missing_paraphrases = [paraphrase for paraphrase in paraphrases if paraphrase not in activations]

    if missing_paraphrases:
        from model import load_model, get_residual_activations
        print(f"Missing activations for paraphrases: {missing_paraphrases}")
        print(f"Loading model {args.model_name}...")
        model = load_model(args.model_name, device=device, base_model_name=args.base_model_name)

        print("Computing activations for missing paraphrases...")
        for paraphrase in tqdm(missing_paraphrases, desc="Missing Paraphrases"):
            questions = df[paraphrase].tolist()
            acts = get_residual_activations(
                model,
                questions,
                batch_size=args.batch_size,
                apply_chat_template=args.apply_chat_template,
                token_pos=args.token_pos,
            )
            # Convert to numpy and store
            activations[paraphrase] = {layer: t.cpu().numpy() for layer, t in acts.items()}

        # Save activations
        save_path = (
            args.cached_activations
            if args.cached_activations
            else os.path.join(args.output_dir, f"{alias_dataset}_activations_29.joblib")
        )
        print(f"Saving updated activations to {save_path}...")
        joblib.dump(activations, save_path)

        # Free up model memory if possible, though we might not need to if we have enough RAM
        del model
        torch.cuda.empty_cache()

    # Split indices
    # We use the same split for all paraphrases to ensure "unseen" data is consistent (parallel dataset)
    indices = np.arange(len(df))
    if args.group_by_question_id:
        if "question_id" not in df.columns:
            raise ValueError("--group-by-question-id requires a 'question_id' column in the dataset.")

        group_splitter = GroupShuffleSplit(
            n_splits=1, train_size=TRAIN_FRACTION, random_state=RANDOM_STATE
        )
        groups = df["question_id"].astype(str).to_numpy()
        train_idx, temp_idx = next(group_splitter.split(indices, groups=groups))
        temp_groups = groups[temp_idx]
        dev_splitter = GroupShuffleSplit(
            n_splits=1,
            train_size=DEV_FRACTION / (DEV_FRACTION + TEST_FRACTION),
            random_state=RANDOM_STATE,
        )
        dev_relative_idx, test_relative_idx = next(
            dev_splitter.split(temp_idx, groups=temp_groups)
        )
        dev_idx = temp_idx[dev_relative_idx]
        test_idx = temp_idx[test_relative_idx]

        train_groups = set(df.iloc[train_idx]["question_id"].astype(str).tolist())
        dev_groups = set(df.iloc[dev_idx]["question_id"].astype(str).tolist())
        test_groups = set(df.iloc[test_idx]["question_id"].astype(str).tolist())
        overlap_count = max(
            len(train_groups.intersection(dev_groups)),
            len(train_groups.intersection(test_groups)),
            len(dev_groups.intersection(test_groups)),
        )
        print(
            f"Applying group-based train-dev-test split by question_id: "
            f"{len(train_idx)} train rows, {len(dev_idx)} dev rows, "
            f"{len(test_idx)} test rows, maximum group overlap={overlap_count}."
        )
    else:
        train_idx, dev_idx, test_idx = build_train_dev_test_split(
            indices, RANDOM_STATE
        )
        print(
            f"Applying random train-dev-test split: {len(train_idx)} train rows, "
            f"{len(dev_idx)} dev rows, {len(test_idx)} test rows."
        )

    if args.num_train_examples is not None:
        if args.num_train_examples > len(train_idx):
            raise ValueError(
                f"num_train_examples={args.num_train_examples} exceeds the available "
                f"training split size ({len(train_idx)})."
            )
        train_idx, _ = train_test_split(
            train_idx, train_size=args.num_train_examples, random_state=RANDOM_STATE
        )

    print(
        f"Split sizes -> train: {len(train_idx)}, dev: {len(dev_idx)}, "
        f"test: {len(test_idx)}"
    )
    df_train = df.iloc[train_idx]
    df_dev = df.iloc[dev_idx]
    df_test = df.iloc[test_idx]

    alphas_to_try = RIDGE_RANGE if args.best_ridge else [args.alpha]

    best_score = -float("inf")
    best_results_df = None
    best_predictions_df = None
    best_alpha = None
    alpha_scores = {}
    score_metric_name = "spearman"

    for current_alpha in alphas_to_try:
        # Optimization: if ridge 100 is worse than 10, don't waste time with 1000
        if current_alpha == 1000 and 10 in alpha_scores and 100 in alpha_scores:
            if alpha_scores[100] < alpha_scores[10]:
                print( f"Skipping alpha=1000 because alpha=100 ({alpha_scores[100]:.4f}) was worse than alpha=10 ({alpha_scores[10]:.4f})")
                continue

        print(f"Training with alpha={current_alpha}...")
        results_list = []
        prediction_rows_list = []

        tracked_prediction_paraphrases = {"paraphrase_0", "paraphrase_1"}

        # Loop over Training Paraphrases
        for train_paraphrase in tqdm(paraphrases, desc="Training Paraphrases"):
            # Prepare training data
            X_train_all = activations[train_paraphrase]

            # We have to remove the training data where in the current df the paraphrase is None (only if similarity-aware is active)
            if args.similarity_aware:
                filtered_train_idx = df_train[df_train[train_paraphrase].notnull()].index.to_numpy(dtype=int)
            else:
                # We don't filter anything
                filtered_train_idx = train_idx

            X_train = {layer: acts[filtered_train_idx] for layer, acts in X_train_all.items()}
            y_train = regression_labels[filtered_train_idx]

            # Train probes for this language
            probes = {}
            for layer, X in X_train.items():
                if args.regressor == "linear":
                    model = LinearRegression()
                elif args.regressor == "ridge":
                    model = TorchRidge(alpha=current_alpha)
                else:
                    raise ValueError(f"Unknown regressor type: {args.regressor}")

                model.fit(X, y_train)
                probes[layer] = model

            # Loop over Testing Paraphrases
            for test_paraphrase in paraphrases:
                X_test_all = activations[test_paraphrase]

                if args.similarity_aware:
                    # Evaluate full split on all rows where the test paraphrase exists.
                    combined_filtered_idx = df[df[test_paraphrase].notnull()].index.to_numpy(dtype=int)
                else:
                    combined_filtered_idx = np.union1d(
                        np.union1d(train_idx, dev_idx), test_idx
                    )

                # 1. Test on All Data
                for layer, model in probes.items():
                    X_test_all_activations = X_test_all[layer]
                    filtered_activation = X_test_all_activations[combined_filtered_idx]

                    preds = model.predict(filtered_activation)
                    metrics = compute_regression_metrics(regression_labels[combined_filtered_idx], preds)

                    if (
                        train_paraphrase in tracked_prediction_paraphrases
                        and test_paraphrase in tracked_prediction_paraphrases
                    ):
                        full_prediction_rows = df.iloc[combined_filtered_idx].copy()
                        full_prediction_rows["row_idx"] = combined_filtered_idx
                        full_prediction_rows["model_name"] = args.model_name
                        full_prediction_rows["task"] = args.task
                        full_prediction_rows["regressor"] = args.regressor
                        full_prediction_rows["alpha"] = current_alpha
                        full_prediction_rows["train_paraphrase"] = train_paraphrase
                        full_prediction_rows["test_paraphrase"] = test_paraphrase
                        full_prediction_rows["split"] = "full"
                        full_prediction_rows["layer"] = layer
                        full_prediction_rows["target"] = regression_labels[combined_filtered_idx]
                        full_prediction_rows["prediction"] = preds
                        full_prediction_rows["error"] = full_prediction_rows["prediction"] - full_prediction_rows["target"]
                        prediction_rows_list.append(full_prediction_rows)

                    results_list.append(
                        {
                            "train_paraphrase": train_paraphrase,
                            "test_paraphrase": test_paraphrase,
                            "split": "full",
                            "layer": layer,
                            "r2": metrics["r2"],
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "spearman": metrics["spearman"],
                        }
                    )

                # 2. Validate on the development split for model selection.
                if args.similarity_aware:
                    filtered_dev_idx = df_dev[
                        df_dev[test_paraphrase].notnull()
                    ].index.to_numpy(dtype=int)
                else:
                    filtered_dev_idx = dev_idx

                X_dev = {
                    layer: acts[filtered_dev_idx] for layer, acts in X_test_all.items()
                }
                y_dev = regression_labels[filtered_dev_idx]

                for layer, model in probes.items():
                    preds = model.predict(X_dev[layer])
                    metrics = compute_regression_metrics(y_dev, preds)
                    results_list.append(
                        {
                            "train_paraphrase": train_paraphrase,
                            "test_paraphrase": test_paraphrase,
                            "split": "dev",
                            "layer": layer,
                            "r2": metrics["r2"],
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "spearman": metrics["spearman"],
                        }
                    )

                # 3. Test on Unseen Data (Test Split)
                if args.similarity_aware:
                    filtered_test_idx = df_test[df_test[test_paraphrase].notnull()].index.to_numpy(dtype=int)
                else:
                    filtered_test_idx = test_idx

                X_test_unseen = {
                    layer: acts[filtered_test_idx] for layer, acts in X_test_all.items()
                }
                y_test_unseen = regression_labels[filtered_test_idx]

                for layer, model in probes.items():
                    preds = model.predict(X_test_unseen[layer])
                    metrics = compute_regression_metrics(y_test_unseen, preds)

                    if (
                        train_paraphrase in tracked_prediction_paraphrases
                        and test_paraphrase in tracked_prediction_paraphrases
                    ):
                        unseen_prediction_rows = df.iloc[filtered_test_idx].copy()
                        unseen_prediction_rows["row_idx"] = filtered_test_idx
                        unseen_prediction_rows["model_name"] = args.model_name
                        unseen_prediction_rows["task"] = args.task
                        unseen_prediction_rows["regressor"] = args.regressor
                        unseen_prediction_rows["alpha"] = current_alpha
                        unseen_prediction_rows["train_paraphrase"] = train_paraphrase
                        unseen_prediction_rows["test_paraphrase"] = test_paraphrase
                        unseen_prediction_rows["split"] = "unseen"
                        unseen_prediction_rows["layer"] = layer
                        unseen_prediction_rows["target"] = y_test_unseen
                        unseen_prediction_rows["prediction"] = preds
                        unseen_prediction_rows["error"] = unseen_prediction_rows["prediction"] - unseen_prediction_rows["target"]
                        prediction_rows_list.append(unseen_prediction_rows)

                    results_list.append(
                        {
                            "train_paraphrase": train_paraphrase,
                            "test_paraphrase": test_paraphrase,
                            "split": "unseen",
                            "layer": layer,
                            "r2": metrics["r2"],
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "spearman": metrics["spearman"],
                        }
                    )

        current_results_df = pd.DataFrame(results_list)
        if prediction_rows_list:
            current_predictions_df = pd.concat(prediction_rows_list, ignore_index=True)
        else:
            current_predictions_df = pd.DataFrame()

        if current_results_df.empty:
            print(f"No valid results for alpha={current_alpha}; skipping.")
            continue

        # Select alpha on dev only; keep unseen for final reporting.
        dev_score = current_results_df[current_results_df["split"] == "dev"][
            score_metric_name
        ].mean()
        unseen_score = current_results_df[current_results_df["split"] == "unseen"][
            score_metric_name
        ].mean()
        alpha_scores[current_alpha] = dev_score
        print(
            f"Alpha {current_alpha} - Mean Dev {score_metric_name} (selection): "
            f"{dev_score} | Mean Unseen {score_metric_name} (report): {unseen_score}"
        )

        if dev_score > best_score:
            best_score = dev_score
            best_results_df = current_results_df
            best_predictions_df = current_predictions_df
            best_alpha = current_alpha

    if best_results_df is None:
        raise RuntimeError("No probe results were produced. Check dataset filtering and split configuration.")

    # Save results
    # If similarity-aware is active, we need to extract the type of run from the input dataset name
    similarity_tag = args.similarity_aware
    if args.similarity_aware:
        print(f"Similarity-aware probing run.")
        
        # Derive the tag from the filename, without private parent paths or
        # characters that are invalid in Windows filenames.
        similarity_tag = Path(args.dataset).stem.split("_", 2)[-1]


    model_tag = f"regressor-{args.regressor}_alpha-{best_alpha}"

    split_tag = "group-question_id" if args.group_by_question_id else "random"

    results_path = os.path.join(
        args.output_dir,
        f"{args.task}_eval_results_29_{model_tag}_ntrain-{args.num_train_examples}_cutoff-{args.cutoff_aware}_split-{split_tag}_similarity-{similarity_tag}.csv",
    )
    best_results_df.to_csv(results_path, index=False)
    print(f"Results saved to {results_path}")

    if args.task == "difficulty_regression" and best_predictions_df is not None and not best_predictions_df.empty:
        predictions_path = os.path.join(
            args.output_dir,
            f"{args.task}_predictions_29_{model_tag}_ntrain-{args.num_train_examples}_cutoff-{args.cutoff_aware}_split-{split_tag}_similarity-{similarity_tag}.csv",
        )
        best_predictions_df.to_csv(predictions_path, index=False)
        print(f"Predictions saved to {predictions_path}")


if __name__ == "__main__":
    main()
