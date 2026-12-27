# coding=utf-8
"""Train and evaluate independent NL and code encoders."""

import argparse
import csv
import json
import logging
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


logger = logging.getLogger(__name__)


# ============================================================
# Encoder models
# ============================================================

class DualEncoder(nn.Module):
    """Separate mean-pooled encoders for natural language and code."""

    def __init__(self, nl_encoder, code_encoder, args):
        super().__init__()
        self.nl_encoder = nl_encoder
        self.code_encoder = code_encoder

        for encoder in (self.nl_encoder, self.code_encoder):
            for name, param in encoder.named_parameters():
                for layer in args.frozen_layers:
                    if layer in name:
                        param.requires_grad = False
                        break

    def forward(self, inputs, encoder_type):
        if encoder_type == "nl":
            encoder = self.nl_encoder
        elif encoder_type == "code":
            encoder = self.code_encoder
        else:
            raise ValueError(
                "encoder_type must be 'nl' or 'code', got {!r}".format(
                    encoder_type
                )
            )

        hidden = encoder(
            inputs,
            attention_mask=inputs.ne(1)
        )[0]

        mask = inputs.ne(1).unsqueeze(-1).float()
        outputs = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)

        return F.normalize(outputs, p=2, dim=1)


# ============================================================
# Loss / utilities
# ============================================================

def sim_matrix(a, b, eps=1e-8):
    a_n = a.norm(dim=1)[:, None]
    b_n = b.norm(dim=1)[:, None]

    a_norm = a / torch.max(a_n, eps * torch.ones_like(a_n))
    b_norm = b / torch.max(b_n, eps * torch.ones_like(b_n))

    return torch.mm(a_norm, b_norm.transpose(0, 1))


def infonce_loss(view1, view2, temperature=0.05, repo_mask=None):
    """
    Symmetric InfoNCE loss.

    The diagonal of the similarity matrix is treated as
    the positive pair, while other samples in the batch
    are used as negatives.
    """
    sim = sim_matrix(view1, view2) / temperature
    if repo_mask is not None:
        repo_mask = repo_mask.to(device=sim.device, dtype=torch.bool)
        sim = sim.masked_fill(~repo_mask, float("-inf"))

    labels = torch.arange(
        sim.size(0),
        device=sim.device,
    )

    loss_i = F.cross_entropy(sim, labels)
    loss_j = F.cross_entropy(sim.t(), labels)

    return (loss_i + loss_j) / 2

def adaptive_hard_loss(
    view1,
    view2,
    temperature=0.05,
    margin_scale=0.2,
    hard_k=2,
    negative_mask=None,
):
    """
    Adaptive hard-negative ranking loss.

    Args:
        view1: [B, D]
        view2: [B, D]
        temperature: controls loss sharpness
        margin_scale: adaptive margin coefficient
        hard_k: number of hardest negatives

    Returns:
        Scalar loss
    """
    sim = sim_matrix(view1, view2)  # [B, B]

    batch_size = sim.size(0)

    # Positive similarity: diagonal
    pos = sim.diag()  # [B]

    # Remove positive pairs
    mask = torch.eye(
        batch_size,
        dtype=torch.bool,
        device=sim.device
    )

    if negative_mask is None:
        negative_mask = ~mask
    else:
        negative_mask = (
            negative_mask.to(device=sim.device, dtype=torch.bool) & ~mask
        )
    neg = sim.masked_fill(~negative_mask, -1e9)

    # Adaptive margin:
    # difficult positive (low similarity) -> larger margin
    margin = margin_scale * (1.0 - pos)

    # Select top-k hardest negatives
    row_losses = []
    for row_index in range(batch_size):
        row_negatives = neg[row_index][negative_mask[row_index]]
        if row_negatives.numel() == 0:
            continue

        hard_neg = torch.topk(
            row_negatives,
            k=min(hard_k, row_negatives.numel()),
        ).values
        weights = F.softmax(hard_neg / temperature, dim=0)
        ranking_loss = F.softplus(
            (
                hard_neg
                - pos[row_index]
                + margin[row_index]
            ) / temperature
        )
        row_losses.append((weights * ranking_loss).sum())

    if not row_losses:
        return view1.sum() * 0.0
    return torch.stack(row_losses).mean()


def loss_fn(view1, view2, args, repo_mask=None):
    if args.loss_type == "infonce":
        return infonce_loss(
            view1,
            view2,
            args.temperature,
            repo_mask,
        )
    elif args.loss_type == "adaptive_hard":
        loss1 = adaptive_hard_loss(
            view1,
            view2,
            temperature=args.temperature,
            margin_scale=args.margin_scale,
            hard_k=args.hard_k,
            negative_mask=repo_mask,
        )
        loss2 = adaptive_hard_loss(
            view2,
            view1,
            temperature=args.temperature,
            margin_scale=args.margin_scale,
            hard_k=args.hard_k,
            negative_mask=repo_mask.T if repo_mask is not None else None,
        )
        return (loss1 + loss2) / 2

    else:
        raise ValueError(
            "Unknown loss_type: {}".format(args.loss_type)
        )


# ============================================================
# Dataset
# ============================================================

class InputFeatures(object):
    def __init__(
        self,
        code_tokens,
        code_ids,
        nl_tokens,
        nl_ids,
        url,
        repo=None,
        code=None,
        nl=None,
        summary=None,
        called_functions=None,
    ):
        self.code_tokens = code_tokens
        self.code_ids = code_ids
        self.nl_tokens = nl_tokens
        self.nl_ids = nl_ids
        self.url = url
        self.repo = repo
        self.code = code
        self.nl = nl
        self.summary = summary
        self.called_functions = called_functions

def encode_text(
    text,
    tokenizer,
    max_length,
    summary=None,
    called_functions=None,
):
    tokens = tokenizer.tokenize(text)

    if summary:
        tokens += [tokenizer.sep_token] + tokenizer.tokenize(summary)

    for function_code in called_functions or []:
        if function_code.strip():
            tokens += [tokenizer.sep_token] + tokenizer.tokenize(function_code)

    tokens = tokens[:max_length - 4]

    tokens = [
        tokenizer.cls_token,
        "<encoder-only>",
        tokenizer.sep_token,
    ] + tokens + [tokenizer.sep_token]

    ids = tokenizer.convert_tokens_to_ids(tokens)

    padding_length = max_length - len(ids)
    ids += [tokenizer.pad_token_id] * padding_length

    return tokens, ids


def convert_examples_to_features(
    js,
    tokenizer,
    args,
    use_called_functions=False,
    code_tokenizer=None,
    store_text=False,
):
    # Original code
    code = js["code"]
    if code_tokenizer is None:
        code_tokenizer = tokenizer
    summary = (
        js.get("summary")
        if getattr(args, "use_summary", False)
        else None
    )
    called_functions = None
    if use_called_functions:
        called_functions = js.get("called_functions", [])
        if not isinstance(called_functions, list) or not all(
            isinstance(function_code, str)
            for function_code in called_functions
        ):
            raise ValueError(
                "'called_functions' must be an array of strings when "
                "called-function input is enabled"
            )

    code_tokens, code_ids = encode_text(
        code,
        code_tokenizer,
        args.code_length,
        summary=summary,
        called_functions=called_functions,
    )

    nl = js["docstring"]

    nl_tokens, nl_ids = encode_text(
        nl,
        tokenizer,
        args.nl_length,
    )

    return InputFeatures(
        code_tokens,
        code_ids,
        nl_tokens,
        nl_ids,
        js["url"] if "url" in js else js["retrieval_idx"],
        js.get("repo"),
        code if store_text else None,
        nl if store_text else None,
        summary if store_text else None,
        called_functions if store_text else None,
    )


class TextDataset(Dataset):
    def __init__(
        self,
        tokenizer,
        args,
        file_path,
        use_called_functions=False,
        code_tokenizer=None,
        store_text=False,
    ):
        self.examples = []
        self.filter_by_repo = getattr(args, "filter_by_repo", False)

        data = []

        with open(file_path, encoding="utf-8") as f:
            if "jsonl" in file_path:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    js = json.loads(line)

                    data.append(js)

            elif "json" in file_path:
                data = json.load(f)

        for js in data:
            if self.filter_by_repo and not js.get("repo"):
                raise ValueError(
                    "Record in {} is missing a non-empty 'repo'".format(
                        file_path
                    )
                )
            self.examples.append(
                convert_examples_to_features(
                    js,
                    tokenizer,
                    args,
                    use_called_functions=use_called_functions,
                    code_tokenizer=code_tokenizer,
                    store_text=store_text,
                )
            )

        if "train" in file_path:
            for idx, example in enumerate(self.examples[:3]):
                logger.info("*** Example ***")
                logger.info("idx: {}".format(idx))
                logger.info(
                    "code_tokens: {}".format(
                        [x.replace("\u0120", "_") for x in example.code_tokens]
                    )
                )
                logger.info(
                    "code_ids: {}".format(
                        " ".join(map(str, example.code_ids))
                    )
                )
                logger.info(
                    "nl_tokens: {}".format(
                        [x.replace("\u0120", "_") for x in example.nl_tokens]
                    )
                )
                logger.info(
                    "nl_ids: {}".format(
                        " ".join(map(str, example.nl_ids))
                    )
                )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        example = self.examples[i]
        inputs = (
            torch.tensor(example.code_ids),
            torch.tensor(example.nl_ids),
        )
        return inputs + (example.repo,) if self.filter_by_repo else inputs


# ============================================================
# Training
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True


def train(args, model, tokenizer):
    train_file = args.train_data_file

    train_dataset = TextDataset(
        tokenizer,
        args,
        train_file,
        use_called_functions=args.use_called_functions_train,
    )

    train_sampler = RandomSampler(train_dataset)

    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=args.train_batch_size,
        num_workers=4,
    )

    # Optimize both task-specific encoders.
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        eps=1e-8,
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=len(train_dataloader) * args.num_train_epochs,
    )

    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", len(train_dataset))
    logger.info("  Num Epochs = %d", args.num_train_epochs)
    logger.info("  Total train batch size = %d", args.train_batch_size)
    logger.info(
        "  Total optimization steps = %d",
        len(train_dataloader) * args.num_train_epochs,
    )

    model.zero_grad()

    model.train()

    tr_num, tr_loss = 0, 0
    best_mrr = float("-inf")

    for epoch in range(args.num_train_epochs):

        for step, batch in enumerate(train_dataloader):

            # ------------------------------------------------
            # Encode the paired code and NL inputs with separate towers.
            # ------------------------------------------------
            code_inputs = batch[0].to(args.device)
            nl_inputs = batch[1].to(args.device)
            repo_mask = None
            if args.filter_by_repo:
                repos = batch[2]
                repo_mask = torch.tensor(
                    [
                        [query_repo == candidate_repo for candidate_repo in repos]
                        for query_repo in repos
                    ],
                    dtype=torch.bool,
                    device=args.device,
                )

            code_vec = model(code_inputs, "code")
            nl_vec = model(nl_inputs, "nl")
            loss = loss_fn(code_vec, nl_vec, args, repo_mask)

            tr_loss += loss.item()
            tr_num += 1

            if (step + 1) % 100 == 0:
                logger.info(
                    "epoch {} step {} loss {}".format(
                        epoch,
                        step + 1,
                        round(tr_loss / tr_num, 5),
                    )
                )
                tr_loss = 0
                tr_num = 0

            # ------------------------------------------------
            # Backpropagate through both encoders.
            # ------------------------------------------------
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )

            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        # ----------------------------------------------------
        # Evaluate both encoders.
        # ----------------------------------------------------
        results = evaluate(
            args,
            model,
            tokenizer,
            args.eval_data_file,
        )

        for key, value in results.items():
            logger.info("  %s = %s", key, round(value, 4))

        if results["eval_mrr"] > best_mrr:
            best_mrr = results["eval_mrr"]

            logger.info("********************")
            logger.info("Best mrr:%s", round(best_mrr, 4))
            logger.info("********************")

            save_best_model(
                args,
                model,
                tokenizer,
            )


# ============================================================
# Evaluation
# ============================================================

def best_checkpoint_dir(args):
    return os.path.join(
        args.output_dir,
        "checkpoint-best-mrr",
    )


def save_best_model(args, model, tokenizer):
    checkpoint_dir = best_checkpoint_dir(args)
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_to_save = (
        model.module
        if hasattr(model, "module")
        else model
    )

    model_to_save.nl_encoder.save_pretrained(
        os.path.join(checkpoint_dir, "nl_encoder")
    )
    model_to_save.code_encoder.save_pretrained(
        os.path.join(checkpoint_dir, "code_encoder")
    )
    tokenizer.save_pretrained(checkpoint_dir)

    logger.info(
        "Saved best-MRR NL/code encoders and tokenizer to %s",
        checkpoint_dir,
    )


def load_best_encoder(args, model):
    checkpoint_dir = best_checkpoint_dir(args)
    model_to_load = (
        model.module
        if hasattr(model, "module")
        else model
    )

    model_to_load.nl_encoder = AutoModel.from_pretrained(
        os.path.join(checkpoint_dir, "nl_encoder")
    )
    model_to_load.code_encoder = AutoModel.from_pretrained(
        os.path.join(checkpoint_dir, "code_encoder")
    )
    model.to(args.device)

    logger.info(
        "Loaded best-MRR NL/code encoders from %s",
        checkpoint_dir,
    )


def retrieve_candidates(
    args,
    model,
    nl_tokenizer,
    file_name,
    export_code_tokenizer=None,
    code_file_name=None,
    use_called_functions_codebase=None,
    store_text=False,
):
    query_dataset = TextDataset(
        nl_tokenizer,
        args,
        file_name,
        store_text=store_text,
    )
    query_dataloader = DataLoader(
        query_dataset,
        sampler=SequentialSampler(query_dataset),
        batch_size=args.eval_batch_size,
        num_workers=4,
    )

    code_dataset = TextDataset(
        nl_tokenizer,
        args,
        code_file_name or args.codebase_file,
        use_called_functions=(
            args.use_called_functions_codebase
            if use_called_functions_codebase is None
            else use_called_functions_codebase
        ),
        code_tokenizer=export_code_tokenizer,
        store_text=store_text,
    )
    code_dataloader = DataLoader(
        code_dataset,
        sampler=SequentialSampler(code_dataset),
        batch_size=args.eval_batch_size,
        num_workers=4,
    )

    logger.info("***** Running dual-encoder retrieval *****")
    logger.info("  Num queries = %d", len(query_dataset))
    logger.info("  Num codes = %d", len(code_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)

    was_training = model.training
    model.eval()
    code_vecs = []
    nl_vecs = []

    with torch.no_grad():
        for batch in query_dataloader:
            nl_inputs = batch[1].to(args.device)
            nl_vecs.append(model(nl_inputs, "nl").cpu().numpy())

        for batch in code_dataloader:
            code_inputs = batch[0].to(args.device)
            code_vecs.append(model(code_inputs, "code").cpu().numpy())

    if not nl_vecs or not code_vecs:
        model.train(was_training)
        raise ValueError("Retrieval requires non-empty query and code datasets")

    code_scores = np.matmul(
        np.concatenate(nl_vecs, 0),
        np.concatenate(code_vecs, 0).T,
    )
    scores = code_scores
    repo_mask = None

    if args.filter_by_repo:
        nl_repos = [example.repo for example in query_dataset.examples]
        code_repos = [example.repo for example in code_dataset.examples]
        repo_mask = np.equal(
            np.asarray(nl_repos, dtype=object)[:, None],
            np.asarray(code_repos, dtype=object)[None, :],
        )
        missing_candidates = [
            repo for repo, has_candidates in zip(nl_repos, repo_mask.any(axis=1))
            if not has_candidates
        ]
        if missing_candidates:
            raise ValueError(
                "No code candidates found for query repos: {}".format(
                    ", ".join(sorted(set(missing_candidates)))
                )
            )
        scores = np.where(repo_mask, code_scores, -np.inf)

    sort_ids = np.argsort(
        scores,
        axis=-1,
        kind="quicksort",
    )[:, ::-1]
    model.train(was_training)
    return query_dataset, code_dataset, code_scores, scores, sort_ids, repo_mask


def evaluate(
    args,
    model,
    tokenizer,
    file_name,
    export_path=None,
    code_file_name=None,
    use_called_functions_codebase=None,
):
    (
        query_dataset,
        code_dataset,
        code_scores,
        scores,
        sort_ids,
        repo_mask,
    ) = retrieve_candidates(
        args,
        model,
        tokenizer,
        file_name,
        code_file_name=code_file_name,
        use_called_functions_codebase=use_called_functions_codebase,
    )
    nl_urls = [example.url for example in query_dataset.examples]
    code_urls = [example.url for example in code_dataset.examples]

    ranks = []

    for url, sort_id in zip(nl_urls, sort_ids):
        rank = 0
        find = False

        for idx in sort_id[:1000]:
            if not find:
                rank += 1

            if code_urls[idx] == url:
                find = True

        if find:
            ranks.append(1 / rank)
        else:
            ranks.append(0)

    if export_path:
        rows = []
        for query_index, candidate_indices in enumerate(sort_ids):
            if args.filter_by_repo:
                assert repo_mask is not None
                candidate_indices = candidate_indices[
                    repo_mask[query_index, candidate_indices]
                ]
            candidate_indices = candidate_indices[:args.topk]
            query_example = query_dataset.examples[query_index]
            query_text = tokenizer.convert_tokens_to_string(
                [
                    token
                    for token in query_example.nl_tokens
                    if token not in {
                        tokenizer.cls_token,
                        tokenizer.sep_token,
                        "<encoder-only>",
                        tokenizer.pad_token,
                    }
                ]
            ).strip()
            query_url = nl_urls[query_index]

            for rank, code_idx in enumerate(candidate_indices, start=1):
                code_idx = int(code_idx)
                code_example = code_dataset.examples[code_idx]
                code_text = tokenizer.convert_tokens_to_string(
                    [
                        token
                        for token in code_example.code_tokens
                        if token not in {
                            tokenizer.cls_token,
                            tokenizer.sep_token,
                            "<encoder-only>",
                            tokenizer.pad_token,
                        }
                    ]
                ).strip()
                rows.append(
                    {
                        "query_index": query_index,
                        "query_url": query_url,
                        "query": query_text,
                        "codebase_index": code_idx,
                        "code_url": code_urls[code_idx],
                        "code": code_text,
                        "dual_encoder_topk_rank": rank,
                        "query_code_score": float(
                            code_scores[query_index, code_idx]
                        ),
                        "total_score": float(scores[query_index, code_idx]),
                        "is_positive": int(code_urls[code_idx] == query_url),
                    }
                )

        os.makedirs(
            os.path.dirname(os.path.abspath(export_path)),
            exist_ok=True,
        )
        fields = [
            "query_index",
            "query_url",
            "query",
            "codebase_index",
            "code_url",
            "code",
            "dual_encoder_topk_rank",
            "query_code_score",
            "total_score",
            "is_positive",
        ]
        with open(
            export_path,
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        logger.info(
            "Exported %d query-code pairs to %s",
            len(rows),
            export_path,
        )

    return {
        "eval_mrr": float(np.mean(ranks)),
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    # Required parameters
    parser.add_argument(
        "--train_data_file",
        default=None,
        type=str,
        help="The input training data file.",
    )

    parser.add_argument(
        "--output_dir",
        default=None,
        type=str,
        required=True,
        help="The output directory.",
    )

    parser.add_argument(
        "--eval_data_file",
        default=None,
        type=str,
        help="Evaluation data file.",
    )

    parser.add_argument(
        "--test_data_file",
        default=None,
        type=str,
        help="Test data file.",
    )

    parser.add_argument(
        "--codebase_file",
        default=None,
        type=str,
        help="Codebase file.",
    )

    parser.add_argument(
        "--test_results_file",
        default=None,
        type=str,
        help="CSV path for the top-k dual-encoder results.",
    )

    parser.add_argument(
        "--train_eval_results_file",
        default=None,
        type=str,
        help="CSV path for the top-k train-evaluation results.",
    )

    # Model
    parser.add_argument(
        "--model_name_or_path",
        default=None,
        type=str,
        help="The model checkpoint for weights initialization.",
    )

    parser.add_argument(
        "--frozen_layers",
        default=None,
        type=str,
        help="Comma-separated layer names to freeze in both encoders.",
    )
    # Sequence lengths
    parser.add_argument(
        "--nl_length",
        default=128,
        type=int,
    )

    parser.add_argument(
        "--code_length",
        default=256,
        type=int,
    )

    parser.add_argument(
        "--use_summary",
        action="store_true",
        help="Append code summaries to code inputs when available.",
    )
    parser.add_argument(
        "--use_called_functions_train",
        action="store_true",
        help=(
            "Append called function definitions to training code inputs when "
            "available."
        ),
    )
    parser.add_argument(
        "--use_called_functions_codebase",
        action="store_true",
        help=(
            "Append called function definitions to evaluation codebase inputs "
            "when available."
        ),
    )
    parser.add_argument(
        "--filter_by_repo",
        action="store_true",
        help=(
            "Use only same-repository negatives during training and restrict "
            "evaluation candidates to each query's repository."
        ),
    )

    parser.add_argument(
        "--topk",
        default=100,
        type=int,
        help="Number of top-ranked code candidates per query to include in the test CSV.",
    )

    # Modes
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument(
        "--do_eval_train",
        action="store_true",
        help="Evaluate on the training data after training is complete.",
    )
    parser.add_argument("--do_test", action="store_true")
    parser.add_argument("--do_zero_shot", action="store_true")
    parser.add_argument("--do_F2_norm", action="store_true")

    # Training
    parser.add_argument(
        "--train_batch_size",
        default=4,
        type=int,
    )

    parser.add_argument(
        "--eval_batch_size",
        default=4,
        type=int,
    )

    parser.add_argument(
        "--loss_type",
        default="infonce",
        choices=["infonce", "adaptive_hard"],
        type=str,
        help="Loss function used for training.",
    )

    parser.add_argument(
        "--temperature",
        default=0.05,
        type=float,
        help="Temperature for InfoNCE loss.",
    )

    parser.add_argument(
        "--margin_scale",
        default=0.2,
        type=float,
        help="Adaptive margin scale for adaptive hard-negative loss.",
    )

    parser.add_argument(
        "--hard_k",
        default=2,
        type=int,
        help="Number of hardest negatives to consider in adaptive hard-negative loss.",
    )

    parser.add_argument(
        "--learning_rate",
        default=5e-5,
        type=float,
    )

    parser.add_argument(
        "--max_grad_norm",
        default=1.0,
        type=float,
    )

    parser.add_argument(
        "--num_train_epochs",
        default=1,
        type=int,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.do_test and args.topk <= 0:
        parser.error("--topk must be greater than 0")

    print(json.dumps(vars(args), indent=4))

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    args.n_gpu = torch.cuda.device_count()
    args.device = device

    logger.info(
        "device: %s, n_gpu: %s",
        device,
        args.n_gpu,
    )

    set_seed(args.seed)

    args.frozen_layers = (
        args.frozen_layers.split(",")
        if args.frozen_layers is not None
        else []
    )

    # --------------------------------------------------------
    # Initialize independent encoders for NL and code.
    # --------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path
    )

    nl_encoder = AutoModel.from_pretrained(
        args.model_name_or_path
    )

    code_encoder = AutoModel.from_pretrained(
        args.model_name_or_path
    )

    model = DualEncoder(nl_encoder, code_encoder, args)

    logger.info(
        "Training/evaluation parameters %s",
        args,
    )

    model.to(args.device)

    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Training
    if args.do_train:
        train(
            args,
            model,
            tokenizer,
        )

    # Evaluate on the training set only after the training loop has finished.
    if args.do_eval_train:
        if args.do_train and args.do_zero_shot is False:
            load_best_encoder(
                args,
                model,
            )

        model.to(args.device)

        result = evaluate(
            args,
            model,
            tokenizer,
            args.train_data_file,
            export_path=args.train_eval_results_file or os.path.join(
                args.output_dir,
                "dual_encoder_train_eval_results.csv",
            ),
            code_file_name=args.train_data_file,
            use_called_functions_codebase=args.use_called_functions_train,
        )

        logger.info("***** Train Eval results *****")

        for key in sorted(result.keys()):
            logger.info(
                "  %s = %s",
                key,
                str(round(result[key], 3)),
            )

    # Evaluation
    if args.do_eval:
        if args.do_zero_shot is False:
            load_best_encoder(
                args,
                model,
            )

        model.to(args.device)

        result = evaluate(
            args,
            model,
            tokenizer,
            args.eval_data_file,
        )

        logger.info("***** Eval results *****")

        for key in sorted(result.keys()):
            logger.info(
                "  %s = %s",
                key,
                str(round(result[key], 3)),
            )

    # Test
    if args.do_test:
        if args.do_zero_shot is False:
            load_best_encoder(
                args,
                model,
            )

        model.to(args.device)

        result = evaluate(
            args,
            model,
            tokenizer,
            args.test_data_file,
            export_path=args.test_results_file or os.path.join(
                args.output_dir,
                "dual_encoder_test_results.csv",
            ),
        )

        logger.info("***** Test results *****")

        for key in sorted(result.keys()):
            logger.info(
                "  %s = %s",
                key,
                str(round(result[key], 3)),
            )


if __name__ == "__main__":
    main()
