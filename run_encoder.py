# coding=utf-8
"""
SECON ablation:
- Remove poly_codes
- Remove dot attention
- Keep the Momentum Encoder (EMA update)
- The online encoder is used for evaluation exactly as before.
"""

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

class Model(nn.Module):
    """Mean-pooled encoder used for online and momentum models."""

    def __init__(self, encoder, args):
        super().__init__()
        self.encoder = encoder

        for name, param in self.encoder.named_parameters():
            for layer in args.frozen_layers:
                if layer in name:
                    param.requires_grad = False
                    break

    def forward(self, inputs):
        hidden = self.encoder(
            inputs,
            attention_mask=inputs.ne(1)
        )[0]

        # Same mean pooling as the original Model.
        mask = inputs.ne(1).unsqueeze(-1).float()
        outputs = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)

        return F.normalize(outputs, p=2, dim=1)

# ============================================================
# Loss / utilities
# ============================================================

def covariance_loss(z1: torch.Tensor) -> torch.Tensor:
    N, D = z1.size()

    if N <= 1:
        return torch.zeros([], device=z1.device, dtype=z1.dtype)

    z1 = z1 - z1.mean(dim=0)
    cov_z1 = (z1.T @ z1) / (N - 1)
    diag = torch.eye(D, device=z1.device, dtype=torch.bool)

    return cov_z1[~diag].pow(2).sum() / D


def sim_matrix(a, b, eps=1e-8):
    a_n = a.norm(dim=1)[:, None]
    b_n = b.norm(dim=1)[:, None]

    a_norm = a / torch.max(a_n, eps * torch.ones_like(a_n))
    b_norm = b / torch.max(b_n, eps * torch.ones_like(b_n))

    return torch.mm(a_norm, b_norm.transpose(0, 1))


def polyloss(view1, view2, margin, negative_mask=None):
    """
    Keep the original SECON polynomial hard-negative loss.
    This is the LOSS function; it is unrelated to PolyEncoder/poly_codes.
    """
    sim = sim_matrix(view1, view2)
    size = sim.size(0)

    pos = sim.diag()

    eye = torch.eye(size, dtype=torch.bool, device=sim.device)
    if negative_mask is None:
        negative_mask = ~eye
    else:
        negative_mask = negative_mask.to(device=sim.device, dtype=torch.bool) & ~eye
    neg = sim.masked_fill(~negative_mask, -1e9)

    hard_mask = neg + margin > pos.unsqueeze(1)
    hard_neg = neg.masked_fill(~hard_mask, -1e9)

    hardest_neg, _ = hard_neg.max(dim=1)

    valid = (pos < 1 - 1e-5) & (hardest_neg > -1e8)

    pos = pos[valid]
    hardest_neg = hardest_neg[valid]

    if len(pos) == 0:
        return torch.zeros([], device=view1.device, requires_grad=True)

    pos_loss = torch.clamp(
        0.2 * pos.pow(2) - 0.7 * pos + 0.5,
        min=0
    )

    neg_loss = torch.clamp(
        0.9 * hardest_neg.pow(2) - 0.4 * hardest_neg + 0.03,
        min=0
    )

    return (pos_loss + neg_loss)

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
    if args.loss_type == "poly":
        loss1 = polyloss(view1, view2, 0.15, repo_mask)
        loss2 = polyloss(
            view2,
            view1,
            0.15,
            repo_mask.T if repo_mask is not None else None,
        )
        return (loss1.sum() + loss2.sum()) / view1.size(0)

    elif args.loss_type == "infonce":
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
    def __init__(self, code_tokens, code_ids, nl_tokens, nl_ids, url, repo=None):
        self.code_tokens = code_tokens
        self.code_ids = code_ids
        self.nl_tokens = nl_tokens
        self.nl_ids = nl_ids
        self.url = url
        self.repo = repo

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


def convert_examples_to_features(js, tokenizer, args):
    # Original code
    code = js["code"]
    summary = (
        js.get("summary")
        if getattr(args, "use_summary", False)
        else None
    )
    called_functions = None
    if getattr(args, "use_called_functions", False):
        called_functions = js.get("called_functions", [])
        if not isinstance(called_functions, list) or not all(
            isinstance(function_code, str)
            for function_code in called_functions
        ):
            raise ValueError(
                "'called_functions' must be an array of strings when "
                "--use_called_functions is enabled"
            )

    code_tokens, code_ids = encode_text(
        code,
        tokenizer,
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
    )


class TextDataset(Dataset):
    def __init__(self, tokenizer, args, file_path):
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


def train(args, model, model2, tokenizer):
    train_file = args.train_data_file

    train_dataset = TextDataset(
        tokenizer,
        args,
        train_file,
    )

    train_sampler = RandomSampler(train_dataset)

    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=args.train_batch_size,
        num_workers=4,
    )

    # Only the online encoder is optimized.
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
    model2.zero_grad()

    model.train()

    # Momentum encoder must not receive gradients.
    model2.eval()

    tr_num, tr_loss = 0, 0
    best_mrr = float("-inf")

    for epoch in range(args.num_train_epochs):

        for step, batch in enumerate(train_dataloader):

            # ------------------------------------------------
            # Original pair -> online encoder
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

            code_vec = model(code_inputs)
            nl_vec = model(nl_inputs)
            vec1 = model2(code_inputs)
            vec2 = model2(nl_inputs)

            # ------------------------------------------------
            # Same SECON loss structure
            # ------------------------------------------------
            loss = (
                loss_fn(code_vec, nl_vec, args, repo_mask)
                + loss_fn(nl_vec, vec1, args, repo_mask)
                + loss_fn(vec2, code_vec, args, repo_mask)
            )
            if args.covariance_loss:
                loss += covariance_loss(code_vec)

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
            # Backprop only through online encoder
            # ------------------------------------------------
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )

            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            # ------------------------------------------------
            # Momentum update
            #
            # theta_c <- m * theta_c + (1-m) * theta
            # ------------------------------------------------
            with torch.no_grad():
                online_model = (
                    model.module if hasattr(model, "module") else model
                )
                momentum_model = (
                    model2.module if hasattr(model2, "module") else model2
                )

                for p_model, p_model2 in zip(
                    online_model.parameters(),
                    momentum_model.parameters(),
                ):
                    p_model2.data.mul_(args.moco_m).add_(
                        p_model.data,
                        alpha=1.0 - args.moco_m,
                    )

        # ----------------------------------------------------
        # Evaluate online encoder only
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

    model_to_save.encoder.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    logger.info(
        "Saved best-MRR encoder and tokenizer to %s",
        checkpoint_dir,
    )


def load_best_encoder(args, model):
    checkpoint_dir = best_checkpoint_dir(args)
    model_to_load = (
        model.module
        if hasattr(model, "module")
        else model
    )

    model_to_load.encoder = AutoModel.from_pretrained(
        checkpoint_dir
    )
    model.to(args.device)

    logger.info(
        "Loaded best-MRR encoder from %s",
        checkpoint_dir,
    )


def evaluate(
    args,
    model,
    tokenizer,
    file_name,
    export_path=None,
    code_file_name=None,
):
    query_dataset = TextDataset(
        tokenizer,
        args,
        file_name,
    )

    query_sampler = SequentialSampler(query_dataset)

    query_dataloader = DataLoader(
        query_dataset,
        sampler=query_sampler,
        batch_size=args.eval_batch_size,
        num_workers=4,
    )

    code_dataset = TextDataset(
        tokenizer,
        args,
        code_file_name or args.codebase_file,
    )

    code_sampler = SequentialSampler(code_dataset)

    code_dataloader = DataLoader(
        code_dataset,
        sampler=code_sampler,
        batch_size=args.eval_batch_size,
        num_workers=4,
    )

    logger.info("***** Running evaluation *****")
    logger.info("  Num queries = %d", len(query_dataset))
    logger.info("  Num codes = %d", len(code_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)

    model.eval()

    code_vecs = []
    nl_vecs = []

    for batch in query_dataloader:
        nl_inputs = batch[1].to(args.device)

        with torch.no_grad():
            nl_vec = model(nl_inputs)
            nl_vecs.append(nl_vec.cpu().numpy())

    for batch in code_dataloader:
        code_inputs = batch[0].to(args.device)

        with torch.no_grad():
            code_vec = model(code_inputs)
            code_vecs.append(code_vec.cpu().numpy())

    model.train()

    code_vecs = np.concatenate(code_vecs, 0)
    nl_vecs = np.concatenate(nl_vecs, 0)

    code_scores = np.matmul(nl_vecs, code_vecs.T)
    scores = code_scores
    nl_urls = [example.url for example in query_dataset.examples]
    code_urls = [example.url for example in code_dataset.examples]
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
        help="Layers to freeze in the online encoder.",
    )

    parser.add_argument(
        "--moco_m",
        default=0.999,
        type=float,
        help="Momentum coefficient for the key encoder.",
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
        "--use_called_functions",
        action="store_true",
        help=(
            "Append called function definitions to code inputs when available."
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
        default="poly",
        choices=["poly", "infonce", "adaptive_hard"],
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
        "--covariance_loss",
        action="store_true",
        help="Whether to include covariance loss during training.",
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
    # Build online encoder and momentum encoder
    # --------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path
    )

    encoder = AutoModel.from_pretrained(
        args.model_name_or_path
    )

    encoder2 = AutoModel.from_pretrained(
        args.model_name_or_path
    )

    model = Model(encoder, args)
    model2 = Model(encoder2, args)
    for param in model2.parameters():
        param.requires_grad = False

    logger.info(
        "Training/evaluation parameters %s",
        args,
    )

    model.to(args.device)
    model2.to(args.device)

    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)
        model2 = torch.nn.DataParallel(model2)

    # Training
    if args.do_train:
        train(
            args,
            model,
            model2,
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
