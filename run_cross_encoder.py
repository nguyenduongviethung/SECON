# coding=utf-8
"""Train a cross-encoder reranker on uncertain dual-encoder retrievals."""

import argparse
import csv
import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import run_dual_encoder as dual


logger = logging.getLogger(__name__)
RERANK_CANDIDATES = 5


def build_cross_encoder_text(
    cross_tokenizer,
    query,
    code,
    summary=None,
    called_functions=None,
):
    sep_token = cross_tokenizer.sep_token
    if not sep_token:
        raise ValueError(
            "Cross encoder tokenizer must define a sep_token"
        )

    parts = [query, code]
    if summary:
        parts.append(summary)
    for function_code in called_functions or []:
        if function_code and function_code.strip():
            parts.append(function_code)
    return sep_token.join(
        part.strip() for part in parts if part and part.strip()
    )


class PairDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class CrossEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden_size = getattr(encoder.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(encoder.config, "d_model", None)
        if hidden_size is None:
            raise ValueError(
                "Cross-encoder config must define hidden_size or d_model"
            )
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, inputs):
        outputs = self.encoder(**inputs)
        hidden = outputs[0]
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled).squeeze(-1)


def collate_pairs(batch, tokenizer, max_length):
    pair_texts = []
    group_sizes = []
    positive_indices = []
    for query, codes, positive_index in batch:
        pair_texts.extend(codes)
        group_sizes.append(len(codes))
        positive_indices.append(positive_index)

    encoded = tokenizer(
        pair_texts,
        padding=True,
        truncation="longest_first",
        max_length=max_length,
        return_tensors="pt",
    )
    return (
        encoded,
        group_sizes,
        torch.tensor(positive_indices, dtype=torch.long),
    )


def cross_encoder_loss(logits, group_sizes, positive_indices, args):
    group_logits = torch.split(logits, group_sizes)
    losses = []

    for scores, positive_index in zip(group_logits, positive_indices):
        positive_index = int(positive_index.item())
        if args.loss_type == "infonce":
            losses.append(
                F.cross_entropy(
                    (scores / args.temperature).unsqueeze(0),
                    torch.tensor([positive_index], device=scores.device),
                )
            )
            continue
        if args.loss_type != "adaptive_hard":
            raise ValueError("Unknown loss_type: {}".format(args.loss_type))

        positive_score = scores[positive_index]
        negative_scores = torch.cat(
            (scores[:positive_index], scores[positive_index + 1:])
        )
        if negative_scores.numel() == 0:
            losses.append(scores.sum() * 0.0)
            continue

        hard_negatives = torch.topk(
            negative_scores,
            k=min(args.hard_k, negative_scores.numel()),
        ).values
        weights = F.softmax(hard_negatives / args.temperature, dim=0)
        margin = args.margin_scale * (1.0 - torch.sigmoid(positive_score))
        ranking_loss = F.softplus(
            (
                hard_negatives
                - positive_score
                + margin
            ) / args.temperature
        )
        losses.append((weights * ranking_loss).sum())

    return torch.stack(losses).mean()


def grouped_pair_slices(group_sizes, max_pairs):
    group_start = 0
    pair_start = 0
    while group_start < len(group_sizes):
        group_end = group_start
        pair_count = 0
        while group_end < len(group_sizes):
            next_group_size = group_sizes[group_end]
            if pair_count and pair_count + next_group_size > max_pairs:
                break
            pair_count += next_group_size
            group_end += 1

        pair_end = pair_start + pair_count
        yield group_start, group_end, pair_start, pair_end
        group_start = group_end
        pair_start = pair_end


def mine_training_pairs(
    args,
    dual_model,
    nl_tokenizer,
    code_tokenizer,
    cross_tokenizer,
):
    query_data, code_data, _, scores, sorted_ids, repo_mask = dual.retrieve_candidates(
        args,
        dual_model,
        nl_tokenizer,
        args.train_data_file,
        export_code_tokenizer=code_tokenizer,
        code_file_name=args.train_data_file,
        use_called_functions_codebase=args.use_called_functions_train,
        store_text=True,
    )
    code_urls = [example.url for example in code_data.examples]
    examples = []
    selected_queries = 0

    for query_index, query in enumerate(query_data.examples):
        if len(sorted_ids[query_index]) < 2:
            continue
        top_ids = sorted_ids[query_index]
        candidates = [int(code_index) for code_index in top_ids]
        if args.filter_by_repo:
            assert repo_mask is not None
            candidates = [
                code_index
                for code_index in candidates
                if repo_mask[query_index, code_index]
            ]
        candidates = candidates[:RERANK_CANDIDATES]
        if len(candidates) < 2:
            continue
        margin = (
            scores[query_index, candidates[0]]
            - scores[query_index, candidates[1]]
        )
        if margin >= args.margin_threshold:
            continue
        positive_index = next(
            (
                candidate_position
                for candidate_position, code_index in enumerate(candidates)
                if code_urls[code_index] == query.url
            ),
            None,
        )
        if positive_index is None:
            positive_index = next(
                (
                    index for index, code_url in enumerate(code_urls)
                    if code_url == query.url
                    and (
                        not args.filter_by_repo
                        or repo_mask is None
                        or repo_mask[query_index, index]
                    )
                ),
                None,
            )
            if positive_index is None:
                raise ValueError(
                    "No matching positive code was found for training query "
                    "{}".format(query.url)
                )
            candidates.append(positive_index)
            positive_index = len(candidates) - 1

        selected_queries += 1
        examples.append(
            (
                query.nl,
                [
                    build_cross_encoder_text(
                        cross_tokenizer,
                        query.nl,
                        code_data.examples[code_index].code,
                        code_data.examples[code_index].summary,
                        code_data.examples[code_index].called_functions,
                    )
                    for code_index in candidates
                ],
                positive_index,
            )
        )

    if not examples:
        raise ValueError(
            "No training queries below --margin_threshold were found. "
            "Check the retrieval models, training data, and threshold."
        )
    logger.info(
        "Mined %d query-code pairs from %d uncertain queries",
        sum(len(codes) for _, codes, _ in examples),
        selected_queries,
    )
    return PairDataset(examples)


def score_pairs(model, tokenizer, pairs, batch_size, max_length, device):
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            encoded = tokenizer(
                list(batch),
                padding=True,
                truncation="longest_first",
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }
            scores.extend(model(encoded).cpu().tolist())
    return scores


def evaluate(args, dual_model, cross_model, nl_tokenizer, code_tokenizer,
             cross_tokenizer, file_name, export_path=None,
             retrieval_cache=None):
    cache_key = (
        os.path.abspath(file_name),
        os.path.abspath(args.codebase_file),
        args.use_summary,
        args.use_called_functions_codebase,
        args.filter_by_repo,
        args.nl_length,
        args.code_length,
    )
    if retrieval_cache is not None and cache_key in retrieval_cache:
        retrieval = retrieval_cache[cache_key]
        logger.info("Using cached dual-encoder retrieval for %s", file_name)
    else:
        retrieval = dual.retrieve_candidates(
            args,
            dual_model,
            nl_tokenizer,
            file_name,
            export_code_tokenizer=code_tokenizer,
            code_file_name=args.codebase_file,
            use_called_functions_codebase=args.use_called_functions_codebase,
            store_text=True,
        )
        if retrieval_cache is not None:
            retrieval_cache[cache_key] = retrieval

    (
        query_data,
        code_data,
        code_scores,
        scores,
        sorted_ids,
        repo_mask,
    ) = retrieval
    code_urls = [example.url for example in code_data.examples]
    candidate_lists = []
    uncertain = []
    cross_pairs = []
    cross_scores_by_query = {}

    for query_index, ranked_ids in enumerate(sorted_ids):
        candidates = [int(index) for index in ranked_ids]
        if args.filter_by_repo:
            assert repo_mask is not None
            candidates = [
                code_index
                for code_index in candidates
                if repo_mask[query_index, code_index]
            ]
        candidate_lists.append(candidates)
        if len(candidates) < 2:
            continue
        margin = (
            scores[query_index, candidates[0]]
            - scores[query_index, candidates[1]]
        )
        if margin < args.margin_threshold:
            top_candidates = candidates[:RERANK_CANDIDATES]
            uncertain.append((query_index, top_candidates))
            query_text = query_data.examples[query_index].nl
            cross_pairs.extend(
                build_cross_encoder_text(
                    cross_tokenizer,
                    query_text,
                    code_data.examples[code_index].code,
                    code_data.examples[code_index].summary,
                    code_data.examples[code_index].called_functions,
                )
                for code_index in top_candidates
            )

    rerank_scores = score_pairs(
        cross_model,
        cross_tokenizer,
        cross_pairs,
        min(args.eval_batch_size, args.cross_encoder_batch_size),
        args.cross_max_length,
        args.device,
    )
    cursor = 0
    for query_index, top_candidates in uncertain:
        candidate_scores = rerank_scores[cursor:cursor + len(top_candidates)]
        cursor += len(top_candidates)
        reranked = [
            code_index
            for _, code_index in sorted(
                zip(candidate_scores, top_candidates),
                key=lambda scored: scored[0],
                reverse=True,
            )
        ]
        cross_scores_by_query[query_index] = dict(
            zip(top_candidates, candidate_scores)
        )
        candidate_lists[query_index] = (
            reranked + candidate_lists[query_index][len(top_candidates):]
        )

    original_ranks = [
        {
            int(code_index): rank
            for rank, code_index in enumerate(ranked_ids, start=1)
        }
        for ranked_ids in sorted_ids
    ]
    reciprocal_ranks = []
    for query_index, query in enumerate(query_data.examples):
        rank = next(
            (
                rank for rank, code_index in enumerate(
                    candidate_lists[query_index], start=1
                )
                if code_urls[code_index] == query.url
            ),
            None,
        )
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)

    if export_path:
        rows = []
        reranked_queries = {query_index for query_index, _ in uncertain}
        for query_index, candidate_indices in enumerate(candidate_lists):
            if args.filter_by_repo:
                assert repo_mask is not None
                candidate_indices = [
                    code_index
                    for code_index in candidate_indices
                    if repo_mask[query_index, code_index]
                ]

            query = query_data.examples[query_index]
            for final_rank, code_index in enumerate(
                candidate_indices[:args.topk],
                start=1,
            ):
                code = code_data.examples[code_index]
                rows.append(
                    {
                        "query_index": query_index,
                        "query_url": query.url,
                        "query": query.nl,
                        "codebase_index": code_index,
                        "code_url": code.url,
                        "code": code.code,
                        "dual_encoder_topk_rank": original_ranks[
                            query_index
                        ][code_index],
                        "final_rank": final_rank,
                        "query_code_score": float(
                            code_scores[query_index, code_index]
                        ),
                        "total_score": float(scores[query_index, code_index]),
                        "is_positive": int(code.url == query.url),
                        "is_reranked": int(query_index in reranked_queries),
                        "cross_encoder_score": cross_scores_by_query.get(
                            query_index, {}
                        ).get(code_index, ""),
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
            "final_rank",
            "query_code_score",
            "total_score",
            "is_positive",
            "is_reranked",
            "cross_encoder_score",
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
        logger.info("Exported %d query-code rows to %s", len(rows), export_path)

    return {
        "eval_mrr": float(np.mean(reciprocal_ranks)),
        "reranked_queries": len(uncertain),
    }


def checkpoint_dir(args):
    return os.path.join(args.output_dir, "checkpoint-best-mrr")


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def save_checkpoint(args, model, tokenizer):
    path = checkpoint_dir(args)
    os.makedirs(path, exist_ok=True)
    model_to_save = unwrap_model(model)
    model_to_save.encoder.save_pretrained(os.path.join(path, "encoder"))
    tokenizer.save_pretrained(os.path.join(path, "tokenizer"))
    torch.save(
        model_to_save.classifier.state_dict(),
        os.path.join(path, "linear.pt"),
    )
    logger.info("Saved best cross-encoder checkpoint to %s", path)


def load_checkpoint(args, model):
    path = checkpoint_dir(args)
    model_to_load = unwrap_model(model)
    model_to_load.encoder = AutoModel.from_pretrained(
        os.path.join(path, "encoder")
    ).to(args.device)
    state = torch.load(
        os.path.join(path, "linear.pt"),
        map_location=args.device,
    )
    model_to_load.classifier.load_state_dict(state)
    logger.info("Loaded cross-encoder checkpoint from %s", path)


def train(args, dual_model, cross_model, nl_tokenizer, code_tokenizer,
          cross_tokenizer, retrieval_cache=None):
    train_data = mine_training_pairs(
        args,
        dual_model,
        nl_tokenizer,
        code_tokenizer,
        cross_tokenizer,
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_pairs(
            batch,
            cross_tokenizer,
            args.cross_max_length,
        ),
    )
    optimizer = torch.optim.AdamW(
        cross_model.parameters(),
        lr=args.learning_rate,
        eps=1e-8,
    )
    total_steps = len(train_loader) * args.num_train_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )

    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", len(train_data))
    logger.info("  Num Epochs = %d", args.num_train_epochs)
    logger.info("  Total train batch size = %d", args.train_batch_size)
    logger.info(
        "  Total optimization steps = %d",
        total_steps,
    )

    cross_model.zero_grad()
    tr_num, tr_loss = 0, 0
    best_mrr = float("-inf")

    for epoch in range(args.num_train_epochs):
        cross_model.train()
        for step, (
            inputs,
            group_sizes,
            positive_indices,
        ) in enumerate(train_loader):
            optimizer.zero_grad()
            batch_loss = 0.0
            for (
                group_start,
                group_end,
                pair_start,
                pair_end,
            ) in grouped_pair_slices(
                group_sizes,
                args.cross_encoder_batch_size,
            ):
                micro_inputs = {
                    key: value[pair_start:pair_end].to(args.device)
                    for key, value in inputs.items()
                }
                logits = cross_model(micro_inputs)
                micro_group_sizes = group_sizes[group_start:group_end]
                micro_positive_indices = positive_indices[group_start:group_end]
                loss = cross_encoder_loss(
                    logits,
                    micro_group_sizes,
                    micro_positive_indices,
                    args,
                )
                group_fraction = len(micro_group_sizes) / len(group_sizes)
                (loss * group_fraction).backward()
                batch_loss += loss.item() * len(micro_group_sizes)

            torch.nn.utils.clip_grad_norm_(
                cross_model.parameters(),
                args.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()

            tr_loss += batch_loss / max(1, len(group_sizes))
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

        results = evaluate(
            args,
            dual_model,
            cross_model,
            nl_tokenizer,
            code_tokenizer,
            cross_tokenizer,
            args.eval_data_file,
            retrieval_cache=retrieval_cache,
        )
        logger.info("Validation: %s", results)
        if results["eval_mrr"] > best_mrr:
            best_mrr = results["eval_mrr"]
            save_checkpoint(args, cross_model, cross_tokenizer)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a cross-encoder reranker."
    )
    parser.add_argument("--train_data_file")
    parser.add_argument("--eval_data_file", help="Validation data file.")
    parser.add_argument("--test_data_file")
    parser.add_argument("--codebase_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--eval_results_file",
        help="CSV path for validation reranking results.",
    )
    parser.add_argument(
        "--test_results_file",
        help="CSV path for test reranking results.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=100,
        help="Number of final-ranked code candidates to include in the CSV.",
    )
    parser.add_argument(
        "--nl_encoder_name_or_path",
        required=True,
        help="Pretrained NL retrieval encoder.",
    )
    parser.add_argument(
        "--code_encoder_name_or_path",
        required=True,
        help="Pretrained code retrieval encoder.",
    )
    parser.add_argument(
        "--cross_encoder_name_or_path",
        required=True,
        help="Pretrained cross-encoder to fine-tune.",
    )
    parser.add_argument("--nl_length", type=int, default=128)
    parser.add_argument("--code_length", type=int, default=256)
    parser.add_argument("--cross_max_length", type=int, default=512)
    parser.add_argument(
        "--margin_threshold",
        type=float,
        default=0.05,
        help="Rerank when the dual-encoder top-1/top-2 score gap is below this.",
    )
    parser.add_argument(
        "--loss_type",
        choices=["infonce", "adaptive_hard"],
        default="infonce",
        help="Cross-encoder ranking loss.",
    )
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--margin_scale", type=float, default=0.2)
    parser.add_argument("--hard_k", type=int, default=2)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument(
        "--cross_encoder_batch_size",
        type=int,
        default=8,
        help=(
            "Maximum query-code pairs per cross-encoder forward pass. "
            "Ranking groups stay intact; gradients accumulate across chunks."
        ),
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_summary", action="store_true")
    parser.add_argument("--use_called_functions_train", action="store_true")
    parser.add_argument("--use_called_functions_codebase", action="store_true")
    parser.add_argument("--filter_by_repo", action="store_true")
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument("--do_test", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not (args.do_train or args.do_eval or args.do_test):
        parser.error("Choose at least one of --do_train, --do_eval, or --do_test")
    if args.do_train and (not args.train_data_file or not args.eval_data_file):
        parser.error("--do_train requires --train_data_file and --eval_data_file")
    if args.do_eval and not args.eval_data_file:
        parser.error("--do_eval requires --eval_data_file")
    if args.do_test and not args.test_data_file:
        parser.error("--do_test requires --test_data_file")
    if args.num_train_epochs <= 0:
        parser.error("--num_train_epochs must be greater than zero")
    if args.train_batch_size <= 0 or args.eval_batch_size <= 0:
        parser.error("Batch sizes must be greater than zero")
    if args.cross_encoder_batch_size <= 0:
        parser.error("--cross_encoder_batch_size must be greater than zero")
    if args.nl_length <= 0 or args.code_length <= 0 or args.cross_max_length <= 0:
        parser.error("Sequence lengths must be greater than zero")
    if args.margin_threshold < 0:
        parser.error("--margin_threshold cannot be negative")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero")
    if args.hard_k <= 0:
        parser.error("--hard_k must be greater than zero")
    if args.topk <= 0:
        parser.error("--topk must be greater than zero")

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    dual.set_seed(args.seed)
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    logger.info("device: %s, n_gpu: %s", args.device, args.n_gpu)
    args.frozen_layers = []

    nl_tokenizer = AutoTokenizer.from_pretrained(
        args.nl_encoder_name_or_path
    )
    code_tokenizer = AutoTokenizer.from_pretrained(
        args.code_encoder_name_or_path
    )
    cross_tokenizer = AutoTokenizer.from_pretrained(
        args.cross_encoder_name_or_path
    )
    dual_model = dual.DualEncoder(
        AutoModel.from_pretrained(args.nl_encoder_name_or_path),
        AutoModel.from_pretrained(args.code_encoder_name_or_path),
        args,
    ).to(args.device)
    for parameter in dual_model.parameters():
        parameter.requires_grad = False
    dual_model.eval()

    cross_model = CrossEncoder(
        AutoModel.from_pretrained(args.cross_encoder_name_or_path)
    ).to(args.device)

    if args.n_gpu > 1:
        dual_model = torch.nn.DataParallel(dual_model)
        cross_model = torch.nn.DataParallel(cross_model)

    retrieval_cache = {}

    if args.do_train:
        train(
            args,
            dual_model,
            cross_model,
            nl_tokenizer,
            code_tokenizer,
            cross_tokenizer,
            retrieval_cache,
        )

    if args.do_eval or args.do_test:
        load_checkpoint(args, cross_model)

    if args.do_eval:
        results = evaluate(
            args,
            dual_model,
            cross_model,
            nl_tokenizer,
            code_tokenizer,
            cross_tokenizer,
            args.eval_data_file,
            export_path=args.eval_results_file or os.path.join(
                args.output_dir,
                "cross_encoder_eval_results.csv",
            ),
            retrieval_cache=retrieval_cache,
        )
        logger.info("Validation results: %s", results)

    if args.do_test:
        results = evaluate(
            args,
            dual_model,
            cross_model,
            nl_tokenizer,
            code_tokenizer,
            cross_tokenizer,
            args.test_data_file,
            export_path=args.test_results_file or os.path.join(
                args.output_dir,
                "cross_encoder_test_results.csv",
            ),
            retrieval_cache=retrieval_cache,
        )
        logger.info("Test results: %s", results)


if __name__ == "__main__":
    main()
