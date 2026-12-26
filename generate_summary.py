import os
import json
import argparse
import multiprocessing as mp
import logging
import sys
import re
import gc

import torch
import torch.nn.functional as F

from model import LanguageModel
from transformers import RobertaModel, RobertaTokenizer

# Dùng đúng Model/encode_text của run_encoder để embedding khớp lúc train.
from run_encoder import Model, encode_text


# ============================================================
# Prompts
# ============================================================

SUMMARY_PROMPT = """Below is a {language} code that describes a task. Please give a short summary describing the purpose of the code. You must write only summary without any prefix or suffix explanations.
{code}
"""

SUMMARY_PROMPT_NEIGHBORS = """You are summarizing a function for code search.

Your summary must be specific enough to DISTINGUISH this function from the {n_neighbors} most similar functions shown below. Do not describe behavior shared with them; describe only what makes this function unique.

First identify its exact function name and signature, then summarize only its contract: main responsibility, key inputs/outputs, side effects, fallback/edge cases, and what makes it different from the similar functions below. Preserve exact API names, parameter names, constants, file extensions, and target paths. If the function delegates, state: "calls X; does not itself do Y". Do not output code fragments, docstring fragments, or generic verbs alone. Output 2-3 concise sentences.

=== Function to summarize (language: {language}) ===
{code}

=== Similar functions (do NOT copy their behavior) ===
{neighbors}
"""

SUMMARY_PROMPT_CALLED_FUNCTIONS = """Write a concise summary (up to 80 words, plain text) describing this code snippet for semantic search.
Explain what problem the code solves, what cases it handles, and which business domain or operations it typically relates to. Use called functions only as supporting context to clarify intent and domain meaning; do not list or summarize individual called functions. Do not use headings, special formatting characters, or assumptions beyond the code and called functions.

<code>
{code}
</code>

<called_functions>
{called_functions}
</called_functions>

Summary:
"""


# ============================================================
# Dataset
# ============================================================

def load_dataset(data_file):
    data = []
    with open(data_file, "r", encoding="utf-8") as f:
        if data_file.endswith(".jsonl"):
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data.append(json.loads(line))
        else:
            data = json.load(f)
    return data


# ============================================================
# Encoder-based kNN (dùng Model của run_encoder)
# ============================================================

def _encode_codes_batch(
    codes,
    tokenizer,
    model,
    max_length,
    batch_size,
    device,
):
    """Mean-pooled + L2-normalised embeddings từ run_encoder.Model."""
    embs = []
    for s in range(0, len(codes), batch_size):
        chunk = codes[s:s + batch_size]
        ids_list = [
            encode_text(c, tokenizer, max_length)[1]  # encode_text -> (tokens, ids)
            for c in chunk
        ]
        inputs = torch.tensor(ids_list, dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(inputs)
        embs.append(out)
    return torch.cat(embs, dim=0)  # [N, D] on device


def compute_neighbors(
    data,
    encoder_path,
    code_length,
    topk,
    batch_size,
    device,
    logger,
):
    logger.info(
        f"Computing {topk}-NN over {len(data)} codes "
        f"using encoder: {encoder_path}"
    )

    tokenizer = RobertaTokenizer.from_pretrained(encoder_path)
    encoder = RobertaModel.from_pretrained(encoder_path)

    # Bọc raw encoder bằng run_encoder.Model để forward pass
    # (mean-pool + L2-norm) khớp chính xác với lúc train.
    model_args = argparse.Namespace(frozen_layers=[])
    model = Model(encoder, model_args)
    model.to(device)
    model.eval()

    codes = [js["code"] for js in data]
    embs = _encode_codes_batch(
        codes,
        tokenizer,
        model,
        code_length,
        batch_size,
        device,
    )  # [N, D]

    N = embs.size(0)
    k = min(topk, max(N - 1, 0))

    neighbor_indices = []
    sim_batch = batch_size

    for s in range(0, N, sim_batch):
        e = min(s + sim_batch, N)
        sim = embs[s:e] @ embs.T  # [B, N]

        # Loại self
        for i in range(e - s):
            sim[i, s + i] = -1e9

        _, idx = sim.topk(k, dim=1)
        neighbor_indices.extend(idx.cpu().tolist())

    del model, encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info(f"Done computing neighbors for {N} codes.")
    return neighbor_indices


# ============================================================
# Helpers
# ============================================================

def split_ranges(n, k):
    if k <= 0:
        raise ValueError("k must be > 0")
    k = min(k, max(n, 1))
    base = n // k
    remainder = n % k
    ranges = []
    start = 0
    for i in range(k):
        size = base + (1 if i < remainder else 0)
        end = start + size
        ranges.append((start, end))
        start = end
    return ranges


def parse_part(part_str):
    if part_str is None:
        return None, None
    x, y = part_str.split("/")
    x = int(x)
    y = int(y)
    if not (1 <= x <= y):
        raise ValueError(
            f"Invalid --part={part_str}. Expected format x/y with 1 <= x <= y."
        )
    return x - 1, y


def get_part_range(total, part_idx, part_total):
    chunk = total // part_total
    start = part_idx * chunk
    if part_idx == part_total - 1:
        end = total
    else:
        end = (part_idx + 1) * chunk
    return start, end


def _trim_neighbor_code(code, max_lines=25):
    """Slice code to a maximum number of lines, trying to end at a logical boundary."""
    lines = code.split("\n")
    if len(lines) <= max_lines:
        return code
    for i in range(max_lines, max(8, max_lines // 2), -1):
        if lines[i - 1].strip() in ("end", "}", "end)", "end,"):
            return "\n".join(lines[:i])
    return "\n".join(lines[:max_lines])


def build_neighbors_block(data, neighbor_indices):
    parts = []
    for j, nidx in enumerate(neighbor_indices):
        neighbor_code = _trim_neighbor_code(data[nidx]["code"])
        parts.append(
            f'<similar_code_{j+1} note="reference only; do not copy or describe">\n'
            f"{neighbor_code}\n"
            f"</similar_code_{j+1}>"
        )
    return "\n\n".join(parts)


def format_called_functions(called_functions):
    if isinstance(called_functions, list):
        return "\n\n".join(
            function_code.strip()
            for function_code in called_functions
            if isinstance(function_code, str) and function_code.strip()
        )
    if isinstance(called_functions, str):
        return called_functions.strip()
    return ""


def extract_summary(text, min_len=40):
    """Summary là paragraph viết liền (không có \\n bên trong).
    Leak/tag luôn ngắn (<25 ký tự). Duyệt từ dưới lên, gặp dòng
    đủ dài đầu tiên thì lấy luôn làm summary, bỏ toàn bộ phía trên.
    """
    if not text:
        return ""
    for raw_line in reversed(text.split("\n")):
        s = " ".join(raw_line.split())
        if len(s) < min_len:
            continue
        # Chuẩn hoá nhẹ cho giống docstring
        if s[0].islower():
            s = s[0].upper() + s[1:]
        if s[-1] not in ".!?":
            s += "."
        return s
    return ""

# ============================================================
# Worker
# ============================================================

def worker(
    gpu_id,
    model_path,
    encoder_neighbors,
    data_file,
    output_file,
    batch_size,
    max_input_tokens,
    max_new_tokens,
    summary_prompt,
    num_neighbors,
    start,
    end,
):
    sys.stdout.reconfigure(line_buffering=True) # type: ignore
    sys.stderr.reconfigure(line_buffering=True) # type: ignore

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | GPU %(process)d | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger(__name__)
    logger.info(f"[GPU {gpu_id}] Start | range={start}-{end}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Multi-GPU augmentation requires CUDA."
        )

    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    logger.info(f"[GPU {gpu_id}] Loading model on {device}")

    data = load_dataset(data_file)
    subset = data[start:end]
    logger.info(f"[GPU {gpu_id}] Number of samples: {len(subset)}")

    model = LanguageModel(model_path, device)

    results = []

    for batch_start in range(0, len(subset), batch_size):
        batch = subset[batch_start:batch_start + batch_size]

        logger.info(
            f"[GPU {gpu_id}] "
            f"Processing {start + batch_start}"
            f"-{start + batch_start + len(batch)}"
            f"/{end}"
        )

        summary_prompts = []
        for i, js in enumerate(batch):
            global_idx = start + batch_start + i

            if encoder_neighbors is not None:
                nbr_idxs = encoder_neighbors[global_idx][:num_neighbors]
                neighbors_text = build_neighbors_block(data, nbr_idxs)
                n_neighbors = len(nbr_idxs)
            else:
                neighbors_text = ""
                n_neighbors = 0

            summary_prompts.append(
                summary_prompt.format(
                    language=js.get("language", "unknown"),
                    code=js.get("code", ""),
                    n_neighbors=n_neighbors,
                    neighbors=neighbors_text,
                    called_functions=format_called_functions(
                        js.get("called_functions", [])
                    ),
                )
            )

        generated_summaries = model.generate(
            summary_prompts,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
        )

        for i, (js, generated_summary) in enumerate(zip(batch, generated_summaries)):
            cleaned = extract_summary(generated_summary)

            result = dict(js)
            result["summary"] = cleaned
            results.append(result)

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    logger.info(f"[GPU {gpu_id}] Done | saved={output_file}")


# ============================================================
# Run generation
# ============================================================

def run_generation(
    model_path,
    encoder_path,
    code_length,
    data_file,
    output_file,
    gpu_ids,
    batch_size,
    max_input_tokens,
    max_new_tokens,
    num_neighbors,
    part,
    summary_prompt,
    logger,
):
    logger.info("========================================")
    logger.info("Starting augmentation generation")
    logger.info("========================================")

    data = load_dataset(data_file)
    total = len(data)
    logger.info(f"Total samples: {total}")

    part_idx, part_total = parse_part(part)
    if part_idx is not None:
        global_start, global_end = get_part_range(total, part_idx, part_total)
        logger.info(
            f"Using partition {part_idx + 1}/{part_total}: "
            f"{global_start}-{global_end}"
        )
    else:
        global_start = 0
        global_end = total

    # Tính kNN MỘT LẦN ở parent process (dùng encoder)
    encoder_neighbors = None
    if encoder_path is not None and num_neighbors > 0:
        neighbor_device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        encoder_neighbors = compute_neighbors(
            data=data,
            encoder_path=encoder_path,
            code_length=code_length,
            topk=num_neighbors,
            batch_size=64,
            device=neighbor_device,
            logger=logger,
        )

    sub_total = global_end - global_start
    ranges = split_ranges(sub_total, len(gpu_ids))

    processes = []
    part_files = []

    suffix = (
        f"_part{part_idx + 1}of{part_total}"
        if part_idx is not None
        else "_full"
    )

    for i, gpu_id in enumerate(gpu_ids):
        sub_start, sub_end = ranges[i]
        start = global_start + sub_start
        end = global_start + sub_end

        if start >= end:
            continue

        part_file = output_file.replace(
            ".json",
            f"{suffix}_gpu{gpu_id}.json",
        )
        part_files.append(part_file)

        logger.info(f"Launching GPU {gpu_id}: {start}-{end}")

        p = mp.Process(
            target=worker,
            args=(
                gpu_id,
                model_path,
                encoder_neighbors,
                data_file,
                part_file,
                batch_size,
                max_input_tokens,
                max_new_tokens,
                summary_prompt,
                num_neighbors,
                start,
                end,
            ),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    failed = [p.pid for p in processes if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"Generation failed. Worker PIDs: {failed}")

    logger.info("Merging worker outputs...")

    final = []
    for part_file in part_files:
        if not os.path.exists(part_file):
            logger.warning(f"Missing worker output: {part_file}")
            continue
        with open(part_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                final.append(json.loads(line))

    if all("url" in x for x in final):
        position_map = {
            str(js["url"]): i
            for i, js in enumerate(data)
            if "url" in js
        }
        final.sort(
            key=lambda x: position_map.get(str(x["url"]), len(data))
        )
    elif all("retrieval_idx" in x for x in final):
        position_map = {
            str(js["retrieval_idx"]): i
            for i, js in enumerate(data)
            if "retrieval_idx" in js
        }
        final.sort(
            key=lambda x: position_map.get(str(x["retrieval_idx"]), len(data))
        )

    final_output = output_file
    if part_idx is not None:
        final_output = output_file.replace(
            ".jsonl",
            f"_part{part_idx + 1}of{part_total}.jsonl",
        )

    os.makedirs(os.path.dirname(final_output) or ".", exist_ok=True)

    with open(final_output, "w", encoding="utf-8") as f:
        for result in final:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    logger.info(f"Saved final output: {final_output}")
    logger.info(f"Generated records: {len(final)}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(process)d | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--model_path", required=True, type=str)

    parser.add_argument(
        "--encoder_path",
        type=str,
        default=None,
        help="Path / model name của RoBERTa encoder đã train "
             "(vd: output_dir/checkpoint-best-mrr). Nếu có, "
             "các code gần nhất (xem --num_neighbors) sẽ được chèn vào prompt.",
    )
    parser.add_argument(
        "--code_length",
        type=int,
        default=256,
        help="Độ dài token code tối đa khi encode để tính kNN.",
    )
    parser.add_argument(
        "--num_neighbors",
        type=int,
        default=2,
        help="Số code gần nhất (theo encoder) đưa vào prompt đối chiếu. "
             "Đặt 0 để tắt neighbors. Mặc định: 2.",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom prompt, overrides --prompt_type.",
    )
    parser.add_argument(
        "--prompt_type",
        type=str,
        choices=("standard", "neighbors", "called_functions"),
        default="standard",
        help="Built-in prompt to use: standard, neighbors, or "
             "called_functions.",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_input_tokens", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--part",
        type=str,
        default=None,
        help="Dataset partition, e.g. 1/4",
    )

    args = parser.parse_args()

    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        raise RuntimeError("No CUDA GPU detected.")
    gpu_ids = list(range(n_gpu))
    logger.info(f"Detected {n_gpu} GPU(s): {gpu_ids}")

    if args.prompt_type == "neighbors" and args.encoder_path is None:
        parser.error(
            "--prompt_type neighbors requires --encoder_path"
        )

    use_neighbors = args.prompt_type == "neighbors"

    if args.prompt is not None:
        prompt = args.prompt
    elif args.prompt_type == "neighbors":
        prompt = SUMMARY_PROMPT_NEIGHBORS
    elif args.prompt_type == "called_functions":
        prompt = SUMMARY_PROMPT_CALLED_FUNCTIONS
    else:
        prompt = SUMMARY_PROMPT

    run_generation(
        model_path=args.model_path,
        encoder_path=args.encoder_path if use_neighbors else None,
        code_length=args.code_length,
        data_file=args.input,
        output_file=args.output,
        gpu_ids=gpu_ids,
        batch_size=args.batch_size,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        num_neighbors=args.num_neighbors,
        part=args.part,
        summary_prompt=prompt,
        logger=logger,
    )