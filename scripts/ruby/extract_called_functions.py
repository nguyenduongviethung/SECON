# coding=utf-8
"""Extract same-file Ruby method definitions called by each code candidate."""

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen


LOGGER = logging.getLogger("extract_called_functions")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
METHOD_DEFINITION_TYPES = {"method", "singleton_method"}
TRANSIENT_HTTP_STATUS = {429, 500, 502, 503, 504}


class SourceFetchError(Exception):
    """Raised when a GitHub source file cannot be downloaded."""


def create_parser(library_path):
    from tree_sitter import Language, Parser

    try:
        import tree_sitter_ruby

        try:
            language = Language(tree_sitter_ruby.language())
            try:
                return Parser(language)
            except TypeError:
                parser = Parser()
                parser.set_language(language)
                return parser
        except (TypeError, ValueError):
            LOGGER.info(
                "tree-sitter-ruby is incompatible with the installed "
                "tree-sitter binding; trying the shared grammar library."
            )
    except ImportError:
        pass

    if not library_path.is_file():
        raise FileNotFoundError(
            "Ruby Tree-sitter grammar not found. Install compatible "
            "tree-sitter and tree-sitter-ruby packages, or provide a "
            "compatible shared library with --language-library."
        )

    try:
        language = Language(str(library_path), "ruby")
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            "Cannot load {} with the installed tree-sitter binding. "
            "Install tree-sitter-ruby for this binding version.".format(
                library_path
            )
        ) from error

    try:
        return Parser(language)
    except TypeError:
        parser = Parser()
        parser.set_language(language)
        return parser


def raw_source_url(record, record_index):
    github_url = record.get("url")
    repo = record.get("repo")
    sha = record.get("sha")
    file_path = record.get("path")

    if not all(
        isinstance(value, str) and value
        for value in (github_url, repo, sha, file_path)
    ):
        raise ValueError(
            "Record {} must contain non-empty url, repo, sha, and path fields"
            .format(record_index)
        )

    parsed_url = urlsplit(github_url)
    if parsed_url.scheme != "https" or parsed_url.hostname != "github.com":
        raise ValueError(
            "Record {} has an unsupported GitHub URL: {}".format(
                record_index,
                github_url,
            )
        )

    path_parts = [
        unquote(part)
        for part in parsed_url.path.strip("/").split("/")
    ]
    if (
        len(path_parts) < 5
        or path_parts[2] != "blob"
        or "/".join(path_parts[:2]) != repo
        or path_parts[3] != sha
        or "/".join(path_parts[4:]) != file_path
    ):
        raise ValueError(
            "Record {} GitHub URL does not match its repo, sha, and path "
            "fields: {}".format(record_index, github_url)
        )

    safe_repo = "/".join(quote(part, safe="") for part in repo.split("/"))
    safe_path = quote(file_path, safe="/")
    return "https://raw.githubusercontent.com/{}/{}/{}".format(
        safe_repo,
        quote(sha, safe=""),
        safe_path,
    )


def fetch_source(url, timeout, retries, max_file_bytes):
    request = Request(
        url,
        headers={"User-Agent": "SECON-Ruby-Call-Extractor/1.0"},
    )
    last_error = None

    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                content = response.read(max_file_bytes + 1)
            if len(content) > max_file_bytes:
                raise SourceFetchError(
                    "Source file exceeds the {} byte limit".format(
                        max_file_bytes
                    )
                )
            return content.decode("utf-8", errors="replace")
        except HTTPError as error:
            last_error = "HTTP {} {}".format(error.code, error.reason)
            if error.code not in TRANSIENT_HTTP_STATUS or attempt == retries:
                break
        except (URLError, TimeoutError, OSError) as error:
            last_error = str(error)
            if attempt == retries:
                break

        time.sleep(min(2 ** attempt, 8))

    raise SourceFetchError("{}: {}".format(url, last_error))


def node_text(source_bytes, node):
    return source_bytes[node.start_byte:node.end_byte].decode(
        "utf-8",
        errors="replace",
    )


def walk_named_nodes(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.named_children))


def extract_called_definitions(parser, candidate_code, source_code):
    candidate_bytes = candidate_code.encode("utf-8")
    source_bytes = source_code.encode("utf-8")
    candidate_tree = parser.parse(candidate_bytes)
    source_tree = parser.parse(source_bytes)

    called_names = []
    seen_names = set()
    for node in walk_named_nodes(candidate_tree.root_node):
        if node.type != "call":
            continue
        method_node = node.child_by_field_name("method")
        if method_node is None:
            continue
        method_name = node_text(candidate_bytes, method_node)
        if method_name not in seen_names:
            called_names.append(method_name)
            seen_names.add(method_name)

    definitions = {}
    for node in walk_named_nodes(source_tree.root_node):
        if node.type not in METHOD_DEFINITION_TYPES:
            continue
        name_node = node.child_by_field_name("name")
        if name_node is None:
            continue
        method_name = node_text(source_bytes, name_node)
        definitions.setdefault(method_name, []).append(
            node_text(source_bytes, node)
        )

    found = []
    seen_definitions = set()
    for method_name in called_names:
        for definition in definitions.get(method_name, []):
            if definition not in seen_definitions:
                found.append(definition)
                seen_definitions.add(definition)

    has_parse_error = (
        candidate_tree.root_node.has_error
        or source_tree.root_node.has_error
    )
    return found, has_parse_error


def read_jsonl_batches(input_path, batch_size):
    batch = []
    record_index = 0
    with input_path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(
                    "JSONL line {} must contain an object".format(line_number)
                )
            batch.append((record_index, record))
            record_index += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def process_batch(
    batch,
    parser,
    executor,
    timeout,
    retries,
    max_file_bytes,
):
    urls_by_record = {}
    for record_index, record in batch:
        if not isinstance(record.get("code"), str):
            raise ValueError(
                "Record {} is missing a string 'code' field".format(
                    record_index
                )
            )
        urls_by_record[record_index] = raw_source_url(record, record_index)

    unique_urls = list(dict.fromkeys(urls_by_record.values()))
    source_futures = {
        url: executor.submit(
            fetch_source,
            url,
            timeout,
            retries,
            max_file_bytes,
        )
        for url in unique_urls
    }

    sources = {}
    for url, future in source_futures.items():
        try:
            sources[url] = (future.result(), None)
        except SourceFetchError as error:
            sources[url] = (None, str(error))

    results = []
    parse_error_count = 0
    fetch_error_count = 0
    for record_index, record in batch:
        raw_url = urls_by_record[record_index]
        source_code, fetch_error = sources[raw_url]
        output_record = dict(record)
        output_record["called_functions"] = []
        output_record.pop("called_functions_error", None)
        output_record.pop("called_functions_parse_error", None)

        if fetch_error:
            output_record["called_functions_error"] = fetch_error
            output_record["called_functions_source"] = "candidate_code_fallback"
            fetch_error_count += 1
            LOGGER.warning(
                "Record %d: GitHub source unavailable; extracting from the "
                "candidate snippet instead: %s",
                record_index,
                fetch_error,
            )
            source_code = record["code"]
        else:
            output_record["called_functions_source"] = "github_source"

        definitions, has_parse_error = extract_called_definitions(
            parser,
            record["code"],
            source_code,
        )
        output_record["called_functions"] = definitions
        if has_parse_error:
            output_record["called_functions_parse_error"] = True
            parse_error_count += 1

        results.append(output_record)

    return results, fetch_error_count, parse_error_count


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Find Ruby method definitions in each candidate's GitHub source "
            "file for methods called by the candidate."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=REPOSITORY_ROOT / "dataset" / "ruby" / "codebase.jsonl",
        help="Input Ruby codebase JSONL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output JSONL; defaults to <input stem>_with_called_functions.jsonl "
            "next to the input file."
        ),
    )
    parser.add_argument(
        "--language-library",
        type=Path,
        default=REPOSITORY_ROOT / "parser" / "my-languages.so",
        help="Legacy Tree-sitter shared library containing the Ruby grammar.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=10 * 1024 * 1024,
        help="Maximum downloaded source file size (default: 10 MiB).",
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = args.input.with_name(
            "{}_with_called_functions.jsonl".format(args.input.stem)
        )

    if args.input.resolve() == args.output.resolve():
        parser.error("--output must not overwrite --input")
    if args.workers <= 0 or args.batch_size <= 0:
        parser.error("--workers and --batch-size must be greater than zero")
    if args.timeout <= 0 or args.retries < 0 or args.max_file_bytes <= 0:
        parser.error(
            "--timeout and --max-file-bytes must be positive; "
            "--retries must not be negative"
        )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    ruby_parser = create_parser(args.language_library)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    total_records = 0
    total_fetch_errors = 0
    total_parse_errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        with args.output.open("w", encoding="utf-8", newline="\n") as output_file:
            for batch in read_jsonl_batches(args.input, args.batch_size):
                results, fetch_errors, parse_errors = process_batch(
                    batch,
                    ruby_parser,
                    executor,
                    args.timeout,
                    args.retries,
                    args.max_file_bytes,
                )
                for record in results:
                    output_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                output_file.flush()
                total_records += len(results)
                total_fetch_errors += fetch_errors
                total_parse_errors += parse_errors
                LOGGER.info(
                    "Processed %d records (%d source fallbacks, %d parse "
                    "warnings so far)",
                    total_records,
                    total_fetch_errors,
                    total_parse_errors,
                )

    LOGGER.info(
        "Wrote %d records to %s; source fallbacks=%d, parse warnings=%d",
        total_records,
        args.output,
        total_fetch_errors,
        total_parse_errors,
    )


if __name__ == "__main__":
    main()
