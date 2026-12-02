"""Run DocLang OCR on a rendered image."""

import argparse

from . import GenerationLimitError, NativeError, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="input image file (for example, a PNG or JPEG)")
    parser.add_argument("--threads", type=int, default=4, help="number of CPU inference threads (default: 4)")
    parser.add_argument("--cap", type=int, default=1024, help="generation token limit (default: 1024)")
    args = parser.parse_args()
    try:
        print(run(args.image, intra_threads=args.threads, cap=args.cap))
    except (GenerationLimitError, NativeError, OSError, ValueError) as exc:
        parser.exit(1, f"docling-ort: {exc}\n")


if __name__ == "__main__":
    main()
