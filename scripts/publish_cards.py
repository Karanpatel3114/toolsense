"""Upload the model and dataset cards, and optionally make the release repos public (M12.2-3).

Usage (Mac)::

    uv run python scripts/publish_cards.py            # upload the cards; repos stay private
    uv run python scripts/publish_cards.py --public   # also make the release repos public

Only the release repos are touched: the served GGUF, the shipped adapter and the processed
dataset. Study runs, smoke runs and the results dataset stay private. The cards must have no
unfilled placeholders, and ``--public`` asks for the owner's go-ahead first (security.md:
secret-scan the history before anything goes public).
"""

import argparse
import re
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
MODEL_CARD = ROOT / "docs" / "cards" / "model-card.md"
DATASET_CARD = ROOT / "docs" / "cards" / "dataset-card.md"
RELEASE = [  # (repo name under the owner's account, repo type, card)
    ("toolsense-phi4mini-gguf", "model", MODEL_CARD),
    ("toolsense-phi4mini-sft-plain", "model", MODEL_CARD),
    ("toolsense-data", "dataset", DATASET_CARD),
]
PLACEHOLDER = re.compile(r"\b(TEST_TABLE|BFCL_TABLE|DPO_RESULT|TBD)\b")


def check_card(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if found := sorted(set(PLACEHOLDER.findall(text))):
        raise SystemExit(f"{path.name} still has placeholders: {found}")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true", help="make the release repos public")
    args = parser.parse_args()
    api = HfApi()
    owner = api.whoami()["name"]
    for name, repo_type, card in RELEASE:
        repo = f"{owner}/{name}"
        check_card(card)
        api.upload_file(
            path_or_fileobj=str(card),
            path_in_repo="README.md",
            repo_id=repo,
            repo_type=repo_type,
            commit_message="Add the ToolSense card",
        )
        print(f"card uploaded: {name}")
    if args.public:
        answer = input("Make these repos public? Type 'public' to confirm: ")
        if answer.strip() != "public":
            raise SystemExit("not confirmed; nothing was made public")
        for name, repo_type, _ in RELEASE:
            api.update_repo_settings(f"{owner}/{name}", repo_type=repo_type, private=False)
            print(f"public: {name}")


if __name__ == "__main__":
    main()
