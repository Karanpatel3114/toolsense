"""Small Hugging Face Hub helpers shared by the Kaggle entry points."""

from pathlib import Path

from toolsense.config import StrictModel


class HubFile(StrictModel):
    """A file in the owner's private Hub dataset repo, pinned to a revision.

    ``repo`` is the repo name only; the account comes from the logged-in token, so no
    username is written into the public repository.
    """

    repo: str
    revision: str
    filename: str


def owner_repo(name: str) -> str:
    """``<logged-in user>/<name>``, using the token from the environment (a Kaggle Secret)."""
    from huggingface_hub import HfApi

    return f"{HfApi().whoami()['name']}/{name}"


def fetch(file: HubFile, cache_dir: Path) -> Path:
    """Download one pinned file from the owner's private dataset repo."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=owner_repo(file.repo),
            filename=file.filename,
            repo_type="dataset",
            revision=file.revision,
            local_dir=cache_dir,
        )
    )
