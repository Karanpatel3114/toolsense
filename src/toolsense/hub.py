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


class PublicRepoError(RuntimeError):
    """The target repo is public; results must stay private until the release."""


def upload_results(folder: Path, repo: str, path_in_repo: str) -> str:
    """Upload a notebook's outputs to the owner's PRIVATE results dataset; return its id.

    Lets the Mac score runs started with Run All (whose files the Kaggle CLI can't fetch).
    """
    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = owner_repo(repo)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not getattr(api.repo_info(repo_id, repo_type="dataset"), "private", False):
        raise PublicRepoError(f"{repo_id} is public; refusing to upload results")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(folder),
        path_in_repo=path_in_repo,
        commit_message=f"Results: {path_in_repo}",
    )
    return repo_id


def upload_model_files(files: list[Path], repo: str, message: str) -> str:
    """Upload files (e.g. GGUF exports) to the owner's PRIVATE model repo; return its id."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    repo_id = owner_repo(repo)
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not getattr(api.repo_info(repo_id, repo_type="model"), "private", False):
        raise PublicRepoError(f"{repo_id} is public; refusing to upload model files")
    ops = [CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f)) for f in files]
    api.create_commit(repo_id, operations=ops, commit_message=message)
    return repo_id
