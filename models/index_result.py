from dataclasses import dataclass

@dataclass
class IndexResult:
    repo_name: str
    files: int
    chunks: int
    already_indexed: bool