import random
from torch.utils.data import Dataset
from datasets import load_from_disk

from gLM.sequences.pairwise_align import align_pair, percent_identity
from gLM.sequences.seq_fetcher import SequenceFetcher


class Uniref90ArrowDatasetForFASTA(Dataset):
    """
    Training dataset. Samples random cluster pairs from UniRef90,
    aligns them with parasail, and returns (a1, a2, pid) tuples.

    The dataset ignores the provided idx and samples a random cluster
    on every call — this gives better shuffling over the 3M-step run.
    """

    def __init__(
        self,
        dataset_path: str,
        fasta_path: str,
        idx_db_path: str,
        max_tries: int = 30,
    ):
        super().__init__()
        self.dataset = load_from_disk(dataset_path)
        self.fasta_path = fasta_path
        self.idx_db_path = idx_db_path
        self.max_tries = max_tries
        self._fetcher = None  # lazy init per worker

    def _get_fetcher(self):
        if self._fetcher is None:
            self._fetcher = SequenceFetcher(self.fasta_path, self.idx_db_path)
        return self._fetcher

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        fetch = self._get_fetcher()

        for _ in range(self.max_tries):
            ridx = random.randrange(len(self.dataset))
            ex = self.dataset[ridx]
            member_ids = ex["member_ids"]

            if not member_ids or len(member_ids) < 2:
                continue

            m1, m2 = random.sample(member_ids, 2)

            try:
                s1 = fetch(m1)
                s2 = fetch(m2)
            except KeyError:
                continue

            a1, a2 = align_pair(s1, s2)
            if len(a1) != len(a2):
                continue

            pid = percent_identity(a1, a2)
            return (a1, a2, pid)

        raise RuntimeError("Failed to sample a valid pair after max_tries.")


class Uniref90ArrowEvalDatasetForFASTA(Dataset):
    """
    Deterministic eval dataset. Uses first two members of each cluster
    for reproducibility across eval runs.
    """

    def __init__(
        self,
        dataset_path: str,
        fasta_path: str,
        idx_db_path: str,
        max_tries: int = 30,
        deterministic_pair: bool = True,
    ):
        super().__init__()
        self.dataset = load_from_disk(dataset_path)
        self.fasta_path = fasta_path
        self.idx_db_path = idx_db_path
        self.max_tries = max_tries
        self.deterministic_pair = deterministic_pair
        self._fetcher = None

    def _get_fetcher(self):
        if self._fetcher is None:
            self._fetcher = SequenceFetcher(self.fasta_path, self.idx_db_path)
        return self._fetcher

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        fetch = self._get_fetcher()
        ex = self.dataset[idx]
        member_ids = ex["member_ids"]

        if not member_ids or len(member_ids) < 2:
            raise RuntimeError(f"Cluster at idx={idx} has fewer than 2 members")

        if self.deterministic_pair:
            m1, m2 = member_ids[0], member_ids[1]
            try:
                s1 = fetch(m1)
                s2 = fetch(m2)
            except KeyError as e:
                raise RuntimeError(
                    f"Deterministic pair failed for idx={idx}: ({m1}, {m2})"
                ) from e

            a1, a2 = align_pair(s1, s2)
            if len(a1) != len(a2):
                raise RuntimeError(
                    f"Alignment length mismatch at idx={idx}: ({m1}, {m2})"
                )
            pid = percent_identity(a1, a2)
            return (a1, a2, pid)

        else:
            for _ in range(self.max_tries):
                m1, m2 = random.sample(member_ids, 2)
                try:
                    s1 = fetch(m1)
                    s2 = fetch(m2)
                except KeyError:
                    continue

                a1, a2 = align_pair(s1, s2)
                if len(a1) != len(a2):
                    continue
                pid = percent_identity(a1, a2)
                return (a1, a2, pid)

            raise RuntimeError(f"Failed to sample a valid pair for idx={idx}")