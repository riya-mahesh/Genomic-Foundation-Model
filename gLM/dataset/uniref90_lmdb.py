import random
import lmdb
from torch.utils.data import Dataset
from datasets import load_from_disk

from gLM.sequences.pairwise_align import align_pair, percent_identity


class Uniref90ArrowDatasetForLMDB(Dataset):
    """
    Training dataset backed by LMDB for fast sequence retrieval.
    Returns (a1, a2, pid) tuples of pairwise-aligned sequences.
    """

    def __init__(self, dataset_path: str, lmdb_path: str):
        super().__init__()
        self.dataset = load_from_disk(dataset_path)
        self.lmdb_path = lmdb_path
        self._env = None

    def _get_env(self):
        if self._env is None:
            self._env = lmdb.open(
                self.lmdb_path,
                readonly=True,
                lock=False,
                subdir=True,
            )
        return self._env

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def _fetch_seq(txn, member_id: str) -> str:
        v = txn.get(member_id.encode("utf-8"))
        if v is None:
            raise KeyError(f"Sequence ID {member_id} not found in LMDB")
        return v.decode("ascii", errors="strict")

    def __getitem__(self, idx):
        ridx = random.randrange(len(self.dataset))
        ex = self.dataset[ridx]
        member_ids = ex["member_ids"]

        if not member_ids or len(member_ids) < 2:
            return self.__getitem__(idx)

        m1, m2 = random.sample(member_ids, 2)
        env = self._get_env()

        with env.begin(write=False) as txn:
            try:
                s1 = self._fetch_seq(txn, m1)
                s2 = self._fetch_seq(txn, m2)
            except KeyError:
                return self.__getitem__(idx)

        a1, a2 = align_pair(s1, s2)
        if len(a1) != len(a2):
            return self.__getitem__(idx)

        pid = percent_identity(a1, a2)
        return (a1, a2, pid)


class Uniref90ArrowEvalDatasetForLMDB(Dataset):
    """
    Deterministic eval dataset backed by LMDB.
    Uses first two members of each cluster for reproducibility.
    """

    def __init__(
        self,
        dataset_path: str,
        lmdb_path: str,
        max_tries: int = 30,
        deterministic_pair: bool = True,
    ):
        super().__init__()
        self.dataset = load_from_disk(dataset_path)
        self.lmdb_path = lmdb_path
        self.max_tries = max_tries
        self.deterministic_pair = deterministic_pair
        self._env = None

    def _get_env(self):
        if self._env is None:
            self._env = lmdb.open(
                self.lmdb_path,
                readonly=True,
                lock=False,
                subdir=True,
                readahead=False,
            )
        return self._env

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def _fetch_seq(txn, member_id: str) -> str:
        v = txn.get(member_id.encode("utf-8"))
        if v is None:
            raise KeyError(f"Sequence ID {member_id} not found in LMDB")
        return v.decode("ascii", errors="strict")

    def __getitem__(self, idx):
        ex = self.dataset[idx]
        member_ids = ex["member_ids"]

        if not member_ids or len(member_ids) < 2:
            raise RuntimeError(f"Cluster at idx={idx} has fewer than 2 members")

        env = self._get_env()

        if self.deterministic_pair:
            m1, m2 = member_ids[0], member_ids[1]
            with env.begin(write=False) as txn:
                try:
                    s1 = self._fetch_seq(txn, m1)
                    s2 = self._fetch_seq(txn, m2)
                except KeyError as e:
                    raise RuntimeError(
                        f"Deterministic pair ({m1}, {m2}) missing from LMDB for idx={idx}"
                    ) from e

            a1, a2 = align_pair(s1, s2)
            if len(a1) != len(a2):
                raise RuntimeError(f"Alignment mismatch at idx={idx}")
            pid = percent_identity(a1, a2)
            return (a1, a2, pid)

        else:
            for _ in range(self.max_tries):
                m1, m2 = random.sample(member_ids, 2)
                with env.begin(write=False) as txn:
                    try:
                        s1 = self._fetch_seq(txn, m1)
                        s2 = self._fetch_seq(txn, m2)
                    except KeyError:
                        continue

                a1, a2 = align_pair(s1, s2)
                if len(a1) != len(a2):
                    continue
                pid = percent_identity(a1, a2)
                return (a1, a2, pid)

            raise RuntimeError(
                f"Failed to get a valid eval sample for idx={idx} after {self.max_tries} tries"
            )