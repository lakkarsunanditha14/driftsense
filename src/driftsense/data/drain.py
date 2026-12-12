"""A compact implementation of the Drain log parser (He et al., ICWS 2017).

Drain groups log messages into templates using a fixed-depth tree:

    root -> [number of tokens] -> [first token] -> [second token] -> list of clusters

1. A message is split into tokens on whitespace.
2. The tree is walked by token count, then by the first (depth - 2) tokens. Tokens
   containing digits go down a shared "<*>" branch, because they are probably variables.
3. In the leaf, the most similar cluster is chosen:
       similarity = (positions where template token == message token) / length
   ("<*>" positions in the template do not count as matches).
4. fit():   if similarity >= sim_th the cluster absorbs the message (differing positions
            become "<*>"); otherwise a new cluster is created.
   match(): read-only. The message matches a cluster only if every non-"<*>" template
            token is equal. Otherwise it is UNKNOWN (returns None). This is what we use
            on validation and test data, so the parser never learns from the future.

We implement it ourselves instead of using the drain3 package because drain3's latest
release pins an old `cachetools` that conflicts with MLflow, and the older drain3 that
installs has no read-only match().
"""

from __future__ import annotations

from dataclasses import dataclass, field

WILDCARD = "<*>"
_LEAF = "__clusters__"  # dictionary key that holds the cluster list in a leaf node


@dataclass
class LogCluster:
    cluster_id: int
    tokens: list[str]
    size: int = 0

    @property
    def template(self) -> str:
        return " ".join(self.tokens)


@dataclass
class Drain:
    depth: int = 4
    sim_th: float = 0.5
    max_children: int = 100
    clusters: list[LogCluster] = field(default_factory=list)
    _root: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.depth < 3:
            raise ValueError("depth must be >= 3")

    # ---------- tree navigation ----------
    @staticmethod
    def _branch_key(token: str) -> str:
        return WILDCARD if any(ch.isdigit() for ch in token) else token

    def _leaf(self, tokens: list[str], create: bool) -> list[LogCluster] | None:
        node = self._root.get(len(tokens))
        if node is None:
            if not create:
                return None
            node = self._root[len(tokens)] = {}
        for token in tokens[: self.depth - 2]:
            key = self._branch_key(token)
            if key not in node:
                if not create:
                    if WILDCARD not in node:
                        return None
                    key = WILDCARD
                elif len(node) >= self.max_children:
                    key = WILDCARD
            if key not in node:
                node[key] = {}
            node = node[key]
        if _LEAF not in node:
            if not create:
                return None
            node[_LEAF] = []
        return node[_LEAF]

    # ---------- similarity ----------
    @staticmethod
    def _similarity(template: list[str], tokens: list[str]) -> tuple[float, int]:
        same = sum(1 for t, m in zip(template, tokens, strict=True) if t != WILDCARD and t == m)
        wildcards = template.count(WILDCARD)
        return same / len(tokens), wildcards

    # ---------- public API ----------
    def fit_one(self, message: str) -> LogCluster:
        """Learn from one message; returns the cluster it was assigned to."""
        tokens = message.split()
        leaf = self._leaf(tokens, create=True)
        assert leaf is not None
        best, best_key = None, (-1.0, 0)
        for cluster in leaf:
            sim, wild = self._similarity(cluster.tokens, tokens)
            key = (sim, -wild)  # prefer higher similarity, then fewer wildcards
            if key > best_key:
                best, best_key = cluster, key
        if best is not None and best_key[0] >= self.sim_th:
            best.tokens = [
                t if t == m else WILDCARD for t, m in zip(best.tokens, tokens, strict=True)
            ]
            best.size += 1
            return best
        cluster = LogCluster(cluster_id=len(self.clusters) + 1, tokens=tokens, size=1)
        self.clusters.append(cluster)
        leaf.append(cluster)
        return cluster

    def add_template(self, template: str) -> LogCluster:
        """Insert a known template as-is (no merging), e.g. to rebuild a fitted parser."""
        tokens = template.split()
        leaf = self._leaf(tokens, create=True)
        assert leaf is not None
        cluster = LogCluster(cluster_id=len(self.clusters) + 1, tokens=tokens, size=0)
        self.clusters.append(cluster)
        leaf.append(cluster)
        return cluster

    def fit(self, messages) -> Drain:
        for message in messages:
            self.fit_one(message)
        return self

    def match(self, message: str) -> LogCluster | None:
        """Read-only lookup. Returns None for messages unlike anything seen in fit()."""
        tokens = message.split()
        leaf = self._leaf(tokens, create=False)
        if not leaf:
            return None
        best, best_wild = None, None
        for cluster in leaf:
            if all(t == WILDCARD or t == m for t, m in zip(cluster.tokens, tokens, strict=True)):
                wild = cluster.tokens.count(WILDCARD)
                if best_wild is None or wild < best_wild:  # most specific template wins
                    best, best_wild = cluster, wild
        return best
