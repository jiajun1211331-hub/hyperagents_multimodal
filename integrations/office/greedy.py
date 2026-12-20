"""Greedy selection over whole SpreadsheetBench agent snapshots."""

from dataclasses import dataclass, field


@dataclass
class GreedyChain:
    total: int
    one_based: bool = False
    passed: int | None = None
    lineage: list = field(default_factory=list)
    history: list = field(default_factory=list)
    meta_revisions: int = 0

    @property
    def head(self):
        return self.lineage[-1] if self.lineage else None

    def consider(self, proposal, gate):
        """Consume one completed attempt. Missing results are not losing scores."""
        node = proposal["current_genid"]
        parent = self.head
        expected = len(self.history) if self.history else "initial"
        if self.one_based:
            expected = len(self.history) + 1
        if node != expected or proposal["parent_genid"] != parent:
            raise ValueError(f"unexpected greedy proposal {node} from {proposal['parent_genid']}")
        previous = self.passed
        passed = None
        if proposal["valid_proposal"]:
            passed = gate["passed"]
            if (gate["total"] != self.total or self.total <= 0 or type(passed) is not int
                    or not 0 <= passed <= self.total):
                raise ValueError(f"incomplete Gate evaluation for {node}")
            if previous is None:
                reason = "initial"
            elif passed > previous:
                reason = "improved"
            else:
                reason = "tie" if passed == previous else "regressed"
        elif parent is None:
            raise ValueError("initial snapshot must be valid")
        else:
            reason = "invalid"

        accepted = reason in ("initial", "improved")
        meta_changed = proposal.get("meta_changed", "meta_agent.py" in proposal["changed"])
        if accepted:
            self.lineage.append(node)
            self.passed = passed
            self.meta_revisions += int(meta_changed)
        self.history.append(dict(
            generation=node, parent=parent, accepted=accepted, reason=reason,
            parent_score=None if previous is None else previous / self.total,
            candidate_score=None if passed is None else passed / self.total,
            incumbent=self.head, lineage_depth=len(self.lineage) - 1,
            meta_changed=meta_changed, meta_revision_count=self.meta_revisions,
        ))
