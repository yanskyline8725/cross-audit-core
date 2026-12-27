"""ManualFileAdapter: lossless import of human-supplied Markdown opinions.

This is the manual / escape-hatch channel of Cross-Audit: answers produced
elsewhere (e.g. ChatGPT or Gemini web UIs) are dropped in as Markdown
files and wrapped into standard :class:`ModelOpinion` objects without
losing a single byte.  The original file bytes are copied verbatim into
the run directory and ``content_sha256`` is always computed over the raw
bytes.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

from ..bundler import split_lines
from ..schema import AuditStatus, DecisionDraft, ModelOpinion, SourceRef


class OpinionImportError(Exception):
    """Raised when an opinion file or run directory cannot be imported."""


class ManualFileAdapter:
    """Import standalone Markdown answer files as ModelOpinion objects."""

    def import_opinion(
        self,
        path: str | Path,
        advisor_id: str,
        model_label: str | None = None,
    ) -> ModelOpinion:
        """Read one Markdown file losslessly into a ModelOpinion."""

        p = Path(path)
        try:
            raw = p.read_bytes()
        except OSError as exc:
            raise OpinionImportError(
                f"cannot read opinion file: {p} ({exc})"
            ) from exc
        try:
            text = raw.decode("utf-8")  # strict, lossless
        except UnicodeDecodeError as exc:
            raise OpinionImportError(
                f"opinion file is not valid UTF-8: {p} ({exc})"
            ) from exc

        digest = hashlib.sha256(raw).hexdigest()
        lines = split_lines(text)
        source_ref = SourceRef(
            vault_id="manual-import",
            relative_path=p.name,
            heading_path=[],
            line_start=1,
            line_end=len(lines),
            content_sha256=digest,
        )
        return ModelOpinion(
            advisor_id=advisor_id,
            model_label=model_label or advisor_id,
            raw_markdown=text,
            content_sha256=digest,
            source_ref=source_ref,
            imported_via="manual",
        )

    def import_into_run(
        self,
        run_dir: str | Path,
        opinions: dict[str, str | Path],
    ) -> list[ModelOpinion]:
        """Import ``{advisor_id: file_path}`` into an existing run directory.

        Copies each source file byte-for-byte to
        ``<run_dir>/opinions/<advisor_id>.md``, writes the ModelOpinion
        JSON next to it, registers the advisors on the run's
        DecisionDraft and advances the draft through the A-01 state
        machine (``CREATED -> INDEPENDENT_DONE``).

        All files are parsed before anything is written, so a missing or
        undecodable file aborts the import with no partial products.
        """

        run_dir = Path(run_dir)
        draft_path = run_dir / "decision_draft.json"
        if not draft_path.is_file():
            raise OpinionImportError(
                f"not a run directory (missing decision_draft.json): {run_dir}"
            )

        for name in opinions:
            if not re.fullmatch(r"[\w-][\w.-]{0,79}", name):
                raise OpinionImportError("Use a short advisor ID with no path separators")
        # Phase 1: parse everything; any failure aborts with no side effects.
        parsed: list[tuple[str, Path, ModelOpinion]] = [
            (advisor_id, Path(src), self.import_opinion(src, advisor_id))
            for advisor_id, src in opinions.items()
        ]
        draft = DecisionDraft.model_validate_json(
            draft_path.read_text(encoding="utf-8")
        )

        # Phase 2: persist the original bytes plus the ModelOpinion JSON.
        opinions_dir = run_dir / "opinions"
        opinions_dir.mkdir(exist_ok=True)
        results: list[ModelOpinion] = []
        for advisor_id, src_path, opinion in parsed:
            shutil.copyfile(src_path, opinions_dir / f"{advisor_id}.md")
            (opinions_dir / f"{advisor_id}.json").write_text(
                opinion.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            if advisor_id not in draft.opinion_advisor_ids:
                draft.opinion_advisor_ids = [
                    *draft.opinion_advisor_ids,
                    advisor_id,
                ]
            results.append(opinion)

        # Phase 3: advance the state machine via the A-01 gate only.
        if draft.status == AuditStatus.CREATED:
            draft.transition_to(AuditStatus.INDEPENDENT_DONE)
        draft_path.write_text(
            draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return results
