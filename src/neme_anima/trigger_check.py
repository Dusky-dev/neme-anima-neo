"""Find trigger words that ended up as tags in kept frames' captions.

Staging puts the owning character's trigger in front of every caption, so
that trigger in a saved caption is redundant. Another character's trigger
in a caption means either a wrong tag, or a frame that belongs in that
character's dataset too: the user decides which.

Only the tag line is looked at. The description line is prose and may well
name a character on purpose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from neme_anima.core_tags import DEFAULT_BLACKLIST, _normalise_tag, _parse_tags
from neme_anima.storage.metadata import MetadataLog
from neme_anima.storage.project import CROP_SUFFIX, Project
from neme_anima.storage.sidecar import read_sidecar

# "+ Also" copies are named ``<original>_dup_<8 hex>`` (and can be copied again).
_COPY_SUFFIX = re.compile(r"(?:_dup_[0-9a-f]{8})+$")


def _key(tag: str) -> str:
    """Tags compare without case, ``_`` vs space, or escaped parentheses."""
    return _normalise_tag(tag.replace("\\", ""))


_GENERIC = frozenset(_key(t) for t in DEFAULT_BLACKLIST)


def trigger_words(trigger: str) -> frozenset[str]:
    """The tags of ``trigger`` that identify the character.

    A trigger can be a list, such as ``1girl, mio``. Generic tags in it
    (``1girl``, ``solo``) describe the image, so they never count as the
    trigger and are never removed.
    """
    return frozenset(_key(t) for t in _parse_tags(trigger)) - _GENERIC


def has_trigger(tag_line: str, words: frozenset[str]) -> bool:
    return bool(words) and words <= {_key(t) for t in _parse_tags(tag_line)}


def strip_trigger(tag_line: str, words: frozenset[str]) -> str:
    """``tag_line`` without the trigger; unchanged if it isn't all there."""
    if not has_trigger(tag_line, words):
        return tag_line
    return ", ".join(t for t in _parse_tags(tag_line) if _key(t) not in words)


def original_name(filename: str) -> str:
    """The frame a "+ Also" copy was made from (or the name itself)."""
    return _COPY_SUFFIX.sub("", filename)


@dataclass
class TriggerCheck:
    checked: int = 0
    # Frames with their own character's trigger: {filename: character_slug}.
    own: dict[str, str] = field(default_factory=dict)
    # Another character's trigger: {(filename, that character): frame's owner}.
    others: dict[tuple[str, str], str] = field(default_factory=dict)


def check_triggers(project: Project) -> TriggerCheck:
    """Scan every kept frame on disk. Reads only."""
    owners: dict[str, str] = {}
    for rec in MetadataLog(project.metadata_path).iter_records():
        if rec.kept and not rec.filename.endswith(CROP_SUFFIX):
            owners[rec.filename] = rec.character_slug
    owners = {
        fn: slug for fn, slug in owners.items()
        if (project.kept_dir / f"{fn}.png").is_file()
    }
    words = {c.slug: trigger_words(c.trigger_token) for c in project.characters}
    # Characters that already have each image, through "+ Also" copies.
    # Their trigger there is expected, so it isn't asked about again.
    holders: dict[str, set[str]] = {}
    for fn, slug in owners.items():
        holders.setdefault(original_name(fn), set()).add(slug)

    out = TriggerCheck(checked=len(owners))
    for fn, owner in owners.items():
        tags, _ = read_sidecar(project.kept_dir / f"{fn}.txt")
        if not tags:
            continue
        own = words.get(owner, frozenset())
        if has_trigger(tags, own):
            out.own[fn] = owner
            # A word two characters share belongs to the frame's owner.
            tags = strip_trigger(tags, own)
        for slug, other in words.items():
            if (
                slug != owner
                and slug not in holders[original_name(fn)]
                and has_trigger(tags, other)
            ):
                out.others[(fn, slug)] = owner
    return out
