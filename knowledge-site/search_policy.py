"""Deterministic lexical retrieval; matches are candidates, never evidence.

Standalone stdlib module: no RSI install, model, persistent index or test data.
"""
from dataclasses import dataclass
import re
import unicodedata

GLOSSARY_VERSION = 'mechanism-terms-v1'


@dataclass(frozen=True)
class TermGroup:
    key: str
    aliases: tuple[str, ...]
    related: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryPlan:
    normalized: str
    groups: tuple[TermGroup, ...]
    glossary_version: str
    literal_only: bool
    literal: str  # Preserve the pre-normalization substring compatibility path.


_GROUPS = (
    TermGroup('register spilling', ('register spilling', 'register spill', 'spill', 'spills', 'spilling', '寄存器溢出')),
    TermGroup('double buffering', ('double buffering', 'double buffer', '双缓冲')),
    TermGroup('overlap', ('overlap', 'overlaps', 'overlapping', '重叠')),
    TermGroup('online softmax', ('online softmax', '在线 softmax', '在线softmax', '在线归一化')),
    TermGroup('attention', ('attention', '注意力')),
    TermGroup('block', ('block', 'blocks', '分块')),
    TermGroup('reduction', ('reduction', 'reductions', '归约')),
    TermGroup('streaming', ('streaming', '流式')),
    TermGroup('merge', ('merge', 'merging', '合并')),
    TermGroup('baseline', ('baseline', '基线')),
    TermGroup('drift', ('drift', '漂移')),
    TermGroup('timing', ('timing', '计时')),
    TermGroup('cache', ('cache', '缓存')),
    TermGroup('dma', ('dma', 'direct memory access', '直接内存访问'),
              ('transfer', 'data movement', '数据搬运', '传输')),
)
_STOP = frozenset(('a', 'an', 'the', 'is', 'are', 'of', 'for', 'to', 'and', 'or', 'how', 'can'))
_CONNECTORS = frozenset("/.'-")


def _word_char(char):
    return char.isalnum() or char == '_' or unicodedata.category(char).startswith('M')


def _terms(text):
    # Consume Unicode words/identifiers whole, including repeated internal
    # separators; never salvage ASCII fragments from an unsupported word.
    start = None
    for index, char in enumerate(text + ' '):
        if _word_char(char) or start is not None and char in _CONNECTORS:
            if start is None:
                start = index
        elif start is not None:
            yield text[start:index].rstrip("/.'-")
            start = None


def _normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _occurrences(text, term, *, whole_identifier=False):
    def bounded(char):
        return _word_char(char) and not ('㐀' <= char <= '鿿' or '\U00020000' <= char <= '\U0003134f')

    chinese_term = any(_word_char(char) and not bounded(char) for char in term)

    def joined(index, step):
        if whole_identifier:
            while 0 <= index < len(text) and text[index] in _CONNECTORS:
                index += step
        return (0 <= index < len(text)
                and (bounded(text[index]) if chinese_term else _word_char(text[index])))

    for match in re.finditer(re.escape(term), text):
        start, end = match.span()
        if bounded(term[0]) and joined(start - 1, -1):
            continue
        if bounded(term[-1]) and joined(end, 1):
            continue
        yield match


def _matches(text, terms):
    return any(next(_occurrences(text, term), None) is not None for term in terms)


def plan_query(query: str) -> QueryPlan:
    text = _normalize(query)
    literal = query.casefold().strip()
    if not text:
        return QueryPlan(text, (), GLOSSARY_VERSION, True, literal)
    # Category paths are literal identifiers, not an OR of their segments.
    if '/' in text and not any(c.isspace() for c in text):
        return QueryPlan(text, (TermGroup(text, (text,)),), GLOSSARY_VERSION, False, literal)
    occupied = [False] * len(text)
    selected = {}
    aliases = sorted(((alias, group) for group in _GROUPS for alias in group.aliases),
                     key=lambda pair: (-len(pair[0]), pair[0]))
    for alias, group in aliases:
        for match in _occurrences(text, alias, whole_identifier=True):
            start, end = match.span()
            if not any(occupied[start:end]):
                occupied[start:end] = [True] * (end - start)
                selected[group.key] = group
    rest = ''.join(' ' if used else char for char, used in zip(text, occupied))
    for term in _terms(rest):
        if term not in _STOP:
            selected.setdefault(term, TermGroup(term, (term,)))
    if len(selected) > 32:
        return QueryPlan(text, (), GLOSSARY_VERSION, True, literal)
    groups = tuple(selected[key] for key in sorted(selected))
    return QueryPlan(text, groups, GLOSSARY_VERSION, not groups, literal)


def _fields(note):
    titles, body, fence = [note['title']], [], None
    list_indents, list_depth = [], 0
    for original in note['content'].splitlines():
        line, quotes = original.expandtabs(4), 0
        while (fence is None or quotes < fence[1]) and (prefix := re.match(r'^ {0,3}> ?', line)):
            quotes += 1
            line = line[prefix.end():]
        if fence is not None:
            token, depth, indent = fence
            # A list/quote fence also ends when its enclosing container ends.
            if quotes != depth or line.strip() and len(line) - len(line.lstrip()) < indent:
                fence = None
            else:
                close = re.fullmatch(r' {' + str(indent) + ',' + str(indent + 3) + r'}(`{3,}|~{3,}) *', line)
                if close and close[1][0] == token[0] and len(close[1]) >= len(token):
                    fence = None
                body.append(original)
                continue
        # Preserve list containers across blank/continuation lines. A fence's
        # own optional 0..3 spaces are not a container indentation.
        if quotes != list_depth:
            list_indents.clear()
            list_depth = quotes
        leading = len(line) - len(line.lstrip())
        if line.strip():
            while list_indents and leading < list_indents[-1]:
                list_indents.pop()
        indent = list_indents[-1] if list_indents else 0
        rest = line[indent:]
        while prefix := re.match(r'^ {0,3}(?:[-+*]|[0-9]{1,9}[.)]) +', rest):
            indent += prefix.end()
            list_indents.append(indent)
            rest = rest[prefix.end():]
        marker = re.match(r'^ {0,3}(`{3,}|~{3,})(.*)$', rest)
        if marker and (marker[1][0] != '`' or '`' not in marker[2]):
            fence = (marker[1], quotes, indent)
            body.append(original)
        elif heading := re.match(r'^ {0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$', original):
            titles.append(heading[1])
        else:
            body.append(original)
    return ((_normalize('\n'.join(titles)), 6), (_normalize(note['category']), 3),
            (_normalize('\n'.join(body)), 1))


def score_note(note: dict, plan: QueryPlan) -> tuple[int, int, int, int] | None:
    if not plan.normalized:
        return (0, 0, 0, 0)
    original = '\n'.join((note['title'], note['category'], note['content']))
    literal = plan.literal in original.casefold() or plan.normalized in _normalize(original)
    if plan.literal_only:
        return (1, 0, 0, 0) if literal else None
    fields = _fields(note)
    count = primary = related = 0
    for group in plan.groups:
        matched = sum(weight for text, weight in fields if _matches(text, group.aliases))
        if matched:
            count += 1
            primary += matched
            related += sum(weight for text, weight in fields if _matches(text, group.related))
    return (int(literal), count, primary, related) if literal or count else None


def rank_notes(notes: list[dict], query: str) -> list[dict]:
    plan = plan_query(query)
    ranked = [(score, note) for note in notes if (score := score_note(note, plan)) is not None]
    ranked.sort(key=lambda pair: (pair[0], pair[1]['updated'], pair[1]['id']), reverse=True)
    return [note for _, note in ranked]
