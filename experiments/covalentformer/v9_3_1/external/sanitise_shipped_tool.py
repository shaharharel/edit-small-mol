#!/usr/bin/env python3
"""Remove internal provenance from the COMMENTS and DOCSTRINGS of a shipped executable, and prove
that the executable logic is untouched.

WHY THIS EXISTS. The candidate bundle ships two executables the extractor must RUN:
`check_my_submission.py` and `outcome_semantics.py`. They were shipped BYTE-FOR-BYTE, and exempt by
name from the bundle guard's clause 6 (no internal reference in a candidate-facing file), so that
the bytes a candidate runs are the bytes we grade with. That exemption shipped our provenance:
internal paper identifiers, reader identifiers and record coordinates, in comments that do not
merely name a paper but describe the specific defect found in it. An extractor who greps the checker
for their own assigned paper identifier gets a hint about the paper they are about to extract. That
contaminates the confirmation measurement, and it breaks the standing instruction that every worked
example come from OUTSIDE the confirmation cohort and that no previous submission or internal
judgment be exposed.

WHY NOT SIMPLY STRIP THE IDS FROM THE REPO SOURCE. They are our provenance. The comments are the
reason the rules are intelligible to the next person who maintains the checker, and a finding that
cannot be traced to the record it was found on is not a finding. The repo source keeps them.

WHAT REPLACES BYTE-IDENTITY. Byte-identity was never the property that mattered; it was a proxy for
"the candidate runs the code we grade with". A comment cannot change behaviour, so the real property
is FUNCTIONAL IDENTITY, and it can be asserted directly: parse both files, normalise every docstring
to a single placeholder, and compare `ast.dump` of the two trees. Equal trees mean the shipped file
and the repo file compile to the same program -- every statement, every expression, every literal
that reaches a comparison. That is a STRONGER guarantee than byte-equality, because byte-equality
was being satisfied by shipping provenance, and this is satisfied by shipping the program.

WHAT TEACHES IS THE SHAPE OF THE DEFECT, NEVER WHOSE PAPER IT WAS. So a reference is REWRITTEN to a
neutral phrase, not deleted. "doc_17246 4.9(4) -> 6(1) recorded unchanged" becomes "one audited
paper 4.9(4) -> 6(1) recorded unchanged": the defect still teaches, the paper is gone. Whole
comments are deleted only never -- there is no deletion path in this module at all.

CALIBRATION IS THE WHOLE RISK. A first draft of the finding-id pattern, `A-\\d+`, matched
`A-198401`, a genuine Abbott compound code printed in a paper. Rejecting or rewriting a molecule's
real name would be this guard committing the exact fault the release spent the night eliminating.
Every pattern here is bounded so that it cannot reach chemistry:

  internal finding id   `A-1`..`A-39` exist, so two digits BOUND the pattern and `A-198401` is not
                        matched. A compound code carries four or more digits.
  reader id             `a06`, `x12` and the like are matched only as STANDALONE tokens: the
                        lookbehind refuses a preceding word character or backslash, so `4.1x10^-4`
                        (scientific notation, a real comment in `outcome_semantics.py`) and
                        `[\\x00-\\x08]` (live code, a real regex in `check_my_submission.py`) are
                        both left alone.
  compound labels       `7-11`, `16-23`, `(5m-5p)`, `18m -> 18p`, `5 -> 6`, `IC50 = 0.34 mM`,
                        `U+2212` and `a-CH2F` match nothing here and are never touched.

The module REFUSES rather than ships a partial job: after rewriting, it re-scans its own output with
the same detectors and raises if any internal reference survives in a comment or a docstring. A
sanitiser that quietly missed one would be worse than the leak it was written for.

Run standalone to see the counts for a file without writing anything:

    python3 experiments/covalentformer/v9_3_1/external/sanitise_shipped_tool.py <file.py> [...]
"""
from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
import types

# ------------------------------------------------------------------------------------------------
# detectors -- what counts as an internal reference. Used to measure BEFORE, to assert zero AFTER,
# and by the test. Deliberately the bundle guard's clause-6 list, plus the finding-id class that
# clause 6 does not name, so the two agree on what a leak is.
# ------------------------------------------------------------------------------------------------

#: `doc_12345` is the schema example -- the FORMAT of the `paper` field, which external packets also
#: use. It is not an internal paper and it stays.
KEEP_IDS = {'doc_12345'}

DETECTORS: list[tuple[str, str]] = [
    (r'doc_(?!12345(?![0-9]))\d+',                        'internal paper identifier'),
    (r'\bF-R\d+\b',                                       'internal finding identifier'),
    # Bounded to two digits: internal findings run A-1..A-39. `A-198401` is a real Abbott compound
    # code and must pass through untouched, so the pattern refuses a third digit, and refuses a
    # leading word character or hyphen so it cannot bite inside a longer code.
    (r'(?<![\w-])A-\d{1,2}(?![\d-])',                     'internal finding identifier'),
    # Standalone only. The lookbehind is what keeps `4.1x10^-4` and `\x00-\x08` out of it.
    (r'(?<![\\\w])\b[axy]\d\d\b',                         'internal reader identifier'),
    (r'/e\d+/p\d+',                                       'internal record coordinate'),
    (r'\b(?:experiments|data|tests|src|manuscript)/[A-Za-z0-9_]', 'repository path'),
    (r'(?i)\bworkstream\b|\bWS-[A-Z]\b',                  'workstream name'),
    (r'\bv\d+\.\d+(?:\.\d+)?\b',                          'internal version number'),
    # Internal adversarial-test case codes. Bounded to the C1/C2 prefixes that exist, a SINGLE
    # capital, and no trailing word character or hyphen -- so `C1-C4` (an alkyl range) and `C1-H2`
    # are not matched. See the calibration note below for the residual ambiguity.
    (r'\bC[12]-[A-Z](?![\w-])',                           'internal case code'),
    # Internal defect codes. TWO digits are required, which is what keeps `D1`, `D2`, `D3` -- the
    # dopamine receptor subtypes a paper may well name -- out of it.
    (r'\bD\d{2}(?:\.\d+[a-z]?)?\b',                        'internal defect code'),
]


def scan(text: str) -> dict[str, list[str]]:
    """-> {what: [matches]} for every internal reference in `text`."""
    out: dict[str, list[str]] = {}
    for pat, what in DETECTORS:
        hits = []
        for m in re.findall(pat, text):
            s = m if isinstance(m, str) else next((x for x in m if x), '')
            if s and s not in KEEP_IDS:
                hits.append(s)
        if hits:
            out.setdefault(what, []).extend(sorted(set(hits)))
    return {k: sorted(set(v)) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------
# rewrite rules -- ordered, most specific first. Each keeps the sentence readable.
# ------------------------------------------------------------------------------------------------

_ID = r'doc_(?!12345(?![0-9]))\d+'   # the schema placeholder `doc_12345` is NOT an internal paper
_READER = r'(?<![\\\w])[axy]\d\d\b'
#: One record reference: a paper id, optionally prefixed by a reader and optionally followed by an
#: episode/pair coordinate in any of the spellings the comments actually use -- `/e3/p6`, ` e1/p0`,
#: `/e1`. Matched as a UNIT so the replacement reads as one noun phrase instead of three.
_CLUSTER = (r"(?:%s(?:'s)?[/ ]\s*)?%s(?:\s*/\s*e\d+(?:\s*/\s*p\d+)?|\s+e\d+\s*/\s*p\d+)?"
            % (_READER, _ID))
#: A run of them: "doc_14086/e3/p6 and /e3/p11, doc_16893/e1/p103 and /e1/p47, doc_66602/e4/p9".
#: A continuation member may be a bare coordinate, which is why `/e\d+/p\d+` is an alternative here.
_MEMBER = r'(?:%s|/e\d+/p\d+)' % _CLUSTER
_RUN = r"%s(?:(?:,|\s+and|,\s+and|\s+or)\s+%s)*(?:'s)?" % (_MEMBER, _MEMBER)


def _run_replacement(m: re.Match) -> str:
    """One neutral noun phrase for a run of record references, pluralised to match, possessive kept."""
    text = m.group(0)
    poss = text.endswith("'s")
    body = text[:-2] if poss else text
    members = len(re.findall(_ID, body)) + len(re.findall(r'(?<!\w)/e\d+/p\d+', body))
    coordinate = bool(re.search(r'e\d+', body))
    reader = bool(re.search(_READER, body))
    noun = 'record' if coordinate else 'paper'
    if members > 1:
        phrase = 'audited %ss' % noun
    elif reader and not coordinate:
        phrase = "one reader's audited paper"
    else:
        phrase = 'one audited %s' % noun
    if poss:
        phrase += "'s" if not phrase.endswith('s') else "'"
    return phrase


def _finding_replacement(m: re.Match) -> str:
    n = len(re.findall(r'F-R\d+|(?<![\w-])A-\d{1,2}(?![\d-])', m.group(0)))
    return 'two internal findings' if n > 1 else 'an internal finding'


#: `F-R47`, `the F-R47`, `F-R47 / F-R48`, and a trailing annotation parenthetical that exists only to
#: carry the internal version -- `(v9.3.1)`, `(C2-F, v9.3.1)` -- which is consumed with it so the
#: rewritten sentence does not trail an empty aside.
_FINDING_FR = (r'(?:\b(?:the|a|an)\s+)?'
               r'F-R\d+(?:\s*/\s*F-R\d+)*'
               r'(?:\s*\((?:[^()]*?,\s*)?v\d+\.\d+(?:\.\d+)?\))?')

#: `A-\d{1,2}` IS DETECTED AND DELIBERATELY NOT REWRITTEN.
#:
#: Internal findings are numbered A-1..A-39, so a two-digit bound separates them from `A-198401`, a
#: genuine Abbott compound code printed in one of the papers -- the case a first-draft `A-\d+` bit,
#: and the exact fault this release spent a night eliminating. But the bound does not separate
#: `A-7` THE FINDING from `A-7` THE COMPOUND, and nothing in a regex can: both are real spellings and
#: the difference is the sentence around them.
#:
#: Neither tool contains one today (n=0 in both, measured), so rewriting would buy nothing and risk
#: renaming a molecule. So the class stays in DETECTORS -- if a future comment adds one, the
#: zero-residue assertion REFUSES the build and names it -- and stays out of the rewrite rules. A
#: human then rules on whether that token is a finding or a compound. Refusing is the safe failure;
#: silently renaming a compound is not.
#:
#: THE CASE CODES ARE REWRITTEN, AND THAT IS A DIFFERENT CALL FROM `A-n`, DELIBERATELY. All 11
#: occurrences of `C1-H`/`C1-I`/`C2-A`/`C2-F` in the checker are internal case codes (measured), so
#: rewriting buys something real, where rewriting `A-n` bought nothing. The bound is tight -- only
#: the C1/C2 prefixes that exist, a single capital, no trailing word character -- so `C1-C4` and
#: `C1-H2` pass through. The residual ambiguity is a future comment writing `C1-H` to mean a C-H
#: bond at position 1: it would become "an internal case code". That is a cosmetic error in a
#: comment, not a renamed molecule and not a code change, so it is a materially smaller failure than
#: the `A-198401` case -- which would have renamed a compound in shipped prose.


def _rules(current_version: str | None) -> list[tuple[re.Pattern, object]]:
    cur = re.escape(current_version) if current_version else None

    def version_replacement(m: re.Match) -> str:
        v = m.group(0).lstrip('v')
        if cur and re.fullmatch(cur, v):
            return 'this release'
        return 'an earlier release'

    return [
        # Record references first: the longest and the ones whose grammar needs a single phrase.
        (re.compile(_RUN), _run_replacement),
        (re.compile(_FINDING_FR), _finding_replacement),
        # A reader or fault-group id that OPENS an annotation parenthetical -- "fault group (a06,
        # 15 records over 12 papers)". The id is the only internal thing in it; the counts after it
        # are the teaching, so the id goes and the aside stays.
        (re.compile(r'\(\s*(?<![\\\w])[axy]\d\d\s*[,:]\s*'), '('),
        # A cluster broken across two comment lines leaves the reader and its slash dangling at the
        # end of the first -- "at least one of them -- x12/". Drop it: the next line's own reference
        # is rewritten to a noun phrase that completes the sentence.
        (re.compile(r'(?<![\\\w])[axy]\d\d/(?=\s*$)'), ''),
        # Any remaining standalone reader id. A following "'s" is left in place, so `x00's` becomes
        # `one reader's` without a rule of its own.
        (re.compile(r'(?<![\\\w])\b[axy]\d\d\b'), 'one reader'),
        # A repository path, with its glob tail, as one token. A test path keeps the fact that it
        # IS a test -- that is the teaching, and it names no paper.
        (re.compile(r'\btests/[A-Za-z0-9_./*-]*[A-Za-z0-9_*](?:::[A-Za-z0-9_]+)?'),
         'the internal test suite'),
        (re.compile(r'\b(?:experiments|data|src|manuscript)/[A-Za-z0-9_./*-]*'
                    r'[A-Za-z0-9_*]'), 'an internal repository path'),
        (re.compile(r'(?i)\bworkstream\s+([A-Z])\b'), 'another work item'),
        (re.compile(r'(?i)\bWS-[A-Z]\b'), 'another work item'),
        (re.compile(r'(?i)\bworkstream\b'), 'work item'),
        (re.compile(r'\bv\d+\.\d+(?:\.\d+)?\b'), version_replacement),

        #: EVALUATION FRAMING. Not an identifier, which is why an id-shaped detector missed it, and
        #: more consequential than most ids: one shipped comment told the reader there is a
        #: 3,000-paper plan, that they are in a "confirmation cohort", and that THEIR handling of
        #: the very warning being documented is what decides its severity. An extractor who reads
        #: that can change their behaviour precisely because they know it is measured, which is the
        #: one thing a blind confirmation cannot survive. The possessive is what hid it: the earlier
        #: pattern required `cohort` at a word boundary and `cohort's` slipped through, so the
        #: possessive is explicit here and in the audit.
        (re.compile(r"(?i)\b(?:the\s+)?(?:this|that|the|affected|fresh|confirmation)\s+"
                    r"cohort(?:'s)?\b"), 'a measured sample'),
        (re.compile(r"(?i)\bcohort(?:'s)?\b"), 'sample'),
        (re.compile(r'\b3[,.]?000[- ]paper\b'), 'large-scale'),
        (re.compile(r'\b(?:10|12),?\d{3}[- ]paper\b'), 'large-scale'),
        # "(C2-F / C1-I)" -> one phrase; a lone code -> one phrase.
        (re.compile(r'\bC[12]-[A-Z](?![\w-])(?:\s*/\s*C[12]-[A-Z](?![\w-]))+'),
         'two internal case codes'),
        (re.compile(r'\bC[12]-[A-Z](?![\w-])'), 'an internal case code'),
        (re.compile(r'(?:\b(?:the|a|an)\s+)?\bD\d{2}(?:\.\d+[a-z]?)?\b'),
         'an internal defect code'),
    ]


def sanitise_text(text: str, current_version: str | None = None) -> str:
    """Rewrite every internal reference in a span of prose to a neutral phrase."""
    for pattern, repl in _rules(current_version):
        text = pattern.sub(repl, text)
    # NO punctuation tidying. A first draft collapsed an empty `()` left by a substitution, and it
    # also collapsed the REAL one in "(`norm` is main()'s `_norm`.)" -- rewriting a true statement
    # about the code. Any stranded punctuation here is cosmetic; a corrupted code reference is not.
    return text


# ------------------------------------------------------------------------------------------------
# where the prose is: comments, and docstrings, and nothing else
# ------------------------------------------------------------------------------------------------

def _docstring_spans(src: str) -> list[tuple[int, int, int, int]]:
    """(lineno, col, end_lineno, end_col) for every module/class/function docstring."""
    spans = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, 'body', None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                c = body[0].value
                spans.append((c.lineno, c.col_offset, c.end_lineno, c.end_col_offset))
    return spans


def _offsets(src: str) -> list[int]:
    starts, pos = [0], 0
    for line in src.splitlines(keepends=True):
        pos += len(line)
        starts.append(pos)
    return starts


def sanitise_source(src: str, current_version: str | None = None,
                    string_exceptions: tuple[tuple[str, str], ...] = ()) -> tuple[str, dict]:
    """-> (sanitised source, report). Comments, docstrings, and any ENUMERATED string exception.

    `string_exceptions` is a tuple of (old, new) source fragments, each of which must occur EXACTLY
    ONCE. It exists for the one case a prose-only sanitiser cannot otherwise reach: an internal
    identifier inside a live string literal that the program prints. Such a rewrite does change the
    program, so it is never inferred -- it is declared here, applied by exact match, and the identity
    proof is told about it so that the trees must agree everywhere ELSE. An exception that does not
    apply exactly once is a refusal: a silent no-op would leave the identifier shipped while
    reporting success.

    Raises `AssertionError` if any internal reference survives in a comment or a docstring, or if the
    result does not parse. A partial job is a refusal, never a ship.
    """
    starts = _offsets(src)
    edits: list[tuple[int, int, str]] = []

    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            a = starts[tok.start[0] - 1] + tok.start[1]
            b = starts[tok.end[0] - 1] + tok.end[1]
            edits.append((a, b, sanitise_text(src[a:b], current_version)))

    for lineno, col, end_lineno, end_col in _docstring_spans(src):
        a = starts[lineno - 1] + col
        b = starts[end_lineno - 1] + end_col
        raw = src[a:b]
        # Rewrite only INSIDE the quotes, so the quoting and any prefix are untouched.
        m = re.match(r'''^([A-Za-z]*)("""|\'\'\'|"|')''', raw)
        if not m:
            continue
        open_q = m.group(0)
        close_q = m.group(2)
        if not raw.endswith(close_q):
            continue
        inner = raw[len(open_q):len(raw) - len(close_q)]
        edits.append((a + len(open_q), b - len(close_q),
                      sanitise_text(inner, current_version)))

    out, pos = [], 0
    for a, b, new in sorted(edits):
        if a < pos:
            raise AssertionError('overlapping spans at offset %d; refusing to write' % a)
        out.append(src[pos:a])
        out.append(new)
        pos = b
    out.append(src[pos:])
    result = ''.join(out)

    # The enumerated exceptions, by exact match, each exactly once.
    for old_frag, new_frag in string_exceptions:
        n = result.count(old_frag)
        if n != 1:
            raise AssertionError(
                'string exception matched %d times, expected exactly 1: %r. An exception that does '
                'not apply is worse than none -- it reports success and ships the identifier.'
                % (n, old_frag[:90]))
        result = result.replace(old_frag, new_frag, 1)

    # The refusal. Re-scan exactly the spans we were responsible for.
    residue = scan(prose_only(result))
    if residue:
        raise AssertionError(
            'sanitiser left an internal reference in a comment or docstring: %r. A partial job is '
            'not shippable -- extend the rewrite rules.' % residue)
    ast.parse(result)  # it must still be Python

    # With an exception in play the live-code residue is part of what this module now answers for,
    # so it is measured and returned rather than left to the caller to discover.
    before, after = scan(prose_only(src)), residue
    return result, {
        'code_residue_before': {k: len(v) for k, v in scan(code_only(src)).items()},
        'code_residue_after': {k: len(v) for k, v in scan(code_only(result)).items()},
        'string_exceptions_applied': len(string_exceptions),
        'before': {k: len(v) for k, v in before.items()},
        'before_examples': {k: v[:8] for k, v in before.items()},
        'after': {k: len(v) for k, v in after.items()},
        'lines_in': len(src.splitlines()),
        'lines_out': len(result.splitlines()),
    }


def prose_only(src: str) -> str:
    """Just the comments and docstrings, concatenated. What this module is responsible for."""
    parts = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            parts.append(tok.string)
    starts = _offsets(src)
    for lineno, col, end_lineno, end_col in _docstring_spans(src):
        parts.append(src[starts[lineno - 1] + col:starts[end_lineno - 1] + end_col])
    return '\n'.join(parts)


_prose_only = prose_only   # the old private name, kept for any existing caller


def code_only(src: str) -> str:
    """Everything this module is NOT responsible for: the program, with its prose removed.

    Used to measure the residue that a comment-and-docstring sanitiser cannot reach -- an internal
    reference inside a live string literal is part of the program, and rewriting it would change the
    behaviour this module exists to leave alone.
    """
    prose = set()
    starts = _offsets(src)
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            prose.add((starts[tok.start[0] - 1] + tok.start[1],
                       starts[tok.end[0] - 1] + tok.end[1]))
    for lineno, col, end_lineno, end_col in _docstring_spans(src):
        prose.add((starts[lineno - 1] + col, starts[end_lineno - 1] + end_col))
    out, pos = [], 0
    for a, b in sorted(prose):
        out.append(src[pos:a])
        pos = b
    out.append(src[pos:])
    return ''.join(out)


# ------------------------------------------------------------------------------------------------
# the proof
# ------------------------------------------------------------------------------------------------

_PLACEHOLDER = '<docstring normalised for comparison>'


def _canonical_tree(src: str, string_exceptions: tuple[tuple[str, str], ...] = ()) -> ast.Module:
    """Parse `src`, normalise every docstring, and apply each declared string exception.

    Applying the exceptions to BOTH sides is what makes the comparison honest. The repo source still
    says `doc_57816`; the shipped copy says the neutral sentence. Substituting the DECLARED old->new
    in both collapses exactly that one difference and nothing else -- so if the sanitiser also
    touched any other constant, any other expression or any statement, the dumps still diverge and
    the assertion still fires. The exception buys a hole exactly the shape of the string it names.
    """
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, 'body', None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body[0].value.value = _PLACEHOLDER
    if string_exceptions:
        # The exceptions are SOURCE fragments; adjacent literals have already been concatenated by
        # the parser, so compare on the constant's own text with the quoting stripped out.
        subs = [(_literal_text(o), _literal_text(n)) for o, n in string_exceptions]
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for o, n in subs:
                    if o and o in node.value:
                        node.value = node.value.replace(o, n)
    return tree


def _literal_text(fragment: str) -> str:
    """The prose inside a run of adjacent single-quoted literals, as the parser would join it."""
    return ''.join(re.findall(r"'([^']*)'", fragment))


def _normalised_tree(src: str, string_exceptions: tuple[tuple[str, str], ...] = ()) -> str:
    """`ast.dump` of `src`, docstrings normalised and declared exceptions applied.

    EVERY other string literal is compared verbatim: a rewrite that reached into a live message the
    checker prints, and was not declared, changes this dump and is refused.
    """
    return ast.dump(_canonical_tree(src, string_exceptions))


def assert_functional_identity(repo_src: str, shipped_src: str, label: str = 'tool',
                               string_exceptions: tuple[tuple[str, str], ...] = ()) -> str:
    """Assert the two sources are the same program, up to the DECLARED exceptions. -> tree digest.

    Raises `AssertionError` naming the first divergence otherwise. This is the guarantee that
    REPLACES byte-identity: a candidate runs the program we grade with, and the proof does not
    require us to ship our provenance to get it.
    """
    import hashlib
    a = _normalised_tree(repo_src, string_exceptions)
    b = _normalised_tree(shipped_src, string_exceptions)
    if a != b:
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        raise AssertionError(
            'AST DIVERGENCE in %s: the shipped tool is not the same program as the repo source. '
            'First difference at character %d:\n  repo    ...%s...\n  shipped ...%s...'
            % (label, i, a[max(0, i - 60):i + 60], b[max(0, i - 60):i + 60]))
    # The stronger form, free: the same compiled code, so even a constant the dump renders alike must
    # agree. Both sides are canonicalised identically before compiling, and compared on a STRUCTURAL
    # signature rather than with `==`.
    #
    # `code.__eq__` factors in source POSITIONS, and positions are not behaviour. Removing an
    # identifier from a comment shifts nothing, but rewriting a declared message string to a
    # different length shifts the column offsets of that line -- which made the raw comparison fail
    # on a program that was provably identical. (Caught by the undeclared-change test, which is the
    # point of having it.) The signature therefore covers the opcodes, the names, the flags and every
    # constant RECURSIVELY, and omits line and column metadata.
    ca = compile(ast.fix_missing_locations(_canonical_tree(repo_src, string_exceptions)),
                 '<repo>', 'exec')
    cb = compile(ast.fix_missing_locations(_canonical_tree(shipped_src, string_exceptions)),
                 '<repo>', 'exec')
    if _code_signature(ca) != _code_signature(cb):
        raise AssertionError('BYTECODE DIVERGENCE in %s: the shipped tool compiles to a different '
                             'program than the repo source.' % label)
    return hashlib.sha256(a.encode('utf-8')).hexdigest()


def _code_signature(code: types.CodeType) -> tuple:
    """Everything about a code object that is the PROGRAM, and nothing that is only its position.

    Opcodes, arity, flags, names and constants -- the last recursively, so a nested function body is
    compared as a program too and not by object identity. Line and column tables are excluded: they
    move when a comment is removed, and moving a comment is not changing the program.
    """
    return (
        code.co_name, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
        code.co_flags, code.co_nlocals, code.co_stacksize, code.co_code,
        code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
        tuple(_code_signature(c) if isinstance(c, types.CodeType) else (type(c).__name__, c)
              for c in code.co_consts),
    )


def _strip_docstrings(src: str) -> ast.Module:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, 'body', None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body[0].value.value = _PLACEHOLDER
    return ast.fix_missing_locations(tree)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    for path in argv:
        src = open(path, encoding='utf-8').read()
        out, report = sanitise_source(src, current_version='9.3.1')
        digest = assert_functional_identity(src, out, path)
        print('%s' % path)
        for what, n in sorted(report['before'].items()):
            print('  %-30s %3d -> %d  %s' % (what, n, report['after'].get(what, 0),
                                             ', '.join(report['before_examples'][what][:4])))
        print('  %-30s %s' % ('AST identical, tree sha256', digest[:16]))
        residue = scan(code_only(out))
        if residue:
            print('  RESIDUE IN LIVE CODE (not this module\'s remit, reported not rewritten):')
            for what, v in sorted(residue.items()):
                print('      %-26s n=%d  %s' % (what, len(v), ', '.join(v[:6])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
