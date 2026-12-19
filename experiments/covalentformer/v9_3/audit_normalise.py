#!/usr/bin/env python3
"""Strict normaliser for auditor verdict files.

Ten auditors wrote ten JSON dialects. Three parser defects in the earlier scoring
turned real judgements into missing observations and changed headline numbers:

  * `attribution` as {"recorded": ..., "correct": <bool>}      (a00, a01, a05 -- 72 readings)
  * `identity_*`  as {"status": ..., "stereo_class": ...}      (a08 -- 48 readings)
  * numeric sub-fields as ' || '-joined per-outcome tokens     (a08 -- 39 readings,
    including one `direction_correct: "false || true"`, a genuine fault)

The lesson is not "add three more key names". It is that a normaliser which returns
None for an unrecognised shape converts an auditor's judgement into silence, and
silence scores as absence. So: this module RAISES on anything it does not recognise.
A crash is recoverable; a silently dropped defect is not.
"""

class UnknownVerdictShape(ValueError):
    """Raised when a verdict cannot be interpreted. Never return None instead."""

# Keys that carry the verdict itself, across every observed dialect.
VERDICT_KEYS = ('verdict','value','class','label','result','overall','status')
# Keys that are commentary, not verdicts -- present alongside, safely ignored.
SIDECAR_KEYS = ('stereo_class','should_be','recorded','note','notes','reason','reasons',
                'evidence','pdf','pdf_page','comment','detail','basis','quote','rung',
                'leakage_rung','paper_id','confidence','source','where','citation')

# Boolean-ish spellings only. Vocabulary terms such as 'verified', 'supported' or
# 'consistent' must survive AS THEMSELVES: mapping 'verified' onto 'correct' collapses
# the identity vocabulary and loses the distinction between verified, contradicted,
# source_conflict and unverifiable. (A regression test pins this.)
TRUE_TOKENS  = {'true','correct','ok','yes','pass'}
FALSE_TOKENS = {'false','incorrect','wrong','no','fail'}
# Tokens meaning "there is nothing here to judge" -- legitimately not an observation.
NULL_TOKENS  = {'unverifiable','unknown','none','null','not_recorded','not_applicable',
                'n/a','na','not_checked','absent','missing','',}

def _token(s):
    """One lowercase token from a string, tolerating a parenthetical gloss."""
    s = s.strip().lower()
    if '(' in s:                      # 'not_applicable (pIC50)' -> 'not_applicable'
        s = s.split('(', 1)[0].strip()
    return s

def verdict(v, *, field='<field>', strict=True):
    """Reduce an auditor's value to one lowercase verdict token, or None if the
    auditor positively recorded that there was nothing to judge.

    Raises UnknownVerdictShape for a shape this module does not know, so a new
    dialect fails the run instead of quietly deflating a denominator.
    """
    if v is None:
        return None
    if isinstance(v, bool):
        return 'correct' if v else 'incorrect'
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        t = _token(v)
        if ' || ' in v:               # multi-outcome: a defect if ANY component fails
            parts = [_token(p) for p in v.split('||')]
            if any(p in FALSE_TOKENS for p in parts): return 'incorrect'
            if any(p in TRUE_TOKENS  for p in parts): return 'correct'
            if all(p in NULL_TOKENS  for p in parts): return None
            raise UnknownVerdictShape('%s: joined tokens %r' % (field, parts))
        if t in NULL_TOKENS: return None
        if t in TRUE_TOKENS:  return 'correct'
        if t in FALSE_TOKENS: return 'incorrect'
        if len(t.split()) <= 3 and '_' in t or t.isalpha():
            return t                  # a vocabulary term: 'overstated', 'extra_change', ...
        # Free prose in a verdict slot: the auditor wrote an explanation, not a verdict.
        if strict:
            raise UnknownVerdictShape('%s: free prose in a verdict slot: %r' % (field, v[:80]))
        return None
    if isinstance(v, dict):
        for k in VERDICT_KEYS:
            if isinstance(v.get(k), str):
                return verdict(v[k], field=field+'.'+k, strict=strict)
        if isinstance(v.get('correct'), bool):
            return 'correct' if v['correct'] else 'incorrect'
        if all(k in SIDECAR_KEYS for k in v):
            return None               # commentary only, no verdict recorded
        if strict:
            raise UnknownVerdictShape('%s: dict with no verdict key: %r'
                                      % (field, sorted(v)[:8]))
        return None
    if isinstance(v, list):
        if not v: return None
        return verdict(v[0], field=field+'[0]', strict=strict)
    raise UnknownVerdictShape('%s: unsupported type %s' % (field, type(v).__name__))

def numeric(record, *, strict=True):
    """-> {'values','units','direction'} each in {'ok','bad','unknown'}."""
    nc = record.get('numeric_check')
    out = {'values':'unknown','units':'unknown','direction':'unknown'}
    if nc is None:
        return out
    if isinstance(nc, dict):
        for k, v in nc.items():
            kl = k.lower()
            tgt = ('values' if 'value' in kl else 'units' if 'unit' in kl
                   else 'direction' if 'direction' in kl else None)
            if tgt is None:
                continue              # a note or an evidence key, not a judgement
            try:
                t = verdict(v, field='numeric_check.'+k, strict=strict)
            except UnknownVerdictShape:
                if strict: raise
                t = None
            out[tgt] = 'ok' if t=='correct' else 'bad' if t=='incorrect' else 'unknown'
        return out
    t = verdict(nc, field='numeric_check', strict=strict)
    val = 'ok' if t=='correct' else 'bad' if t=='incorrect' else 'unknown'
    return {k: val for k in out}
