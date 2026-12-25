# Clarifications to the contract

Three points, and nothing else. `RULES.md` is unchanged and remains the specification; where
this file appears to differ from the contract, **the contract wins**.

## 1. A non-numeric reported result is still an outcome

If the paper reports a result that is not a number — `inactive`, `inact`, `no suppression`,
`no inhibition`, `>5000 nM`, `<0.2` — that is an outcome. Record it in `value_after` (or
`value_before`) **verbatim, as the paper prints it**. Do not leave the outcome off the pair,
and do not put it in a note instead of the value field.

The measurement is real whether or not it is a number, and an edit that abolishes activity is
as informative as one that improves it.

## 2. `NT` means not tested

`NT`, `ND`, `n.d.`, `-` and a blank cell usually mean **the compound was not tested on that
assay**. Check the table legend. Record it as a missing measurement, not as a result, and
**never** as inactivity. If a legend genuinely defines the marker as inactivity, record what
that legend says and say so in the note.

A compound never tested and a compound tested and found inactive are different facts.

## 3. Units: copy what is printed, and flag it when the text is damaged

Copy the unit as the table prints it. Where the PDF's text layer is damaged — a bare `µ` with
no `M`, `lM` for `µM`, a missing prefix — read the unit off the **rendered page image** in
`pages/`, record what the page prints, and set `unit_suspect: true`.

Set `unit_suspect: true` whenever you are not certain. A flagged correct unit costs nothing;
an unflagged wrong one is a silent thousand-fold error, and since `mM` and `µM` are both valid
units nothing downstream can catch the substitution for you.
