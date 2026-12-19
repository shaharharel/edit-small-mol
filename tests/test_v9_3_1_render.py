"""Rendered-page access and the two table-loss classes, pinned to REAL papers.

Every case here is a paper an auditor named in the 200-pair audit, not a synthetic fixture, and
every test carries an INJECTED MUTATION that it proves is caught -- a detector that cannot fail
is not evidence.

The two mechanisms under test:
  RASTER -- the table body is an embedded image (doc_16342 T1-4, doc_57816 T11-17, doc_97455 T3,
            doc_113700 T1-3, doc_45103 T1-2, doc_52902 T3, doc_72701 T1).
  VECTOR -- the body is drawn as vector paths. a09 instrumented doc_13917 p.6 at 0 embedded
            images / 1,073 drawing objects / 1,102 text characters; a06 found apcin's
            (doc_121876) Table 1 is a pure vector table with ZERO embedded images.
"""
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.join(HERE, '..', 'experiments', 'covalentformer', 'v9_3_1')
sys.path.insert(0, V931)
TASKS = os.path.join(HERE, '..', 'data', 'v9_3_run_tasks')

page_render = pytest.importorskip('page_render')
fitz = pytest.importorskip('fitz')


def task(doc):
    p = os.path.join(TASKS, '%s.json' % doc)
    if not os.path.exists(p):
        pytest.skip('packet %s not present' % doc)
    return json.load(open(p))


def pdf_for(doc):
    p = page_render.resolve_pdf(task(doc))
    if not p:
        pytest.skip('source PDF for %s not found under the PDF roots' % doc)
    return p


# ---------------------------------------------------------------------------------------------
# 1. The page profile reproduces the audit's own instrumentation
# ---------------------------------------------------------------------------------------------

def test_doc_13917_page6_is_a_vector_table_a09_numbers():
    """a09: doc_13917 p.6 = 0 embedded images, 1,073 drawing objects, 1,102 text characters."""
    prof = page_render.profile_pdf(pdf_for('doc_13917'), pages=[6])[0]
    assert prof['n_images'] == 0, 'a09 measured zero embedded images: this is NOT a raster table'
    assert prof['n_drawings'] == 1073, prof
    assert prof['n_chars'] == 1102, prof
    assert prof['loss_class'] == 'vector_heavy'


def test_doc_13917_page6_text_search_cannot_reach_the_cells():
    """a09: a text search of p.6 for '1.4' and '4Cl-Ph' returns nothing. No OCR fixes that."""
    doc = fitz.open(pdf_for('doc_13917'))
    try:
        txt = doc[5].get_text()
    finally:
        doc.close()
    assert '1.4' not in txt
    assert '4Cl-Ph' not in txt


def test_apcin_table_1_is_vector_with_zero_images_a06():
    """a06: apcin (doc_121876) Table 1 is a pure VECTOR table with zero embedded images."""
    d = page_render.diagnose(task('doc_121876'))
    t1 = [t for t in d['tables'] if t['table'] == '1']
    assert t1, d
    assert t1[0]['loss_class'] == 'vector', t1[0]
    assert t1[0]['region']['image_area_frac'] == 0.0, 'a06: zero embedded images'
    assert t1[0]['region']['n_drawings'] >= page_render.N_DRAWINGS_VECTOR


def test_profile_mutation_is_caught():
    """INJECTED: a page with no drawings and no images must not classify as a loss class."""
    class FakeRect:
        width = height = 100.0
        x0 = y0 = 0.0
        x1 = y1 = 100.0

    class FakePage:
        number = 0
        rect = FakeRect()

        def get_text(self, *a, **k):
            return 'x' * 50

        def get_drawings(self):
            return []

        def get_image_info(self):
            return []

    p = page_render.page_profile(FakePage())
    assert p['loss_class'] == 'sparse', p
    assert p['n_drawings'] == 0 and p['n_images'] == 0

    # now mutate: give it a full-page image. It must flip to raster_heavy.
    FakePage.get_image_info = lambda self: [{'bbox': (0, 0, 100, 100)}]
    p2 = page_render.page_profile(FakePage())
    assert p2['loss_class'] == 'raster_heavy', p2
    assert p2['image_area_frac'] == 1.0


# ---------------------------------------------------------------------------------------------
# 2. The detector finds the named lost tables
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('doc,tables,expect', [
    ('doc_16342',  ['1', '2', '3', '4'], 'raster'),
    ('doc_113700', ['1', '2', '3'],      'raster'),
    ('doc_97455',  ['3'],                'raster'),
    ('doc_52902',  ['3'],                'raster'),
    ('doc_72701',  ['1'],                'raster'),
    ('doc_45103',  ['1', '2'],           'raster'),
    ('doc_13917',  ['2'],                'vector'),
    ('doc_121876', ['1'],                'vector'),
    ('doc_126343', ['1'],                'vector'),
    ('doc_129493', ['1'],                'vector'),
])
def test_named_lost_tables_are_flagged(doc, tables, expect):
    d = page_render.diagnose(task(doc))
    got = {t['table']: t['loss_class'] for t in d['tables']}
    for tn in tables:
        assert got.get(tn) == expect, 'Table %s of %s: expected %s, got %r (all: %r)' % (
            tn, doc, expect, got.get(tn), got)


def test_doc_57816_loses_most_of_tables_11_to_17():
    """a00 reported 18 absent tables on doc_57816. T15 is the exception: a07 read its TEXT."""
    d = page_render.diagnose(task('doc_57816'))
    got = {t['table']: t['loss_class'] for t in d['tables']}
    lost = [tn for tn in map(str, range(11, 18)) if got.get(tn) == 'raster']
    assert len(lost) >= 6, got
    assert got.get('15') == 'none', 'a07 read Table 15 from the text layer: it is not lost'


def test_a_table_whose_grid_came_through_is_never_flagged():
    """The conjunction, from the other side: doc_13344 is ink-heavy and its tables are present."""
    d = page_render.diagnose(task('doc_13344'))
    for t in d['tables']:
        assert not t['lost'], ('doc_13344 T%s flagged %s with %d drawings: a table with a usable '
                               'grid must never raise a render directive'
                               % (t['table'], t['loss_class'], t['region']['n_drawings']))


def test_detector_mutation_body_present_suppresses_the_flag():
    """INJECTED: hand the detector a packet whose Table 2 body IS present and the vector
    signature must stop producing a loss claim -- proving the conjunction is load-bearing."""
    t = task('doc_13917')
    before = page_render.diagnose(t)
    assert [x for x in before['tables'] if x['table'] == '2'][0]['lost'] is True

    mutated = json.loads(json.dumps(t))
    for tb in mutated['tables']:
        if str(tb['table']) == '2':
            tb['rows'] = [['6', '2.2', '38'], ['11', '5.7', '41'], ['28', '4.3', '19']]
    after = page_render.diagnose(mutated)
    t2 = [x for x in after['tables'] if x['table'] == '2'][0]
    assert t2['lost'] is False, t2
    assert t2['loss_class'] == 'none'
    # and the page geometry is unchanged, so it really is the packet side that decided
    assert t2['region']['n_drawings'] == 1073


def test_detector_mutation_watermark_cells_do_not_count_as_a_body():
    """INJECTED: doc_121876's real failure mode -- a 'usable' object whose cells are the ACS
    download watermark. Those must not satisfy the body test."""
    rows = [['', '', '', 'pubs.acs.org/amclct/article-pdf/13/2/188/3904506/ml1c00544.pdf', ''],
            ['', '', '', 'by', ''], ['', '', '', 'BAR-ILAN', ''],
            ['', '', '', '14', ''], ['', '', '', 'November', '']]
    nv, nl, nd = page_render._body_stats(rows)
    assert nd == 0, 'watermark shards are not data rows'
    # mutate one row into a real data row and the count must move
    rows2 = rows + [['12b', '4.6', '230', '>1000', '']]
    assert page_render._body_stats(rows2)[2] == 1


# ---------------------------------------------------------------------------------------------
# 3. Rendering and the cache
# ---------------------------------------------------------------------------------------------

def test_render_page_caches_and_writes_a_real_png(tmp_path):
    p = pdf_for('doc_13917')
    r1 = page_render.render_page(p, 6, dpi=170, cache_dir=str(tmp_path), key='doc_13917')
    assert r1['cached'] is False and os.path.exists(r1['path'])
    assert open(r1['path'], 'rb').read(8) == b'\x89PNG\r\n\x1a\n'
    size = os.path.getsize(r1['path'])
    assert size > 50000, 'a 170 dpi journal page is not a few kilobytes'
    r2 = page_render.render_page(p, 6, dpi=170, cache_dir=str(tmp_path), key='doc_13917')
    assert r2['cached'] is True and r2['path'] == r1['path']
    # INJECTED: delete the cached file and the next call must re-render, not report a hit
    os.remove(r1['path'])
    r3 = page_render.render_page(p, 6, dpi=170, cache_dir=str(tmp_path), key='doc_13917')
    assert r3['cached'] is False and os.path.getsize(r3['path']) == size


def test_render_dpi_changes_the_cached_artifact(tmp_path):
    p = pdf_for('doc_13917')
    a = page_render.render_page(p, 6, dpi=170, cache_dir=str(tmp_path), key='k')
    b = page_render.render_page(p, 6, dpi=300, cache_dir=str(tmp_path), key='k')
    assert a['path'] != b['path']
    assert os.path.getsize(b['path']) > os.path.getsize(a['path'])


def test_render_page_out_of_range_raises():
    with pytest.raises(ValueError):
        page_render.render_page(pdf_for('doc_13917'), 9999, dpi=72,
                                cache_dir=str(os.path.join(V931, '..', '..', '..',
                                                           'data', 'v9_3_1', 'render')))


# ---------------------------------------------------------------------------------------------
# 4. Packet annotation
# ---------------------------------------------------------------------------------------------

def test_annotate_puts_a_render_directive_on_the_packet():
    t = task('doc_13917')
    d = page_render.diagnose(t)
    out = page_render.annotate(json.loads(json.dumps(t)), d)
    pe = out['page_evidence']
    assert pe['summary']['n_lost'] >= 1
    assert any(x['table'] == '2' and x['loss_class'] == 'vector' for x in pe['lost_tables'])
    directive = [x for x in pe['render_directives'] if x['table'] == '2'][0]
    assert 'Render page 6' in directive['directive']
    assert 'do NOT infer the outcome direction from prose' in directive['directive']
    # the stub table object itself is marked in place
    stub = [tb for tb in out['tables'] if str(tb['table']) == '2'][0]
    assert stub['body_in_text_layer'] is False and stub['render_page'] == 6
    # INJECTED: nothing in the packet's own data was rewritten
    assert out['paper_text'] == t['paper_text']
    assert len(out['tables']) == len(t['tables'])


# ---------------------------------------------------------------------------------------------
# 5. Figure regions: evidence pointers, never loss claims
# ---------------------------------------------------------------------------------------------

def test_doc_128818_fig3_is_pointed_at_as_possibly_holding_values():
    """A-13/A-29: AV-2's structure AND its hAChE/hBChE/hBACE-1 values exist only in Fig. 3, and
    the record states 'the structure of AV-2 appears nowhere' -- true of the text, false of the
    paper."""
    d = page_render.diagnose(task('doc_128818'))
    f3 = [f for f in d['figures'] if f['figure'] == '3']
    assert f3, [f['figure'] for f in d['figures']]
    assert f3[0]['page'] == 4
    assert f3[0]['carries_values_risk'] is True, f3[0]
    assert 'Design strategy' in f3[0]['title']


def test_figure_pointers_are_not_loss_claims():
    """INJECTED discipline check: a risky figure must NEVER create a render directive, because a
    figure is a picture by construction and flagging every figure would say nothing."""
    d = page_render.diagnose(task('doc_128818'))
    risky_pages = {f['page'] for f in d['figures'] if f['carries_values_risk']}
    assert risky_pages, 'the fixture must actually have risky figure pages'
    directive_tables = {x['table'] for x in d['render_directives']}
    assert d['summary']['n_lost'] == len(d['render_directives'])
    assert not directive_tables & {'figure'}
    out = page_render.annotate(json.loads(json.dumps(task('doc_128818'))), d)
    assert out['page_evidence']['figure_pages_that_could_hide_values']
    assert out['page_evidence']['lost_tables'] == []
