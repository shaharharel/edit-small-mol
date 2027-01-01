"""Portable renderer adapter. Only the PDF lookup path and render root are injected."""
import sys
from pathlib import Path

if __name__=='__main__':
    sys.path.insert(0,sys.argv.pop(1))
    import page_render
    page_render.pdf_index([str(Path.cwd()/'pdfs')],refresh=True)
    page_render.REPO=str(Path.cwd())
    page_render.main()
