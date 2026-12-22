"""
Source provenance for CV grouping.

The twelve K7-Xn peptides (``KKKKKKK`` plus a three-residue tail) come from one
study, 10.1021/acs.biomac.2c01148. Earlier copies of the xlsx gave them twelve
consecutive DOIs (...2c01148 to ...2c01159, the suffix incremented per row), so
grouping by the raw link would scatter one family across CV folds.
:func:`canonical_source` collapses them to one source, and
``scripts/audit_data.py`` checks that it still does.
"""
from __future__ import annotations

import re

import pandas as pd

_K7_INCREMENTED_DOI_RE = re.compile(r'acs\.biomac\.2c011(4[89]|5\d)\b')
K7_CANONICAL_SOURCE = 'biomac_2c01148_nonionic_aa_coacervation'

#: Crossref registration of each K7 DOI, checked 2026-09-11. Registered is not
#: correct provenance: only 2c01148 describes these peptides.
KNOWN_DOI_STATUS = {
    '10.1021/acs.biomac.2c01148': True,   # the single real K7-Xn study
    '10.1021/acs.biomac.2c01149': False,  # not registered
    '10.1021/acs.biomac.2c01150': True,   # real, unrelated (SpyTag display)
    '10.1021/acs.biomac.2c01151': False,  # not registered
    '10.1021/acs.biomac.2c01152': False,  # not registered
    '10.1021/acs.biomac.2c01153': True,   # real, unrelated (polyelectrolyte brush)
    '10.1021/acs.biomac.2c01154': False,  # not registered
    '10.1021/acs.biomac.2c01155': True,   # real, unrelated (microneedles)
    '10.1021/acs.biomac.2c01156': True,   # real, unrelated (secondary structure)
    '10.1021/acs.biomac.2c01157': True,   # real, unrelated (silk fibroin)
    '10.1021/acs.biomac.2c01158': True,   # real, unrelated (disordered domain)
    '10.1021/acs.biomac.2c01159': False,  # not registered
    '10.1021/jacs.1c01148': True,         # real, genuinely distinct source
}

#: The one DOI in the K7 block that actually describes these peptides.
K7_REAL_DOI = '10.1021/acs.biomac.2c01148'


def canonical_source(article_link) -> str | None:
    """Canonical source id for an ``Article link``, or None when it is missing."""
    if article_link is None or pd.isna(article_link):
        return None
    link = str(article_link)
    if _K7_INCREMENTED_DOI_RE.search(link):
        return K7_CANONICAL_SOURCE
    return link


def resolve_doi(doi: str, timeout: int = 30, retries: int = 3,
                mailto: str | None = None) -> tuple[bool | None, str]:
    """
    Query Crossref for ``doi``. Returns ``(status, title)``.

    ``status`` is True (registered), False (HTTP 404) or None when the request
    failed (rate limit, server error, no network): a failed request is not
    evidence of a missing record. 429s are retried with a backoff; ``mailto``
    opts into Crossref's polite pool.
    """
    import json
    import time
    import urllib.error
    import urllib.request

    agent = 'llps-graph/1.0' + (f' (mailto:{mailto})' if mailto else '')
    request = urllib.request.Request(
        f'https://api.crossref.org/works/{doi}', headers={'User-Agent': agent})

    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                message = json.load(r)['message']
            return True, message.get('title', ['(untitled)'])[0]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False, '(not registered)'
            if e.code == 429 and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            return None, f'(unresolved: HTTP {e.code})'
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            return None, f'(unresolved: {type(e).__name__})'
        except (KeyError, json.JSONDecodeError):
            return None, '(unresolved: malformed response)'
    return None, '(unresolved: retries exhausted)'
