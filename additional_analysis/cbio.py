"""Shared cBioPortal access helpers with correct pagination and a local raw cache.

Raw payloads are cached under data_local/cbio/<study>/ which is git-ignored. Nothing in this
module writes to results/; aggregate outputs are the caller's responsibility.

The pagination matters: /clinical-data returns one row per (sample, attribute), so a study
with 25,040 samples and 50 attributes has ~1.25M rows. A single unpaginated request silently
truncates and yields wrong denominators.
"""
from __future__ import annotations

import json
import os
import tarfile
import time

import pandas as pd
import requests

BASE = "https://www.cbioportal.org/api"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = os.path.normpath(os.path.join(HERE, "..", "data_local", "cbio"))
PAGE = 100_000


def check_archive(path: str, study: str = "", delete_bad: bool = False) -> dict:
    """Verify a cached study tarball is a real archive, not a cached error page.

    The datahub S3 bucket answers some study-bundle URLs with a 243-byte AccessDenied
    XML document and HTTP 403. A download path that writes the response body without
    checking the status caches that document under the bundle's filename, where `tar`
    later fails with an opaque error and the file looks like data in a listing. This
    returns a verdict rather than raising, so a caller can report every bad archive at
    once; nothing in this module reads these bundles (the audits use the API), so the
    check exists to stop a reader reproducing from the bundle path.
    """
    out = {"path": path, "ok": False, "reason": "", "bytes": None, "members": 0}
    if not os.path.exists(path):
        out["reason"] = "missing"
        return out
    out["bytes"] = os.path.getsize(path)
    try:
        with open(path, "rb") as fh:
            magic = fh.read(2)
        if magic != b"\x1f\x8b":                       # gzip magic
            head = open(path, "rb").read(400)
            err = "AccessDenied" if b"AccessDenied" in head else "not gzip"
            out["reason"] = f"{err} ({out['bytes']} bytes, not an archive)"
        else:
            with tarfile.open(path, "r:gz") as tf:
                names = tf.getnames()
            out["members"] = len(names)
            want = f"{study}/meta_study.txt" if study else "meta_study.txt"
            if not any(n.endswith("meta_study.txt") for n in names):
                out["reason"] = f"opens, but no meta_study.txt among {len(names)} members"
            elif study and not any(n == want or n.endswith(want) for n in names):
                out["reason"] = f"archive does not contain {want}"
            else:
                out["ok"] = True
    except Exception as exc:                            # truncated, wrong codec, etc.
        out["reason"] = f"{type(exc).__name__}: {exc}"
    if not out["ok"] and delete_bad:
        os.remove(path)
        out["reason"] += " [deleted]"
    return out


def cache_dir(study: str) -> str:
    d = os.path.join(CACHE_ROOT, study)
    os.makedirs(d, exist_ok=True)
    return d


def _get(path, params=None, timeout=600, retries=3):
    for i in range(retries):
        r = requests.get(f"{BASE}/{path}", params=params or {}, timeout=timeout)
        if r.ok:
            return r
        if r.status_code in (429, 502, 503, 504) and i < retries - 1:
            time.sleep(2 ** i)
            continue
        r.raise_for_status()
    raise RuntimeError("unreachable")


def _post(path, payload, params=None, timeout=900, retries=3):
    for i in range(retries):
        r = requests.post(f"{BASE}/{path}", json=payload, params=params or {}, timeout=timeout)
        if r.ok:
            return r
        if r.status_code in (429, 502, 503, 504) and i < retries - 1:
            time.sleep(2 ** i)
            continue
        r.raise_for_status()
    raise RuntimeError("unreachable")


def paged_get(path, params=None, page_size=PAGE, timeout=600) -> list:
    """GET every page until a short page is returned. Guards against silent truncation."""
    out, page = [], 0
    while True:
        p = dict(params or {})
        p.update({"pageSize": page_size, "pageNumber": page})
        chunk = _get(path, p, timeout=timeout).json()
        out.extend(chunk)
        if len(chunk) < page_size:
            return out
        page += 1
        if page > 500:
            raise RuntimeError(f"pagination runaway on {path} ({len(out)} rows)")


def cached(study: str, name: str, fn):
    """Cache a DataFrame under the study's local raw-cache directory."""
    p = os.path.join(cache_dir(study), f"{name}.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    df = fn()
    df.to_parquet(p, index=False)
    return df


def cached_json(study: str, name: str, fn):
    p = os.path.join(cache_dir(study), f"{name}.json")
    if os.path.exists(p):
        return json.load(open(p))
    obj = fn()
    json.dump(obj, open(p, "w"))
    return obj


def clinical(study: str, kind: str) -> pd.DataFrame:
    """Wide clinical table. kind is 'SAMPLE' or 'PATIENT'. Fully paginated."""
    def fetch():
        rows = paged_get(f"studies/{study}/clinical-data",
                         {"clinicalDataType": kind, "projection": "SUMMARY"})
        return pd.DataFrame(rows)
    long = cached(study, f"clinical_{kind.lower()}_long", fetch)
    idx = "sampleId" if kind == "SAMPLE" else "patientId"
    wide = long.pivot_table(index=idx, columns="clinicalAttributeId", values="value",
                            aggfunc="first")
    if kind == "SAMPLE" and "patientId" in long.columns:
        wide["patientId"] = long.groupby("sampleId").patientId.first()
    return wide


def samples(study: str) -> pd.DataFrame:
    return cached(study, "samples", lambda: pd.DataFrame(
        paged_get(f"studies/{study}/samples")))


def entrez_map(symbols) -> dict:
    r = _post("genes/fetch", sorted(set(symbols)), params={"geneIdType": "HUGO_GENE_SYMBOL"})
    return {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in r.json()}


def mutations(study: str, symbols, profile_suffix="_mutations", tag="mut") -> pd.DataFrame:
    def fetch():
        m = entrez_map(symbols)
        rows = _post(f"molecular-profiles/{study}{profile_suffix}/mutations/fetch",
                     {"sampleListId": f"{study}_all", "entrezGeneIds": sorted(m)},
                     params={"projection": "DETAILED"}).json()
        d = pd.DataFrame(rows)
        if len(d):
            d["symbol"] = d.entrezGeneId.map(m)
        return d
    return cached(study, tag, fetch)


def molecular(study: str, symbols, profile: str, tag: str) -> pd.DataFrame:
    def fetch():
        m = entrez_map(symbols)
        rows = _post(f"molecular-profiles/{profile}/molecular-data/fetch",
                     {"sampleListId": f"{study}_all", "entrezGeneIds": sorted(m)}).json()
        d = pd.DataFrame(rows)
        if len(d):
            d["symbol"] = d.entrezGeneId.map(m)
        return d
    return cached(study, tag, fetch)


def structural_variants(study: str, profile: str, tag="sv") -> pd.DataFrame:
    def fetch():
        rows = _post("structural-variant/fetch",
                     {"molecularProfileIds": [profile], "sampleMolecularIdentifiers": None}).json()
        return pd.DataFrame(rows)
    return cached(study, tag, fetch)


def profiled_samples(study: str, profile: str) -> set:
    """Samples with the profile actually run (profiled flag), not merely present."""
    d = pd.DataFrame(_post("gene-panel-data/fetch",
                           {"sampleListId": f"{study}_all",
                            "molecularProfileIds": [profile]}).json())
    if not len(d) or "profiled" not in d:
        return set()
    return set(d.loc[d.profiled == True, "sampleId"])


def panel_genes(panel_id: str) -> set:
    d = cached_json("_panels", panel_id, lambda: _get(f"gene-panels/{panel_id}").json())
    return {g["hugoGeneSymbol"] for g in d["genes"]}
