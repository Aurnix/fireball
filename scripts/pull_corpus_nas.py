"""Pull & clean a ~730 MB balanced public HF-modem L4 corpus directly onto AurnixNAS.

Designed to run on AurnixNAS under `/volume1/ai-archive/datasets/hf-ai-modem/` with:
  `nice -n 19 ionice -c 3 HF_XET_HIGH_PERFORMANCE=0 .venv/bin/python pull_corpus_nas.py`

All sources are public & permissively licensed / public domain, pinned in
`clean/CORPUS_MANIFEST.json` for FCC 47 CFR 97.309(a)(4) reproducibility:
  1. prose.txt       (~250 MB) - HuggingFaceFW/fineweb-edu (sample/10BT shard 0)
  2. email.txt       (~150 MB) - corbt/enron-emails (shard 0, From/To/Subject/Body)
  3. chat.txt        (~45 MB)  - OpenAssistant/oasst2 (English multi-turn trees)
  4. code_json.txt   (~160 MB) - bigcode/commitpackft (py/c/json/yaml/md/sh) + github-code-clean
  5. ham_tech_qa.txt (~70 MB)  - StackExchange (ham, dsp, electronics, aviation, outdoors, unix)
  6. noaa_hf.txt     (~35 MB)  - Live public NOAA NWS coastal/high-seas bulletins + diverse HF/ICS-213
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.request

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

BASE_DIR = Path(os.environ.get("HF_CORPUS_DIR", "/volume1/ai-archive/datasets/hf-ai-modem"))
RAW_DIR = BASE_DIR / "raw"
CLEAN_DIR = BASE_DIR / "clean"
SEP = "\n\n<|doc|>\n\n"

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t]{3,}")
_NL_RE = re.compile(r"\n{4,}")


def clean_html_text(s: str) -> str:
    s = html.unescape(s)
    s = _TAG_RE.sub("", s)
    s = _NL_RE.sub("\n\n", s)
    return s.strip()


def dl(repo: str, filename: str) -> Path:
    t0 = time.time()
    p = Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            repo_type="dataset",
            local_dir=str(RAW_DIR / repo.replace("/", "__")),
        )
    )
    print(f"  [dl] {repo}/{filename} -> {p.stat().st_size/1e6:.1f} MB ({time.time()-t0:.1f}s)", flush=True)
    return p


def write_docs_capped(out_path: Path, doc_iter, max_bytes: int) -> dict:
    written = 0
    n_docs = 0
    h = hashlib.sha256()
    with out_path.open("wb") as f:
        for doc in doc_iter:
            if not doc:
                continue
            b = (doc.strip() + SEP).encode("utf-8", errors="ignore")
            if len(b) < 40:
                continue
            f.write(b)
            h.update(b)
            written += len(b)
            n_docs += 1
            if written >= max_bytes:
                break
    info = {
        "file": out_path.name,
        "bytes": written,
        "mb": round(written / 1e6, 2),
        "docs": n_docs,
        "sha256": h.hexdigest(),
    }
    print(f"[done] {out_path.name:<18}: {info['mb']:6.2f} MB ({n_docs:,} docs, sha256={info['sha256'][:12]}...)", flush=True)
    return info


def iter_fineweb_edu(p: Path):
    pf = pq.ParquetFile(p)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for val in tbl.column("text").to_pylist():
            if isinstance(val, str) and len(val) >= 120:
                yield _NL_RE.sub("\n\n", val)


def iter_enron(p: Path):
    pf = pq.ParquetFile(p)
    cols = pf.schema_arrow.names
    print(f"  [enron] columns={cols}", flush=True)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg)
        rows = tbl.to_pylist()
        for r in rows:
            # Handle either pre-formatted message or structured fields
            if "message" in r and isinstance(r["message"], str):
                txt = r["message"]
            else:
                frm = r.get("from") or r.get("sender") or ""
                to = r.get("to") or r.get("recipients") or ""
                if isinstance(to, list):
                    to = ", ".join(str(x) for x in to[:5])
                subj = r.get("subject") or ""
                body = r.get("body") or r.get("text") or ""
                txt = f"From: {frm}\nTo: {to}\nSubject: {subj}\n\n{body}"
            if len(txt) < 80 or len(txt) > 12000:
                continue
            # Strip noisy X-Enron headers if raw RFC822
            lines = [ln for ln in txt.splitlines() if not ln.startswith(("X-", "Mime-", "Content-Transfer-", "Message-ID:"))]
            yield _NL_RE.sub("\n\n", "\n".join(lines))


def iter_oasst2(p: Path):
    with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                tree = json.loads(line)
            except Exception:
                continue
            root = tree.get("prompt")
            if not isinstance(root, dict) or root.get("lang") != "en":
                continue
            # Walk primary thread path
            turns = []
            cur = root
            while cur and len(turns) < 12:
                txt = (cur.get("text") or "").strip()
                role = "User" if cur.get("role") == "prompter" else "Reply"
                if txt and cur.get("lang", "en") == "en":
                    turns.append(f"{role}: {txt}")
                replies = cur.get("replies") or []
                cur = replies[0] if replies else None
            if len(turns) >= 2:
                yield "\n".join(turns)


def iter_code_and_json(cp_paths: list[Path], gh_path: Path):
    # 1. CommitPackFT (Python, C, JSON, YAML, Markdown, Shell): real commit notes + source files
    for p in cp_paths:
        lang = p.parent.name
        count = 0
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                msg = (rec.get("subject") or rec.get("message") or "").strip()
                code = (rec.get("new_contents") or rec.get("old_contents") or "").strip()
                if len(code) < 60 or len(code) > 16000:
                    continue
                yield f"# [{lang}] {msg}\n{code}" if msg else code
                count += 1
                if count >= 8000:
                    break

    # 2. github-code-clean shard 0 (filter to HF-relevant languages)
    wanted_langs = {"Python", "C", "C++", "Shell", "JSON", "YAML", "Markdown", "Makefile"}
    pf = pq.ParquetFile(gh_path)
    cols = pf.schema_arrow.names
    print(f"  [github-code] columns={cols}", flush=True)
    code_col = "code" if "code" in cols else cols[0]
    lang_col = "language" if "language" in cols else None
    for rg in range(pf.num_row_groups):
        take_cols = [code_col] + ([lang_col] if lang_col else [])
        tbl = pf.read_row_group(rg, columns=take_cols)
        for r in tbl.to_pylist():
            if lang_col and r.get(lang_col) not in wanted_langs:
                continue
            c = r.get(code_col) or ""
            if 80 <= len(c) <= 18000:
                yield c


def iter_stackexchange(paths: list[Path]):
    for p in paths:
        site = p.parent.name.replace(".stackexchange.com", "")
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg)
            for r in tbl.to_pylist():
                q = clean_html_text(str(r.get("question") or ""))
                ans_list = r.get("answers") or []
                best_a = ""
                if isinstance(ans_list, list) and ans_list:
                    # Pick highest-scored answer
                    best_item = max(
                        ans_list,
                        key=lambda x: x.get("pm_score", 0) if isinstance(x, dict) else 0,
                    )
                    if isinstance(best_item, dict):
                        best_a = clean_html_text(str(best_item.get("text") or ""))
                if len(q) >= 40 and len(best_a) >= 40:
                    yield f"[{site}] Q: {q}\nA: {best_a}"


def iter_noaa_and_hf(target_bytes: int):
    # 1. Pull broad set of live public NOAA NWS coastal/offshore/high-seas bulletins!
    urls = [
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/high_seas/north_pacific.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/high_seas/north_atlantic.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/high_seas/south_east_pacific.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/offshore/pz/pzz820.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/offshore/pz/pzz825.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/offshore/an/anz805.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/offshore/an/anz815.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/offshore/gm/gmz011.txt",
        "https://tgftp.nws.noaa.gov/data/raw/fz/fzus66.kmtr.cwf.mtr.txt",
        "https://tgftp.nws.noaa.gov/data/raw/fz/fzus66.ksew.cwf.sew.txt",
        "https://tgftp.nws.noaa.gov/data/raw/fz/fzus61.kbox.cwf.box.txt",
        "https://tgftp.nws.noaa.gov/data/raw/fz/fzus62.kmfl.cwf.mfl.txt",
        "https://tgftp.nws.noaa.gov/data/raw/fz/fzus68.pafc.cwf.aer.txt",
        "https://tgftp.nws.noaa.gov/data/raw/sa/saus70.kwbc.metar.txt",
    ]
    noaa_docs: list[str] = []
    for u in urls:
        try:
            with urllib.request.urlopen(u, timeout=6) as resp:
                txt = resp.read(250_000).decode("utf-8", errors="ignore").strip()
                if len(txt) > 100:
                    noaa_docs.append(txt)
        except Exception:
            pass
    print(f"  [noaa] Fetched {len(noaa_docs)} live NWS bulletins ({sum(len(x) for x in noaa_docs)/1024:.1f} KB)", flush=True)
    for d in noaa_docs:
        yield d

    # 2. Diverse synthetic HF QSOs, Winlink emails, ICS-213, APRS & JSON telemetry (disjoint from Monterey test!)
    rng = random.Random(20261229)
    calls = [
        "W1AW", "K2MTR", "N3PAQ", "W4RLY", "K5TEX", "W6SFO", "K7SEA", "N8OHI", "W9CHI", "K0DEN",
        "VE3TOR", "VE7VAN", "G3XJP", "DL1HAM", "JA1YVT", "VK2SYD", "ZL1AKL", "EA4RCH", "F6KOP",
        "W7ORE", "K4FLA", "N1BOS", "W2NYC", "K3BAL", "N5DAL", "W0MIN", "K8DET", "N6LAX", "W3PHL",
    ]
    qths = [
        "Boston MA", "Seattle WA", "Denver CO", "Austin TX", "Portland OR", "San Diego CA",
        "Halifax NS", "Anchorage AK", "Honolulu HI", "Fairbanks AK", "Key West FL", "Duluth MN",
        "Bozeman MT", "Burlington VT", "Asheville NC", "Bend OR", "Flagstaff AZ", "Juneau AK",
    ]
    rigs = ["IC-705", "KX2", "KX3", "FT-891", "IC-7300", "TS-590SG", "G90", "QMX", "FT-818", "IC-7100"]
    ants = ["dipole at 30ft", "quarter-wave vertical", "linked dipole", "random wire", "magnetic loop", "hexbeam"]
    bands = ["80m", "60m", "40m", "30m", "20m", "17m", "15m", "12m", "10m", "6m"]
    grids = ["FN42", "CN87", "DM79", "EM10", "CN85", "DM12", "FN84", "BP51", "BL11", "EL94", "EN36", "DN40"]
    subjects = [
        "Weekly ARES Check-In", "Offshore Passage Position Report", "ICS-213 Field SitRep",
        "Shelter Supply Request", "Weather Observation & Barometer", "POTA Activation Log",
        "Repeater Battery Telemetry", "Trailhead Check-In", "RMS Gateway Propagation Note",
        "Solar Flux & NVIS Band Report", "Emergency Power Generator Status",
    ]
    wx_lines = [
        "Barometer steady at 1016 hPa, light variable breeze 6 kt, broken cumulus at 4500 ft.",
        "Cold front passing with gusts to 28 kt from WSW, heavy rain showers, visibility 3 miles.",
        "Clear skies overnight, temperature 42F, dewpoint 36F, calm seas 2 ft at 9 seconds.",
        "Offshore ridge building, easterly wind 12 to 18 kt, moderate chop, good HF skywave on 20m.",
        "Solar flux 148, A-index 9, K-index 2; 40m regional NVIS open with light static crashes.",
        "High pressure inland, light morning mist lifting by 1000 local, dry conditions on ridge.",
    ]

    emitted = sum(len(x) for x in noaa_docs)
    while emitted < target_bytes:
        c1, c2 = rng.sample(calls, 2)
        q1, q2 = rng.sample(qths, 2)
        g1, g2 = rng.sample(grids, 2)
        band = rng.choice(bands)
        rig = rng.choice(rigs)
        ant = rng.choice(ants)
        pwr = rng.choice([5, 10, 15, 25, 50, 100])
        rst1, rst2 = rng.choice(["559", "579", "599", "56", "58", "59"]), rng.choice(["569", "589", "599", "57", "59"])
        snr = rng.randint(-22, 22)
        freq = rng.choice([3585, 3592, 7042, 7068, 7102, 10132, 14078, 14105, 18104, 21080, 50313])
        utc = f"{rng.randint(0,23):02d}{rng.randint(0,59):02d}Z"
        kind = rng.random()
        if kind < 0.35:
            doc = (
                f"From: {c1}@winlink.org\nTo: {c2}@winlink.org\nSubject: {rng.choice(subjects)}\n\n"
                f"Station {c1} checking in from {q1} ({g1}) at {utc} on {band} ({freq} kHz). "
                f"Running {rig} at {pwr}W into a {ant}. {rng.choice(wx_lines)} "
                f"Battery bank at {rng.uniform(12.1, 13.6):.1f}V, solar charging nominal. 73 de {c1}"
            )
        elif kind < 0.62:
            doc = (
                f"{c1}: CQ CQ DE {c1} {c1} {g1} PSE K\n"
                f"{c2}: {c1} DE {c2} UR {rst1} in {q2} ({g2}), SNR {snr:+d} dB, over.\n"
                f"{c1}: {c2} DE {c1} QSL TU UR {rst2} here in {q1}. Rig {rig} {pwr}W {ant}, over.\n"
                f"{c2}: {c1} DE {c2} roger solid copy on {band}, {rng.choice(wx_lines)} 73 SK."
            )
        elif kind < 0.80:
            doc = (
                f"ICS-213 GENERAL MESSAGE\nTO: {c2} (Net Control, {q2})\nFROM: {c1} ({g1})\n"
                f"DATE: 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} {utc}\n"
                f"SUBJECT: {rng.choice(subjects)}\n"
                f"MESSAGE: All personnel accounted for. Generator fuel {rng.randint(45,98)} pct. "
                f"{rng.choice(wx_lines)} Requesting relay via {band}.\nAPPROVED BY: {c1}"
            )
        else:
            t0 = rng.randint(1700000000, 1790000000)
            lines = [
                json.dumps(
                    {
                        "time": t0 + i * 30,
                        "station": c1,
                        "grid": g1,
                        "band": band,
                        "snr": round(snr + 0.3 * i, 1),
                        "batt_v": round(rng.uniform(11.9, 13.7), 2),
                        "wind_kt": round(rng.uniform(0.0, 32.0), 1),
                        "ok": True,
                    },
                    separators=(",", ":"),
                )
                for i in range(rng.randint(6, 14))
            ]
            doc = "\n".join(lines)
        emitted += len(doc) + len(SEP)
        yield doc


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "buckets": {}}

    print("[1/6] Pulling FineWeb-Edu (clean English prose)...", flush=True)
    p_fw = dl("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet")
    manifest["buckets"]["prose"] = write_docs_capped(CLEAN_DIR / "prose.txt", iter_fineweb_edu(p_fw), 250_000_000)

    print("[2/6] Pulling Enron Emails (real email headers & threads)...", flush=True)
    p_enron = dl("corbt/enron-emails", "data/train-00000-of-00003.parquet")
    manifest["buckets"]["email"] = write_docs_capped(CLEAN_DIR / "email.txt", iter_enron(p_enron), 150_000_000)

    print("[3/6] Pulling OpenAssistant OASST2 (turn-based English chat)...", flush=True)
    p_oasst = dl("OpenAssistant/oasst2", "2023-11-05_oasst2_all.trees.jsonl.gz")
    manifest["buckets"]["chat"] = write_docs_capped(CLEAN_DIR / "chat.txt", iter_oasst2(p_oasst), 45_000_000)

    print("[4/6] Pulling CommitPackFT (py/c/json/yaml/md/sh) + github-code-clean...", flush=True)
    cp_paths = [
        dl("bigcode/commitpackft", f"data/{lang}/data.jsonl")
        for lang in ("python", "c", "json", "yaml", "markdown", "shell")
    ]
    p_gh = dl("codeparrot/github-code-clean", "data/train-00000-of-00880.parquet")
    manifest["buckets"]["code_json"] = write_docs_capped(
        CLEAN_DIR / "code_json.txt", iter_code_and_json(cp_paths, p_gh), 160_000_000
    )

    print("[5/6] Pulling StackExchange (ham, dsp, electronics, aviation, outdoors, unix)...", flush=True)
    se_paths = [
        dl("HuggingFaceH4/stack-exchange-preferences", f)
        for f in (
            "data/ham.stackexchange.com/train-00000-of-00001.parquet",
            "data/dsp.stackexchange.com/train-00000-of-00001.parquet",
            "data/aviation.stackexchange.com/train-00000-of-00001.parquet",
            "data/outdoors.stackexchange.com/train-00000-of-00001.parquet",
            "data/electronics.stackexchange.com/train-00000-of-00004.parquet",
            "data/unix.stackexchange.com/train-00000-of-00004.parquet",
        )
    ]
    manifest["buckets"]["ham_tech_qa"] = write_docs_capped(
        CLEAN_DIR / "ham_tech_qa.txt", iter_stackexchange(se_paths), 75_000_000
    )

    print("[6/6] Pulling live NOAA NWS marine/METAR bulletins + HF/ICS-213/JSON...", flush=True)
    manifest["buckets"]["noaa_hf"] = write_docs_capped(
        CLEAN_DIR / "noaa_hf.txt", iter_noaa_and_hf(35_000_000), 35_000_000
    )

    tot_mb = sum(b["mb"] for b in manifest["buckets"].values())
    manifest["total_mb"] = round(tot_mb, 2)
    (CLEAN_DIR / "CORPUS_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL DONE] Clean balanced corpus ready on AurnixNAS: {tot_mb:.1f} MB in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
