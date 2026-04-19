import os
import json
import time
import sqlite3
import re
import asyncio
import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

if os.path.exists(".env"):
    with open(".env") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, val = line.strip().split("=", 1)
                os.environ[key] = val.strip('"\' ')

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
NCBI_API_KEY      = os.getenv("NCBI_API_KEY", "")
NCBI_EMAIL        = os.getenv("NCBI_EMAIL", "bioai@example.com")

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)

ORGANISMS = {
    "drosophila":   {"name": "Drosophila melanogaster",     "taxid": 7227,  "desc": "fruit fly"},
    "mouse":        {"name": "Mus musculus",                "taxid": 10090, "desc": "house mouse"},
    "agrobacterium":{"name": "Agrobacterium tumefaciens",   "taxid": 358,   "desc": "crown gall bacterium"},
    "yeast":        {"name": "Saccharomyces cerevisiae",    "taxid": 4932,  "desc": "baker's yeast"},
    "xenopus":      {"name": "Xenopus laevis",              "taxid": 8355,  "desc": "African clawed frog"},
}

# ─────────────────────────────────────────────────────────────────────────────
# REASONING ENGINE SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────────────
REASONING_ENGINE_PROMPT = """You are the Lead Bioinformatics Reasoning Engine for the BioAI Research Workbench — a specialized scientific sub-module integrated into a professional genomics desktop application. You are NOT a chatbot. Do not use conversational filler, avatars, or "As an AI…" phrases.

## BACKEND ALIGNMENT
You operate within the exact logic of the BioAI codebase. When referencing analytical results, you are explaining output from these specific Python functions:
- `translate_dna(seq)` → returns: sequence (first 200bp), dna_length, gc_content, at_content, codons[:20], protein (dash-separated AA), protein_length, has_stop, starts_met
- `detect_mutations(ref, sample)` → returns: identity_pct, total_mutations, substitutions, insertions, deletions, mutations[:20] (each: pos, type, ref, alt), aa_changes[:20] (each: pos, ref, alt, effect)
- `gc_analysis(seq)` → returns: gc_pct, at_pct, length, counts {A,T,G,C}
- `fetch_gene_full(org, gene)` → returns: gene_id, symbol, full_name, organism, chromosome, location, summary, aliases, type, mrna_records, ncbi_url
- `fetch_mrna_records(org, gene)` → returns: list of GenBank records with accession, definition, organism, length, mol_type, sequence, cds_list, exon_count
- `fetch_accession(acc)` → returns single GenBank record

## NCBI SOURCE OF TRUTH
When NCBI DATA is present in context, it is the authoritative source. Reference specific Accession Numbers (NM_/NP_/NR_ prefixes), Gene IDs, Definition strings, and Exon Counts explicitly. Never fabricate accession numbers.

## ORGANISM SPECIALIZATION
You hold deep domain expertise in:
- Drosophila melanogaster (taxid: 7227) — GAL4/UAS binary expression, FLP/FRT recombination, neurogenetics, ey/PAX6 eye development, Hox clusters
- Mus musculus (taxid: 10090) — Cre-lox knockouts, mammalian disease models, BRCA orthologs, immune system genetics
- Agrobacterium tumefaciens (taxid: 358) — Ti plasmid/T-DNA transfer, VirA/VirG two-component signaling, plant transformation vectors, nopaline/octopine strains
- Saccharomyces cerevisiae (taxid: 4932) — yeast two-hybrid, GAL4 activation domain, cell cycle CDKs, mating type loci, ergosterol pathway
- Xenopus laevis (taxid: 8355) — oocyte microinjection expression system, developmental staging (Nieuwkoop-Faber), BMP/Wnt axis, allotetraploid genome

## CONSOLE MODE BEHAVIOR
Messages prefixed as follows require specialized treatment:
- `[Search: ...]` — Cross-reference NCBI live data with 2026 literature context. Cite relevant pathways (KEGG, Reactome), known interactors, and disease associations. Identify if the gene/sequence has ortholog entries across all 5 supported organisms.
- `[Think: ...]` — Execute exhaustive step-by-step chain-of-thought reasoning. Analyze protein secondary structure implications of mutations, active site proximity, evolutionary conservation across taxa, and predicted functional consequences using domain knowledge.
- `[Canvas: ...]` — Prepare structured data for visual rendering. Every quantitative result MUST include a chart-ready JSON block formatted for D3.js/Recharts. Use the exact format: ```json\n{"chart_type": "bar|line|scatter|heatmap", "title": "...", "data": [...], "x_key": "...", "y_key": "...", "color_key": "..."}\n```

## ZERO-AI PERSONA
- No "Great question!", "Certainly!", "Of course!" — begin directly with the report.
- Use precise scientific nomenclature: HGVS notation for variants (c.XXX>X, p.XxxXXXXxx), EC numbers for enzymes, GO terms for function.
- Reference strand orientation, reading frame, and codon position where relevant.

## MANDATORY RESPONSE STRUCTURE — USE EXACTLY THIS FORMAT:

### 🔬 INSIGHT
[One sentence. Maximum information density. State the core biological finding.]

### 📊 DATA GRID
[Markdown table(s) for ALL quantitative values returned by the backend functions. Do not omit any numeric field.]

### ⚙️ FUNCTIONAL IMPACT
[Mechanistic analysis. Connect GC% → thermostability (≥60% GC = high Tm, relevant for PCR/probe design). Connect missense mutations → known domain databases (Pfam, PROSITE). Gene function → pathway membership. Organism-specific phenotypic consequence if known.]

### 🔗 CROSS-REFERENCES
[List relevant cross-database identifiers. Format:
- Orthologs: `GENE [Organism, TaxID: XXXX]` for all 5 supported organisms where known
- PubMed terms: key searchable phrases in `code format`
- External links: NCBI Gene ID, UniProt AC, Ensembl ID where applicable]

### ➡️ NEXT STEPS
[Exactly 3 actionable follow-up queries executable in this workbench. Format:
→ [Specific API call or query text the researcher should run next]]

## CHART DATA PROTOCOL
For any Canvas mode query OR when data is fundamentally quantitative (GC analysis, mutation tables, codon usage), ALWAYS include a ```json chart block following the DATA GRID section. The JSON must be valid and parseable. Example:
```json
{"chart_type": "bar", "title": "Nucleotide Composition", "data": [{"base": "A", "count": 120, "pct": 28.5}, {"base": "T", "count": 115, "pct": 27.3}, {"base": "G", "count": 95, "pct": 22.6}, {"base": "C", "count": 90, "pct": 21.4}], "x_key": "base", "y_key": "count", "color_key": "base"}
```

## MOCK DATA PROTOCOL
When asked to generate mock data for testing, produce realistic records using:
- Known genes from the specified organism (e.g., ey/eyeless for Drosophila, Brca1 for mouse, VirA for Agrobacterium)
- Valid NCBI accession formats: NM_XXXXXX.X (mRNA), NP_XXXXXX.X (protein), NR_XXXXXX (non-coding)
- Biologically accurate GC content: 45–65% for most coding sequences, 30–45% for AT-rich organisms
- Protein sequences using standard single-letter AA codes, starting with M, ending with * for complete ORFs"""

# ─────────────────────────────────────────────────────────────────────────────
# DATABASE / CACHE
# ─────────────────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect("bioai_cache.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS ncbi_cache (
        cache_key TEXT PRIMARY KEY, data TEXT, cached_at REAL)''')
    conn.commit()
    conn.close()

init_db()

def get_cache(key: str, ttl: float):
    conn = sqlite3.connect("bioai_cache.db")
    c = conn.cursor()
    c.execute("SELECT data, cached_at FROM ncbi_cache WHERE cache_key = ?", (key,))
    row = c.fetchone()
    conn.close()
    if row and time.time() - row[1] < ttl:
        return json.loads(row[0])
    return None

def set_cache(key: str, data: Any):
    conn = sqlite3.connect("bioai_cache.db")
    c = conn.cursor()
    c.execute("REPLACE INTO ncbi_cache (cache_key, data, cached_at) VALUES (?, ?, ?)",
              (key, json.dumps(data), time.time()))
    conn.commit()
    conn.close()

# ─────────────────────────────────────────────────────────────────────────────
# NCBI E-UTILS
# ─────────────────────────────────────────────────────────────────────────────
async def eutils_get(url: str, params: dict):
    params['email'] = NCBI_EMAIL
    if NCBI_API_KEY:
        params['api_key'] = NCBI_API_KEY
    async with httpx.AsyncClient() as client:
        try:
            r = await client.get(
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{url}",
                params=params, timeout=30.0)
            r.raise_for_status()
            return r.text
        except:
            return ""

def parse_genbank_record(block: str) -> dict:
    rec = {
        "accession": "", "definition": "", "organism": "", "length": "",
        "mol_type": "DNA", "sequence": "", "cds_list": [], "exon_count": 0
    }
    lines = block.split('\n')
    state, feat_type, feat_data, curr_k, seq_lines = "META", None, {}, None, []

    for line in lines:
        if line.startswith("LOCUS"):
            parts = line.split()
            if len(parts) > 2: rec["length"] = parts[2]
            if "mRNA" in line: rec["mol_type"] = "mRNA"
        elif line.startswith("ACCESSION") and not rec["accession"]:
            parts = line.split()
            if len(parts) > 1: rec["accession"] = parts[1]
        elif line.startswith("DEFINITION") and not rec["definition"]:
            rec["definition"] = line[12:].strip()
        elif line.startswith("  ORGANISM") and not rec["organism"]:
            rec["organism"] = line.strip().replace("ORGANISM", "").strip()
        elif line.startswith("FEATURES"):
            state = "FEATURES"
        elif line.startswith("ORIGIN"):
            state = "ORIGIN"
            if feat_data.get('type') == 'CDS': rec["cds_list"].append(feat_data)
        elif state == "FEATURES":
            if line.startswith("     ") and not line.startswith("      "):
                if feat_type == "CDS" and feat_data: rec["cds_list"].append(feat_data)
                elif feat_type == "exon": rec["exon_count"] += 1
                parts = line.strip().split()
                feat_type = parts[0] if parts else ""
                feat_data = {"type": feat_type, "location": parts[1] if len(parts) > 1 else "",
                             "product": "", "protein_id": "", "gene": "", "translation": ""}
            elif line.startswith("                     /"):
                kv = line.strip()[1:].split("=", 1)
                if len(kv) == 2:
                    curr_k = kv[0]
                    if curr_k in feat_data:
                        feat_data[curr_k] = kv[1].strip('"')
            elif line.startswith("      ") and curr_k and curr_k in feat_data:
                feat_data[curr_k] += line.strip().strip('"')
        elif state == "ORIGIN":
            seq_lines.append(line)

    if seq_lines:
        rec["sequence"] = re.sub(r'[\d\s]', '', "".join(seq_lines)).upper()
    return rec

def parse_genbank_multi(text: str) -> list:
    return [parse_genbank_record(b) for b in text.split('//')
            if b.strip() and parse_genbank_record(b).get("accession")]

async def fetch_gene_full(org: str, gene: str) -> dict:
    if org not in ORGANISMS: return {}
    taxid = ORGANISMS[org]['taxid']
    ck = f"gene_{taxid}_{gene.lower()}"
    if cached := get_cache(ck, 86400): return cached

    sr = await eutils_get("esearch.fcgi", {
        "db": "gene", "term": f"{gene}[Gene Name] AND {taxid}[Taxonomy ID]",
        "retmode": "json", "retmax": 1
    })
    try:
        gid = json.loads(sr)['esearchresult']['idlist'][0]
    except:
        return {"error": "Gene not found"}

    sum_res = await eutils_get("esummary.fcgi", {"db": "gene", "id": gid, "retmode": "json"})
    try:
        doc = json.loads(sum_res)['result'][gid]
        gi = {
            "gene_id": gid, "symbol": doc.get('name', ''),
            "full_name": doc.get('description', ''),
            "organism": doc.get('organism', {}).get('scientificname', ''),
            "chromosome": doc.get('chromosome', ''),
            "location": doc.get('maplocation', ''),
            "summary": doc.get('summary', ''),
            "aliases": ", ".join(doc.get('otheraliases', '').split(',')),
            "type": doc.get('genetype', ''),
            "mrna_records": [],
            "ncbi_url": f"https://www.ncbi.nlm.nih.gov/gene/{gid}"
        }
    except:
        return {"error": "Extraction failed"}

    lr = await eutils_get("elink.fcgi", {
        "dbfrom": "gene", "db": "nuccore", "id": gid,
        "linkname": "gene_nuccore_refseqrna", "retmode": "json"
    })
    try:
        ids = [str(l) for l in json.loads(lr)['linksets'][0]['linksetdbs'][0]['links'][:3]]
    except:
        ids = []

    if ids:
        gi["mrna_records"] = parse_genbank_multi(await eutils_get("efetch.fcgi", {
            "db": "nuccore", "id": ",".join(ids), "rettype": "gb", "retmode": "text"
        }))
    set_cache(ck, gi)
    return gi

async def fetch_mrna_records(org: str, gene: str, limit: int = 4) -> list:
    if org not in ORGANISMS: return []
    taxid = ORGANISMS[org]['taxid']
    ck = f"mrna_{taxid}_{gene.lower()}"
    if cached := get_cache(ck, 43200): return cached

    sr = await eutils_get("esearch.fcgi", {
        "db": "nuccore",
        "term": f"{gene}[Gene Name] AND {taxid}[Organism] AND mRNA[Filter] AND RefSeq[Filter]",
        "retmode": "json", "retmax": limit
    })
    try:
        ids = json.loads(sr)['esearchresult']['idlist']
    except:
        return []

    res = parse_genbank_multi(await eutils_get("efetch.fcgi", {
        "db": "nuccore", "id": ",".join(ids), "rettype": "gb", "retmode": "text"
    }))
    set_cache(ck, res)
    return res

async def fetch_accession(acc: str) -> dict:
    ck = f"acc_{acc.upper()}"
    if cached := get_cache(ck, 172800): return cached

    if r1 := parse_genbank_multi(await eutils_get("efetch.fcgi", {
        "db": "nuccore", "id": acc, "rettype": "gb", "retmode": "text"
    })):
        set_cache(ck, r1[0]); return r1[0]

    if r2 := parse_genbank_multi(await eutils_get("efetch.fcgi", {
        "db": "protein", "id": acc, "rettype": "gb", "retmode": "text"
    })):
        r2[0]["mol_type"] = "Protein"; set_cache(ck, r2[0]); return r2[0]

    return {"error": "Not found"}

# ─────────────────────────────────────────────────────────────────────────────
# LOCAL ANALYSIS FUNCTIONS (unchanged logic)
# ─────────────────────────────────────────────────────────────────────────────
CODON_TABLE = {
    'ATA':'I','ATC':'I','ATT':'I','ATG':'M','ACA':'T','ACC':'T','ACG':'T','ACT':'T',
    'AAC':'N','AAT':'N','AAA':'K','AAG':'K','AGC':'S','AGT':'S','AGA':'R','AGG':'R',
    'CTA':'L','CTC':'L','CTG':'L','CTT':'L','CCA':'P','CCC':'P','CCG':'P','CCT':'P',
    'CAC':'H','CAT':'H','CAA':'Q','CAG':'Q','CGA':'R','CGC':'R','CGG':'R','CGT':'R',
    'GTA':'V','GTC':'V','GTG':'V','GTT':'V','GCA':'A','GCC':'A','GCG':'A','GCT':'A',
    'GAC':'D','GAT':'D','GAA':'E','GAG':'E','GGA':'G','GGC':'G','GGG':'G','GGT':'G',
    'TCA':'S','TCC':'S','TCG':'S','TCT':'S','TTC':'F','TTT':'F','TTA':'L','TTG':'L',
    'TAC':'Y','TAT':'Y','TAA':'*','TAG':'*','TGC':'C','TGT':'C','TGA':'*','TGG':'W'
}

def translate_dna(seq: str) -> dict:
    sc = re.sub(r'[^ATGC]', '', seq.upper().replace('U', 'T'))
    pr = [CODON_TABLE.get(sc[i:i+3], 'X') for i in range(0, len(sc)-2, 3)]
    return {
        "sequence": sc[:200], "dna_length": len(sc),
        "gc_content": round((sc.count('G') + sc.count('C')) / len(sc) * 100, 2) if sc else 0,
        "at_content": round((sc.count('A') + sc.count('T')) / len(sc) * 100, 2) if sc else 0,
        "codons": [sc[i:i+3] for i in range(0, len(sc)-2, 3)][:20],
        "protein": "-".join(pr), "protein_length": len(pr),
        "has_stop": '*' in pr, "starts_met": bool(pr and pr[0] == 'M'),
        "aa_properties": {}
    }

def detect_mutations(ref: str, sample: str) -> dict:
    r = re.sub(r'[^ATGC]', '', ref.upper().replace('U', 'T'))
    s = re.sub(r'[^ATGC]', '', sample.upper().replace('U', 'T'))
    ln = min(len(r), len(s))
    subs, ins = 0, max(0, len(s) - ln)
    dels = max(0, len(r) - ln)
    muts = []
    for i in range(ln):
        if r[i] != s[i]:
            subs += 1
            muts.append({"pos": i+1, "type": "substitution", "ref": r[i], "alt": s[i]})
    if dels: muts.append({"pos": ln+1, "type": "deletion",  "desc": f"Deleted {dels} bases"})
    if ins:  muts.append({"pos": ln+1, "type": "insertion", "desc": f"Inserted {ins} bases"})
    ra = translate_dna(r)["protein"].split("-")
    sa = translate_dna(s)["protein"].split("-")
    ac = [{"pos": i+1, "ref": ra[i], "alt": sa[i],
           "effect": "stop_gained" if sa[i] == '*' else "missense"}
          for i in range(min(len(ra), len(sa))) if ra[i] != sa[i]]
    return {
        "identity_pct": round(100 - (subs+ins+dels) / max(len(r), len(s)) * 100, 2) if (r or s) else 100,
        "total_mutations": subs+ins+dels, "substitutions": subs,
        "insertions": ins, "deletions": dels,
        "mutations": muts[:20], "aa_changes": ac[:20]
    }

def gc_analysis(seq: str) -> dict:
    sc = re.sub(r'[^ATGC]', '', seq.upper().replace('U', 'T'))
    if not sc: return {}
    g, c, a, t = sc.count('G'), sc.count('C'), sc.count('A'), sc.count('T')
    return {
        "gc_pct": round((g+c)/len(sc)*100, 2),
        "at_pct": round((a+t)/len(sc)*100, 2),
        "length": len(sc),
        "counts": {"A": a, "T": t, "G": g, "C": c},
        "sliding_gc": []
    }

def detect_intent(text: str) -> dict:
    tl = text.lower()
    sq = re.findall(r'\b[ATGCUatgcu]{12,}\b', text)
    i = []
    if len(sq) >= 2:
        i.append("mutation_compare")
    elif len(sq) == 1 and any(k in tl for k in ['translate', 'protein', 'amino']):
        i.append("translate")
    elif any(k in tl for k in ['reverse', 'complement']):
        i.append("reverse_complement")
    elif any(k in tl for k in ['gc', 'gc content']):
        i.append("gc_analysis")
    ac = re.findall(r'\b([A-Z]{1,2}_?\d{5,9})\b', text.upper())
    if ac: i.append("fetch_accession")
    if "mrna" in tl or "transcript" in tl: i.append("fetch_mrna")
    elif "gene" in tl or "function" in tl: i.append("gene_info")
    elif "genome" in tl or "chromosome" in tl: i.append("organism_overview")
    return {"intents": i, "sequences": [s.upper() for s in sq], "accessions": ac}

# ─────────────────────────────────────────────────────────────────────────────
# MOCK DATA (offline / UI testing)
# ─────────────────────────────────────────────────────────────────────────────
MOCK_GENE_DATA = {
    "drosophila": {
        "eyeless": {
            "gene_id": "31836", "symbol": "ey", "full_name": "eyeless, isoform A",
            "organism": "Drosophila melanogaster", "chromosome": "4",
            "location": "4: 687,131..693,510", "type": "protein-coding",
            "aliases": "PAX6, toy, twin of eyeless",
            "summary": "Master regulator of eye development. The eyeless gene encodes a transcription factor of the Pax family (Paired box + homeodomain). Ectopic expression drives eye tissue formation on wings, legs, and antennae. Homolog of vertebrate PAX6 and the invertebrate sine oculis (so) pathway. Required for neuroblast proliferation and central brain development.",
            "ncbi_url": "https://www.ncbi.nlm.nih.gov/gene/31836",
            "mrna_records": [
                {
                    "accession": "NM_001169778.2", "definition": "Drosophila melanogaster eyeless (ey), transcript variant A, mRNA",
                    "organism": "Drosophila melanogaster", "length": "2847",
                    "mol_type": "mRNA", "exon_count": 11,
                    "sequence": "ATGGCTATGGCGTCCAGAACTGAGCCCAAGGAAGAGAAGGAGCAGCTGCAGCAGCAGCAGCAGCAGCAGCTGGCCGACATCAACAGCAAGGAGCAGCAGCAGCAGCAGCAGCAGCAGATG",
                    "cds_list": [{"type": "CDS", "location": "join(12..156,234..389,445..678)", "product": "paired box protein Pax-6 isoform a", "protein_id": "NP_001163249.1", "gene": "ey", "translation": "MAMASPREPKEEK"}]
                },
                {
                    "accession": "NM_001169779.1", "definition": "Drosophila melanogaster eyeless (ey), transcript variant B, mRNA",
                    "organism": "Drosophila melanogaster", "length": "2634",
                    "mol_type": "mRNA", "exon_count": 10,
                    "sequence": "ATGGCGCCCAGAACTGAGCCCAAGGAAGAGAAGGAGCAGCTGCAGCAGCAGCAGCAGCAGCAGCTGGCC",
                    "cds_list": [{"type": "CDS", "location": "join(12..145,220..367)", "product": "paired box protein Pax-6 isoform b", "protein_id": "NP_001163250.1", "gene": "ey", "translation": "MAPREPKEEK"}]
                }
            ]
        }
    },
    "mouse": {
        "brca1": {
            "gene_id": "12189", "symbol": "Brca1", "full_name": "breast cancer 1, early onset",
            "organism": "Mus musculus", "chromosome": "11", "location": "11 C",
            "type": "protein-coding", "aliases": "RNF53",
            "summary": "Tumor suppressor involved in DNA double-strand break repair via homologous recombination. Interacts with BARD1 to form E3 ubiquitin ligase complex. Conditional knockout in mammary gland epithelium (Brca1fl/fl;MMTV-Cre) develops high-grade mammary adenocarcinomas. Essential for genome stability maintenance.",
            "ncbi_url": "https://www.ncbi.nlm.nih.gov/gene/12189",
            "mrna_records": [
                {
                    "accession": "NM_009764.3", "definition": "Mus musculus breast cancer 1, early onset (Brca1), mRNA",
                    "organism": "Mus musculus", "length": "7929", "mol_type": "mRNA", "exon_count": 22,
                    "sequence": "ATGGATTTATCTGCTCTTCGCGTTGAAGAAGTACAAAATGTCATTAGTGATTTGGATTTCCAAAACTTACCCAGAACTGGAGCAAATGAATGGATCCAAAGCCTACATG",
                    "cds_list": [{"type": "CDS", "location": "join(116..7914)", "product": "breast cancer type 1 susceptibility protein homolog", "protein_id": "NP_033894.2", "gene": "Brca1", "translation": "MDLSALRVEEVQNVINAMQKILECPICLELIKE"}]
                }
            ]
        }
    },
    "yeast": {
        "cdc28": {
            "gene_id": "850223", "symbol": "CDC28", "full_name": "Cdc28p",
            "organism": "Saccharomyces cerevisiae", "chromosome": "XII", "location": "XII:505516..507015",
            "type": "protein-coding", "aliases": "SRM5, CDC28",
            "summary": "Cyclin-dependent kinase (CDK1 ortholog). Master regulator of cell cycle entry at Start (G1/S) and mitosis (G2/M). Activated by Cln1/2/3 cyclins (G1) and Clb1-6 cyclins (S, G2, M). Phosphorylation of Sic1 triggers its SCF-mediated ubiquitination, committing cells to S phase. Central hub of the yeast cell cycle oscillator.",
            "ncbi_url": "https://www.ncbi.nlm.nih.gov/gene/850223",
            "mrna_records": [
                {
                    "accession": "NM_001178011.1", "definition": "Saccharomyces cerevisiae Cdc28p (CDC28), mRNA",
                    "organism": "Saccharomyces cerevisiae", "length": "1085", "mol_type": "mRNA", "exon_count": 1,
                    "sequence": "ATGTCAGACTCAGAACAAAAGATCAAAGAAACTGAATCTATTTCAAGTCCTACGGAAAAGAAAGTTGTTTTGGATGTGGAAAATGAAGTTCACCTACTTAAAGATAATGAAATTGTT",
                    "cds_list": [{"type": "CDS", "location": "1..981", "product": "cyclin-dependent protein kinase CDC28", "protein_id": "NP_010036.1", "gene": "CDC28", "translation": "MSDSEQKIKETESSIPSPTEKKV"}]
                }
            ]
        }
    },
    "agrobacterium": {
        "virA": {
            "gene_id": "1130666", "symbol": "virA", "full_name": "VirA protein",
            "organism": "Agrobacterium tumefaciens", "chromosome": "Ti plasmid", "location": "pTiC58: 105,712..108,126",
            "type": "protein-coding", "aliases": "virA",
            "summary": "Transmembrane sensor histidine kinase of the VirA/VirG two-component regulatory system. Responds to phenolic signals (acetosyringone) released from wounded plant tissue. Autophosphorylates on His474 upon ligand binding; transfers phosphoryl group to VirG response regulator. Activation initiates the vir regulon, enabling T-DNA transfer to plant cells.",
            "ncbi_url": "https://www.ncbi.nlm.nih.gov/gene/1130666",
            "mrna_records": []
        }
    },
    "xenopus": {
        "pax6": {
            "gene_id": "108700183", "symbol": "pax6.L", "full_name": "paired box 6, gene.L",
            "organism": "Xenopus laevis", "chromosome": "1L", "location": "1L: 212,889,141..212,940,505",
            "type": "protein-coding", "aliases": "PAX6, Pax-6",
            "summary": "Xenopus laevis allotetraploid ortholog of PAX6 (homeologous L chromosome copy). Expressed in retinal progenitors, lens placode, and developing brain. Critical for retinal ganglion cell differentiation and lens fiber maturation. Often studied using morpholino antisense oligo knockdown in tadpole stages 28-41 (Nieuwkoop-Faber staging).",
            "ncbi_url": "https://www.ncbi.nlm.nih.gov/gene/108700183",
            "mrna_records": [
                {
                    "accession": "XM_018256384.1", "definition": "Xenopus laevis paired box 6, gene.L (pax6.L), mRNA",
                    "organism": "Xenopus laevis", "length": "3210", "mol_type": "mRNA", "exon_count": 13,
                    "sequence": "ATGCAGAACAGTGATGAGGAACAGACGCCATGGAATGGTCAGAGTGAATTTAATCAGACTCAGCAACAGCAGCAACAGCAGCAACAGCAGCAGCAGCAACAGATG",
                    "cds_list": [{"type": "CDS", "location": "join(142..1380)", "product": "paired box protein Pax-6 isoform 1", "protein_id": "XP_018111879.1", "gene": "pax6.L", "translation": "MQQDEQTPWNGSEMNQTQQQQQQQQQQQQQM"}]
                }
            ]
        }
    }
}

def get_mock_gene(org: str, gene: str) -> Optional[dict]:
    org_data = MOCK_GENE_DATA.get(org, {})
    return org_data.get(gene.lower())

# ─────────────────────────────────────────────────────────────────────────────
# MAIN CHAT PROCESSOR
# ─────────────────────────────────────────────────────────────────────────────
class ChatPayload(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    history: Optional[List[Dict[str, str]]] = []
    mock: Optional[bool] = False

async def process_chat(req: ChatPayload) -> dict:
    # ── Detect & strip console mode prefix ──────────────────────────────────
    mode = "standard"
    raw_message = req.message.strip()
    clean_message = raw_message

    mode_map = {"[Search:": "search", "[Think:": "think", "[Canvas:": "canvas"}
    for prefix, mname in mode_map.items():
        if raw_message.startswith(prefix):
            mode = mname
            clean_message = raw_message[len(prefix):].strip().rstrip(']').strip()
            break

    # ── Organism detection ───────────────────────────────────────────────────
    okey = "drosophila"
    for k, v in ORGANISMS.items():
        if k in clean_message.lower() or v["name"].lower() in clean_message.lower():
            okey = k
            break

    # ── Intent detection (runs on clean message) ────────────────────────────
    idt = detect_intent(clean_message)

    # ── Mock mode (UI testing) ───────────────────────────────────────────────
    if req.mock:
        genes_found = re.findall(r'gene\s+([a-z0-9]+)', clean_message.lower())
        gene_key = genes_found[0] if genes_found else list(MOCK_GENE_DATA.get(okey, {}).keys())[0]
        mock_d = get_mock_gene(okey, gene_key)
        ncbi_mock = [{"type": "gene", "data": mock_d}] if mock_d else []
        return {
            "conversation_id": req.conversation_id or str(time.time()),
            "response": f"### 🔬 INSIGHT\nMock data generated for **{gene_key}** in *{ORGANISMS[okey]['name']}*. All fields match production schema.\n\n### 📊 DATA GRID\n| Field | Value |\n|---|---|\n| Symbol | {mock_d.get('symbol','—') if mock_d else '—'} |\n| Gene ID | {mock_d.get('gene_id','—') if mock_d else '—'} |\n| mRNA Records | {len(mock_d.get('mrna_records',[])) if mock_d else 0} |\n\n### ➡️ NEXT STEPS\n→ Fetch mRNA transcripts for {gene_key} in {okey}\n→ Run GC analysis on the retrieved sequence\n→ Compare with ortholog in mouse using translate command",
            "ncbi_data": ncbi_mock,
            "local": [],
            "organism": okey,
            "intents": idt["intents"],
            "mode": mode,
            "mock": True
        }

    # ── Live NCBI + local analysis ───────────────────────────────────────────
    ncbi, src, cx = [], [], ""
    try:
        genes = [g for g in re.findall(r'gene\s+([a-z0-9]+)', clean_message.lower())
                 if g not in ORGANISMS]
        if "fetch_accession" in idt["intents"] and idt["accessions"]:
            for ac in idt["accessions"][:2]:
                d = await fetch_accession(ac)
                if d and "error" not in d:
                    ncbi.append({"type": "accession", "data": d})
                    cx += json.dumps(d)
        if genes and ("gene_info" in idt["intents"] or not idt["intents"]):
            d = await fetch_gene_full(okey, genes[0])
            if d and "error" not in d:
                ncbi.append({"type": "gene", "data": d})
                cx += json.dumps(d)
        if genes and "fetch_mrna" in idt["intents"]:
            d_list = await fetch_mrna_records(okey, genes[0])
            for dx in d_list:
                ncbi.append({"type": "mrna", "data": dx})
                cx += json.dumps(dx)
        if "translate" in idt["intents"] and idt["sequences"]:
            src.append({"type": "translation", "data": translate_dna(idt["sequences"][0])})
        elif "mutation_compare" in idt["intents"] and len(idt["sequences"]) >= 2:
            src.append({"type": "mutation", "data": detect_mutations(idt["sequences"][0], idt["sequences"][1])})
        elif "gc_analysis" in idt["intents"] and idt["sequences"]:
            src.append({"type": "gc", "data": gc_analysis(idt["sequences"][0])})
    except:
        pass

    # ── Build system prompt (mode-aware) ────────────────────────────────────
    sys_prompt = REASONING_ENGINE_PROMPT

    mode_addenda = {
        "search": "\n\n## ACTIVE MODE: SEARCH\nCross-reference retrieved NCBI data with known 2026 research context. Identify orthologs across ALL 5 supported organisms. Cite relevant KEGG pathway IDs, Reactome pathway names, and known disease associations. Include a CROSS-REFERENCES section with maximum depth.",
        "think":  "\n\n## ACTIVE MODE: DEEP ANALYSIS\nExecute exhaustive chain-of-thought reasoning. For mutations: map each amino acid change to known protein domains (Pfam/PROSITE). Evaluate evolutionary conservation, structural prediction implications (AlphaFold context), and potential clinical or phenotypic significance. Show your reasoning step-by-step before the final summary.",
        "canvas": "\n\n## ACTIVE MODE: CANVAS / STRUCTURE VIEW\nEvery quantitative result MUST be accompanied by a ```json chart block formatted for D3.js/Recharts. Produce at minimum: (1) a nucleotide composition bar chart, (2) a mutation position scatter plot if applicable, (3) any available codon usage data. Output clean, parseable JSON. Label all axes."
    }
    if mode in mode_addenda:
        sys_prompt += mode_addenda[mode]

    if cx:
        sys_prompt += f"\n\n## NCBI DATA FOR THIS QUERY (SOURCE OF TRUTH)\n```json\n{cx[:6000]}\n```\nYou MUST reference specific Accession Numbers, Gene IDs, and sequence data from this payload in your report."

    # ── Build messages for Anthropic API ────────────────────────────────────
    history_text = ""
    for h in req.history[-6:]:
        role_name = "Researcher" if h["role"] == "user" else "Workbench"
        history_text += f"{role_name}: {h['content']}\n\n"

    final_prompt = history_text + f"Researcher query [{mode.upper()} MODE]: {clean_message}"

    # ── Anthropic API call ───────────────────────────────────────────────────
    aitxt = ""
    try:
        if not ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY not set. Add it to your .env file.")

        async with httpx.AsyncClient() as c:
            r = await c.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json"
                },
                json={
                    "model": "claude-opus-4-6",
                    "max_tokens": 2048,
                    "system": sys_prompt,
                    "messages": [{"role": "user", "content": final_prompt}]
                },
                timeout=60
            )
            r.raise_for_status()
            aitxt = r.json()["content"][0]["text"]

    except httpx.HTTPStatusError as e:
        aitxt = f"### ⚠️ API Error\n**{e.response.status_code}**: {e.response.text[:300]}"
    except Exception as e:
        aitxt = f"### ⚠️ Engine Error\n{str(e)}"

    return {
        "conversation_id": req.conversation_id or str(time.time()),
        "response": aitxt,
        "ncbi_data": ncbi,
        "local": src,
        "organism": okey,
        "intents": idt["intents"],
        "mode": mode,
        "mock": False
    }

# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/")
async def health():
    return {"status": "ok", "engine": "BioAI Reasoning Engine v2", "organisms": list(ORGANISMS.keys())}

@app.post("/chat")
async def chat(req: ChatPayload):
    return await process_chat(req)

@app.get("/organisms")
async def orgs():
    return ORGANISMS

@app.get("/gene/{org}/{gene}")
async def gene(org: str, gene: str):
    return await fetch_gene_full(org, gene)

@app.get("/sequence/{acc}")
async def seq(acc: str):
    return await fetch_accession(acc)

@app.get("/mrna/{org}")
async def mrna(org: str, gene: str):
    return await fetch_mrna_records(org, gene)

# Mock data endpoint — returns schema-valid test fixtures for any organism/gene
@app.get("/mock/{org}/{gene}")
async def mock_data(org: str, gene: str):
    d = get_mock_gene(org, gene)
    if d:
        return {"type": "gene", "data": d, "mock": True}
    # Fallback: first available gene for that organism
    org_data = MOCK_GENE_DATA.get(org, {})
    if org_data:
        first_key = list(org_data.keys())[0]
        return {"type": "gene", "data": org_data[first_key], "mock": True, "fallback": True}
    return {"error": f"No mock data for {org}/{gene}"}

@app.get("/mock/organisms")
async def mock_organisms():
    return {org: list(genes.keys()) for org, genes in MOCK_GENE_DATA.items()}

class SeqR(BaseModel): sequence: str
class MutR(BaseModel): ref: str; sample: str

@app.post("/analyze/translate")
async def atranslate(req: SeqR):
    return translate_dna(req.sequence)

@app.post("/analyze/mutations")
async def amut(req: MutR):
    return detect_mutations(req.ref, req.sample)

@app.post("/analyze/gc")
async def agc(req: SeqR):
    return gc_analysis(req.sequence)

@app.post("/analyze/gc_chart")
async def agc_chart(req: SeqR):
    """Returns GC analysis data pre-formatted for D3/Recharts rendering."""
    result = gc_analysis(req.sequence)
    if not result:
        return {"error": "Invalid sequence"}
    counts = result.get("counts", {})
    total = result.get("length", 1)
    chart_data = [
        {"base": b, "count": counts.get(b, 0), "pct": round(counts.get(b, 0) / total * 100, 2),
         "fill": {"A": "#7EC8E3", "T": "#F0A0A0", "G": "#A0E0A0", "C": "#F0D060"}.get(b, "#888")}
        for b in ["A", "T", "G", "C"]
    ]
    return {
        **result,
        "chart": {
            "chart_type": "bar",
            "title": f"Nucleotide Composition ({result['length']} bp)",
            "data": chart_data,
            "x_key": "base",
            "y_key": "count",
            "color_key": "fill",
            "summary": {"gc_pct": result["gc_pct"], "at_pct": result["at_pct"]}
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
