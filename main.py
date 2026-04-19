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

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "YOUR_KEY_HERE")
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "bioai@example.com")

app = FastAPI()

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)

ORGANISMS = {
    "drosophila": {"name": "Drosophila melanogaster", "taxid": 7227, "desc": "fruit fly"},
    "mouse": {"name": "Mus musculus", "taxid": 10090, "desc": "house mouse"},
    "agrobacterium": {"name": "Agrobacterium tumefaciens", "taxid": 358, "desc": "crown gall bacterium"},
    "yeast": {"name": "Saccharomyces cerevisiae", "taxid": 4932, "desc": "baker's yeast"},
    "xenopus": {"name": "Xenopus laevis", "taxid": 8355, "desc": "African clawed frog"}
}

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
    if row and time.time() - row[1] < ttl: return json.loads(row[0])
    return None

def set_cache(key: str, data: Any):
    conn = sqlite3.connect("bioai_cache.db")
    c = conn.cursor()
    c.execute("REPLACE INTO ncbi_cache (cache_key, data, cached_at) VALUES (?, ?, ?)", 
              (key, json.dumps(data), time.time()))
    conn.commit()
    conn.close()

async def eutils_get(url: str, params: dict):
    params['email'] = NCBI_EMAIL
    if NCBI_API_KEY: params['api_key'] = NCBI_API_KEY
    async with httpx.AsyncClient() as client:
        try:
            r = await client.get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{url}", params=params, timeout=30.0)
            r.raise_for_status()
            return r.text
        except: return ""

def parse_genbank_record(block: str) -> dict:
    rec = {"accession": "", "definition": "", "organism": "", "length": "", "mol_type": "DNA", "sequence": "", "cds_list": [], "exon_count": 0}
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
        elif line.startswith("FEATURES"): state = "FEATURES"
        elif line.startswith("ORIGIN"):
            state = "ORIGIN"
            if feat_data.get('type') == 'CDS': rec["cds_list"].append(feat_data)
        elif state == "FEATURES":
            if line.startswith("     ") and not line.startswith("      "):
                if feat_type == "CDS" and feat_data: rec["cds_list"].append(feat_data)
                elif feat_type == "exon": rec["exon_count"] += 1
                parts = line.strip().split()
                feat_type = parts[0] if parts else ""
                feat_data = {"type": feat_type, "location": parts[1] if len(parts)>1 else "", "product": "", "protein_id": "", "gene": "", "translation": ""}
            elif line.startswith("                     /"):
                kv = line.strip()[1:].split("=", 1)
                if len(kv) == 2:
                    curr_k = kv[0]
                    if curr_k in feat_data: feat_data[curr_k] = kv[1].strip('"')
            elif line.startswith("      ") and curr_k and curr_k in feat_data:
                feat_data[curr_k] += line.strip().strip('"')
        elif state == "ORIGIN": seq_lines.append(line)

    if seq_lines: rec["sequence"] = re.sub(r'[\d\s]', '', "".join(seq_lines)).upper()
    return rec

def parse_genbank_multi(text: str) -> list:
    return [parse_genbank_record(b) for b in text.split('//') if b.strip() and parse_genbank_record(b).get("accession")]

async def fetch_gene_full(org: str, gene: str) -> dict:
    if org not in ORGANISMS: return {}
    taxid = ORGANISMS[org]['taxid']
    ck = f"gene_{taxid}_{gene.lower()}"
    if cached := get_cache(ck, 86400): return cached
    
    sr = await eutils_get("esearch.fcgi", {"db": "gene", "term": f"{gene}[Gene Name] AND {taxid}[Taxonomy ID]", "retmode": "json", "retmax": 1})
    try: gid = json.loads(sr)['esearchresult']['idlist'][0]
    except: return {"error": "Gene not found"}
        
    sum_res = await eutils_get("esummary.fcgi", {"db": "gene", "id": gid, "retmode": "json"})
    try:
        doc = json.loads(sum_res)['result'][gid]
        gi = {
            "gene_id": gid, "symbol": doc.get('name', ''), "full_name": doc.get('description', ''),
            "organism": doc.get('organism', {}).get('scientificname', ''), "chromosome": doc.get('chromosome', ''),
            "location": doc.get('maplocation', ''), "summary": doc.get('summary', ''),
            "aliases": ", ".join(doc.get('otheraliases', '').split(',')), "type": doc.get('genetype', ''),
            "mrna_records": [], "ncbi_url": f"https://www.ncbi.nlm.nih.gov/gene/{gid}"
        }
    except: return {"error": "Extraction failed"}
        
    lr = await eutils_get("elink.fcgi", {"dbfrom": "gene", "db": "nuccore", "id": gid, "linkname": "gene_nuccore_refseqrna", "retmode": "json"})
    try: ids = [str(l) for l in json.loads(lr)['linksets'][0]['linksetdbs'][0]['links'][:3]]
    except: ids = []
        
    if ids: gi["mrna_records"] = parse_genbank_multi(await eutils_get("efetch.fcgi", {"db": "nuccore", "id": ",".join(ids), "rettype": "gb", "retmode": "text"}))
    set_cache(ck, gi)
    return gi

async def fetch_mrna_records(org: str, gene: str, limit: int = 4) -> list:
    if org not in ORGANISMS: return []
    taxid = ORGANISMS[org]['taxid']
    ck = f"mrna_{taxid}_{gene.lower()}"
    if cached := get_cache(ck, 43200): return cached
    
    sr = await eutils_get("esearch.fcgi", {"db": "nuccore", "term": f"{gene}[Gene Name] AND {taxid}[Organism] AND mRNA[Filter] AND RefSeq[Filter]", "retmode": "json", "retmax": limit})
    try: ids = json.loads(sr)['esearchresult']['idlist']
    except: return []
    res = parse_genbank_multi(await eutils_get("efetch.fcgi", {"db": "nuccore", "id": ",".join(ids), "rettype": "gb", "retmode": "text"}))
    set_cache(ck, res)
    return res

async def fetch_accession(acc: str) -> dict:
    ck = f"acc_{acc.upper()}"
    if cached := get_cache(ck, 172800): return cached
    
    if r1 := parse_genbank_multi(await eutils_get("efetch.fcgi", {"db": "nuccore", "id": acc, "rettype": "gb", "retmode": "text"})):
        set_cache(ck, r1[0]); return r1[0]
    if r2 := parse_genbank_multi(await eutils_get("efetch.fcgi", {"db": "protein", "id": acc, "rettype": "gb", "retmode": "text"})):
        r2[0]["mol_type"] = "Protein"; set_cache(ck, r2[0]); return r2[0]
    return {"error": "Not found"}

CODON_TABLE = {'ATA':'I','ATC':'I','ATT':'I','ATG':'M','ACA':'T','ACC':'T','ACG':'T','ACT':'T','AAC':'N','AAT':'N','AAA':'K','AAG':'K','AGC':'S','AGT':'S','AGA':'R','AGG':'R','CTA':'L','CTC':'L','CTG':'L','CTT':'L','CCA':'P','CCC':'P','CCG':'P','CCT':'P','CAC':'H','CAT':'H','CAA':'Q','CAG':'Q','CGA':'R','CGC':'R','CGG':'R','CGT':'R','GTA':'V','GTC':'V','GTG':'V','GTT':'V','GCA':'A','GCC':'A','GCG':'A','GCT':'A','GAC':'D','GAT':'D','GAA':'E','GAG':'E','GGA':'G','GGC':'G','GGG':'G','GGT':'G','TCA':'S','TCC':'S','TCG':'S','TCT':'S','TTC':'F','TTT':'F','TTA':'L','TTG':'L','TAC':'Y','TAT':'Y','TAA':'*','TAG':'*','TGC':'C','TGT':'C','TGA':'*','TGG':'W'}

def translate_dna(seq: str) -> dict:
    sc = re.sub(r'[^ATGC]', '', seq.upper().replace('U', 'T'))
    pr = [CODON_TABLE.get(sc[i:i+3], 'X') for i in range(0, len(sc)-2, 3)]
    return {"sequence": sc[:200], "dna_length": len(sc), "gc_content": round((sc.count('G')+sc.count('C'))/len(sc)*100, 2) if sc else 0, "at_content": round((sc.count('A')+sc.count('T'))/len(sc)*100, 2) if sc else 0, "codons": [sc[i:i+3] for i in range(0, len(sc)-2, 3)][:20], "protein": "-".join(pr), "protein_length": len(pr), "has_stop": '*' in pr, "starts_met": bool(pr and pr[0]=='M'), "aa_properties": {}}

def detect_mutations(ref: str, sample: str) -> dict:
    r, s = re.sub(r'[^ATGC]', '', ref.upper().replace('U', 'T')), re.sub(r'[^ATGC]', '', sample.upper().replace('U', 'T'))
    ln = min(len(r), len(s))
    subs, ins, dels, muts = 0, max(0, len(s)-ln), max(0, len(r)-ln), []
    for i in range(ln):
        if r[i] != s[i]:
            subs += 1; muts.append({"pos": i+1, "type": "substitution", "ref": r[i], "alt": s[i]})
    if dels: muts.append({"pos": ln+1, "type": "deletion", "desc": f"Deleted {dels} bases"})
    if ins: muts.append({"pos": ln+1, "type": "insertion", "desc": f"Inserted {ins} bases"})
    ra, sa = translate_dna(r)["protein"].split("-"), translate_dna(s)["protein"].split("-")
    ac = [{"pos": i+1, "ref": ra[i], "alt": sa[i], "effect": "stop_gained" if sa[i]=='*' else "missense"} for i in range(min(len(ra), len(sa))) if ra[i] != sa[i]]
    return {"identity_pct": round(100 - (subs+ins+dels)/max(len(r), len(s))*100, 2) if r or s else 100, "total_mutations": subs+ins+dels, "substitutions": subs, "insertions": ins, "deletions": dels, "mutations": muts[:20], "aa_changes": ac[:20]}

def gc_analysis(seq: str) -> dict:
    sc = re.sub(r'[^ATGC]', '', seq.upper().replace('U', 'T'))
    if not sc: return {}
    g, c, a, t = sc.count('G'), sc.count('C'), sc.count('A'), sc.count('T')
    return {"gc_pct": round((g+c)/len(sc)*100, 2), "at_pct": round((a+t)/len(sc)*100, 2), "length": len(sc), "counts": {"A":a, "T":t, "G":g, "C":c}, "sliding_gc": []}

def detect_intent(text: str) -> dict:
    tl, sq = text.lower(), re.findall(r'\b[ATGCUatgcu]{12,}\b', text)
    i = []
    if len(sq) >= 2: i.append("mutation_compare")
    elif len(sq) == 1 and any(k in tl for k in ['translate','protein','amino']): i.append("translate")
    elif any(k in tl for k in ['reverse','complement']): i.append("reverse_complement")
    elif any(k in tl for k in ['gc','gc content']): i.append("gc_analysis")
    ac = re.findall(r'\b([A-Z]{1,2}_?\d{5,9})\b', text.upper())
    if ac: i.append("fetch_accession")
    if "mrna" in tl or "transcript" in tl: i.append("fetch_mrna")
    elif "gene" in tl or "function" in tl: i.append("gene_info")
    elif "genome" in tl or "chromosome" in tl: i.append("organism_overview")
    return {"intents": i, "sequences": [s.upper() for s in sq], "accessions": ac}

class ChatPayload(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    history: Optional[List[Dict[str, str]]] = []

async def process_chat(req: ChatPayload) -> dict:
    idt = detect_intent(req.message)
    okey, ncbi, src, cx = "drosophila", [], [], ""
    for k, v in ORGANISMS.items():
        if k in req.message.lower() or v["name"].lower() in req.message.lower():
            okey = k; break
            
    try:
        genes = [g for g in re.findall(r'gene\s+([a-z0-9]+)', req.message.lower()) if g not in ORGANISMS]
        if "fetch_accession" in idt["intents"] and idt["accessions"]:
            for ac in idt["accessions"][:2]:
                d = await fetch_accession(ac)
                if d and "error" not in d: ncbi.append({"type": "accession", "data": d}); cx += json.dumps(d)
        if genes and ("gene_info" in idt["intents"] or not idt["intents"]):
            d = await fetch_gene_full(okey, genes[0])
            if d and "error" not in d: ncbi.append({"type": "gene", "data": d}); cx += json.dumps(d)
        if genes and "fetch_mrna" in idt["intents"]:
            d = await fetch_mrna_records(okey, genes[0])
            for dx in d: ncbi.append({"type": "mrna", "data": dx}); cx += json.dumps(dx)
        if "translate" in idt["intents"] and idt["sequences"]: src.append({"type": "translation", "data": translate_dna(idt["sequences"][0])})
        elif "mutation_compare" in idt["intents"] and len(idt["sequences"]) >= 2: src.append({"type": "mutation", "data": detect_mutations(idt["sequences"][0], idt["sequences"][1])})
        elif "gc_analysis" in idt["intents"] and idt["sequences"]: src.append({"type": "gc", "data": gc_analysis(idt["sequences"][0])})
    except: pass

    sys = """You are BioAI, an expert genomics assistant for students and researchers.
Organisms supported: Drosophila melanogaster, Mus musculus, Agrobacterium tumefaciens, Saccharomyces cerevisiae, Xenopus laevis.
Explain concepts clearly: define -> explain -> connect to biology -> real-world relevance.
Only answer biology/genetics/genomics questions.
When NCBI or analytical data is provided in context, analyze it specifically, reference accession numbers, and provide insights.
Respond using clean Markdown."""
    
    if cx: sys += f"\n\nNCBI DATA FOR THIS QUERY:\n=====\n{cx[:4000]}\n=====\nReference this data directly in your response."

    msg = [{"role": "user" if h["role"]=="user" else "assistant", "content": h["content"]} for h in req.history[-10:]] + [{"role": "user", "content": req.message}]
    
    try:
        async with httpx.AsyncClient() as c:
            r = await c.post("https://api.anthropic.com/v1/messages", json={"model": "claude-3-5-sonnet-20241022", "system": sys, "messages": msg, "max_tokens": 1500}, headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"}, timeout=40)
            r.raise_for_status()
            ai_resp = r.json()
            if "content" in ai_resp and len(ai_resp["content"]) > 0:
                aitxt = ai_resp["content"][0].get("text", "Error parsing response")
            else:
                aitxt = f"Error: Unexpected API response format: {json.dumps(ai_resp)}"
    except httpx.HTTPStatusError as e:
        aitxt = f"API Error ({e.response.status_code}): {e.response.text}"
    except Exception as e: aitxt = f"API Error: {e}"
        
    return {"conversation_id": req.conversation_id or str(time.time()), "response": aitxt, "ncbi_data": ncbi, "local": src, "organism": okey, "intents": idt["intents"]}

@app.get("/")
async def health(): return {"status": "ok", "organisms": list(ORGANISMS.keys())}

@app.post("/chat")
async def chat(req: ChatPayload): return await process_chat(req)

@app.get("/organisms")
async def orgs(): return ORGANISMS

@app.get("/gene/{org}/{gene}")
async def gene(org: str, gene: str): return await fetch_gene_full(org, gene)

@app.get("/sequence/{acc}")
async def seq(acc: str): return await fetch_accession(acc)

@app.get("/mrna/{org}")
async def mrna(org: str, gene: str): return await fetch_mrna_records(org, gene)

class SeqR(BaseModel): sequence: str
class MutR(BaseModel): ref: str; sample: str

@app.post("/analyze/translate")
async def atranslate(req: SeqR): return translate_dna(req.sequence)

@app.post("/analyze/mutations")
async def amut(req: MutR): return detect_mutations(req.ref, req.sample)

@app.post("/analyze/gc")
async def agc(req: SeqR): return gc_analysis(req.sequence)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
