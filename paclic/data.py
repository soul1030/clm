"""Pinned sources, tokenizer, four WebNLG corpora, WikiText and MMLU.

Text and tokenizer follow the original iroha-machine code: prepare_finetune_data.py (WebNLG),
text_cleaner.py and dataset.py (WikiText), tokenizer.py and main.py (tokenizer).
"""
import hashlib
import json
import random
import re
import shutil
import sys
import urllib.request
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'iroha'))
from text_cleaner import clean_text

SOURCES = json.loads((HERE / 'sources.json').read_text())
# Added to the tokenizer of the RDF conditions after Base training, as in the original main.py.
RDF_SYMBOLS = ["<system>", "</system>", "<rdf>", "</rdf>", "<style>", "</style>"]
SHUFFLE_SEED = 42
DOMAINS = {"high_school_geography": "in", "global_facts": "in",
           "formal_logic": "out", "astronomy": "out"}
CATEGORIES = {"airport", "city", "building", "monument"}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()

def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)

def get(cache, name):
    spec = SOURCES[name]
    out = cache / (name + '.parquet')
    if out.exists():
        if sha(out) != spec['sha256']:
            raise ValueError(f"Checksum mismatch: {out}")
        return out
    tmp = out.with_suffix('.part')
    errors = []
    for rev in [spec['revision'], 'main']:
        url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{rev}/{spec['path']}"
        try:
            print('Downloading', name, flush=True)
            with urllib.request.urlopen(url, timeout=180) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            if sha(tmp) != spec['sha256']:
                raise ValueError('unexpected SHA-256')
            tmp.replace(out)
            return out
        except (OSError, ValueError) as e:
            errors.append(str(e))
    raise RuntimeError(f"{name} failed. Place verified file at {out}. {errors}")

def wiki_rows(paths, limit=None):
    n = 0
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(4096, columns=['text']):
            for s in batch.column(0).to_pylist():
                s = clean_text(s or '')
                if s:
                    yield s
                    n += 1
                    if limit and n >= limit:
                        return

def rdf(triples):
    """One graph in the notation of create_rdf_string: ':Subject :property :Object .' per triple."""
    def name(x):
        return re.sub(r'\s+', '_', re.sub(r'["\']', '', x.strip()))
    parts = []
    for s, p, o in triples:
        p = name(p)
        for long, short in [('architecturalStyle','style'), ('buildingType','type'), ('cityServed','city')]:
            p = p.replace(long, short)
        parts.append(f':{name(s)} :{p} :{name(o)} .')
    return ' '.join(parts)

def formats(triples, texts):
    """The training records that one WebNLG entry gives in each format."""
    graph = f'<rdf>{rdf(triples)}</rdf>'
    return {'A1': texts[:1],                           # Single: the first text
            'A2': texts,                               # Multi: every text is a record of its own
            'B': [f'{graph} {texts[0]}'],              # RDF: graph and first text
            'B2': [f'{graph} {t}' for t in texts]}     # RDF Multi: the graph is repeated for every text

def web(path):
    """WebNLG entries of four categories, shuffled once and split 80/10/10. The last tenth is not used."""
    entries = []
    for rec in pq.read_table(path).to_pylist():
        if rec['category'].lower() not in CATEGORIES:
            continue
        triples = [[x.strip() for x in t.split('|')] for group in rec['modified_triple_sets']['mtriple_set'] for t in group]
        triples = [t for t in triples if len(t) == 3]
        texts = [' '.join(t.split()) for t in rec['lex']['text'] if t and t.strip()]
        if triples and texts:
            entries.append((triples, texts))
    # The source lists entries about one subject together, so the order matters.
    random.Random(SHUFFLE_SEED).shuffle(entries)
    a, b = int(len(entries)*0.8), int(len(entries)*0.9)
    return {'train': entries[:a], 'dev': entries[a:b]}

def train_tokenizer(lines, path):
    """Unigram model with the options of the original tokenizer.py. The fixed order makes it repeatable."""
    # In-memory model writer prevents different absolute paths from changing the identity.
    with path.open('wb') as w:
        spm.SentencePieceTrainer.train(sentence_iterator=lines, model_writer=w, vocab_size=8000,
             model_type='unigram', num_threads=1, pad_id=0, unk_id=1, bos_id=2, eos_id=3,
             max_sentence_length=16384, shuffle_input_sentence=False, minloglevel=2)

def add_symbols(source, target):
    """Copy a tokenizer and append RDF_SYMBOLS, each as one token. All other token IDs stay the same."""
    model = pb2.ModelProto()
    model.ParseFromString(source.read_bytes())
    for symbol in RDF_SYMBOLS:
        model.pieces.add(piece=symbol, score=0.0, type=pb2.ModelProto.SentencePiece.USER_DEFINED)
    target.write_bytes(model.SerializeToString())

def load_tokenizers(output):
    plain, extended = (spm.SentencePieceProcessor(model_file=str(output/name)) for name in ['shared.model','rdf.model'])
    letters = [plain.encode(x) for x in 'ABCD']
    if ((len(plain), plain.pad_id(), plain.unk_id(), plain.eos_id()) != (8000,0,1,3)
            or [extended.piece_to_id(x) for x in RDF_SYMBOLS] != list(range(8000,8000+len(RDF_SYMBOLS)))):
        raise ValueError('Tokenizer ID mismatch')
    if any(len(x) != 1 for x in letters) or len({x[0] for x in letters} - {plain.unk_id()}) != 4:
        raise ValueError('A/B/C/D must be four distinct known tokens')
    return plain, extended

def encode(sp, lines, path, joined=False):
    """Write one token stream. EOS ends every record, or only the whole stream if the lines are joined."""
    batch, size, unknown = [], 0, 0
    def write(ids):
        nonlocal size, unknown
        arr = np.fromiter(ids, dtype='<u2')
        arr.tofile(f)
        size += len(arr)
        unknown += int((arr == sp.unk_id()).sum())
    def flush():
        write(n for row in sp.encode(batch, out_type=int, add_eos=not joined, num_threads=4) for n in row)
        batch.clear()
    with path.open('wb') as f:
        for line in lines:
            batch.append(line)
            if len(batch) == 2048:
                flush()
        if batch:
            flush()
        if joined:
            write([sp.eos_id()])
    return size, unknown

def pipeline():
    return {name: sha(HERE/name) for name in ['data.py','iroha/text_cleaner.py']}

def verify(output, pilot):
    meta = json.loads((output/'manifest.json').read_text())
    if meta['pilot'] != pilot or meta['pipeline'] != pipeline() or meta['sources'] != sha(HERE/'sources.json'):
        raise ValueError('Different data pipeline or profile. Use a new data directory.')
    for k, expected in meta['files'].items():
        if sha(output/k) != expected:
            raise ValueError('Changed input: '+k)
    return meta

def prepare(output, cache, pilot=False):
    if (output/'manifest.json').exists():
        return verify(output,pilot)
    output.mkdir(exist_ok=True,parents=True)
    cache.mkdir(exist_ok=True,parents=True)
    src = {k:get(cache,k) for k in SOURCES if not (pilot and k == 'wiki103-train-1')}
    meta = dict(pilot=pilot,pipeline=pipeline(),sources=sha(HERE/'sources.json'),
                counts={},unknown={},web={},mmlu={}, files={})
    train_tokenizer(wiki_rows([src[k] for k in ['wiki2-train-0','wiki2-validation-0','wiki2-test-0']]), output/'shared.model')
    add_symbols(output/'shared.model', output/'rdf.model')
    plain, extended = load_tokenizers(output)
    for key in ['wiki2','wiki103']:
        for split in ['train','validation']:
            name = key+'-'+split
            files = [src[k] for k in sorted(src) if k.startswith(name+'-')]
            print('Encoding', name, flush=True)
            meta['counts'][name], meta['unknown'][name] = encode(
                plain, wiki_rows(files, 1024 if pilot else None), output/(name+'.bin'), joined=True)
    seen = set()
    for split, entries in web(src['web']).items():
        graphs = {tuple(sorted(map(tuple, triples))) for triples, _ in entries}
        meta['web'][split] = dict(entries=len(entries), triple_occurrences=sum(len(t) for t, _ in entries),
                                  references=sum(len(t) for _, t in entries), unique_graphs=len(graphs))
        if split == 'dev':
            meta['web'][split]['graph_overlap_train'] = len(graphs & seen)
        seen |= graphs
        records = [formats(*entry) for entry in entries]
        for fmt in ['A1','A2','B','B2']:
            name = fmt+'-'+split
            meta['counts'][name], meta['unknown'][name] = encode(
                extended if fmt.startswith('B') else plain, [x for r in records for x in r[fmt]], output/(name+'.bin'))
    with (output/'questions.jsonl').open('w',encoding='utf8') as f:
        for subset, domain in DOMAINS.items():
            rows=pq.read_table(src[subset]).to_pylist()
            meta['mmlu'][subset]=len(rows)
            for i,r in enumerate(rows):
                assert len(r['choices'])==4 and r['answer'] in range(4)
                f.write(json.dumps(dict(id=f'{subset}-{i}',domain=domain,
                    q=r['question'].replace('\n',' ').strip(), options=r['choices'], answer=r['answer']))+'\n')
    if list(meta['mmlu'].values()) != [198,100,126,152]:
        raise ValueError('Unexpected MMLU split')
    for name in ['shared.model','rdf.model','questions.jsonl']+[k+'.bin' for k in meta['counts']]:
        meta['files'][name] = sha(output/name)
    dump(output/'manifest.json',meta)
    print(json.dumps(meta['web']),meta['mmlu'])
    print('Unknown tokens:', meta['unknown'])
    return meta

if __name__ == '__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),'--pilot' in sys.argv)
