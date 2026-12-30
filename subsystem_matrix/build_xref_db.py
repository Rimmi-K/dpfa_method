"""
Utility: build xref.db SQLite database from MetaNetX cross-reference TSV files.

Imports chem_xref.tsv (metabolite cross-references) and reac_xref.tsv (reaction
cross-references) downloaded from MetaNetX into a local SQLite database used by
4_enrich_mnx.py for annotation enrichment.

Usage:
    python build_xref_db.py              # uses default paths
    python build_xref_db.py --db my.db --chem chem_xref.tsv --reac reac_xref.tsv

Download TSV files from: https://www.metanetx.org/mnxdoc/mnxref.html
"""

import sqlite3

SOURCE_NORMALIZATION = {
    'seedR':    'seed.reaction',
    'seedM':    'seed.compound',
    'biggR':    'bigg.reaction',
    'biggM':    'bigg.metabolite',
    'vmhR':     'vmh.reaction',
    'vmhM':     'vmh.metabolite',
    'rh':       'rhea',
    'sabiorkR': 'sabiork.reaction',
    'slm':      'slm',
    'SLM':      'slm',
}


def _parse_source_id(source_id_str: str) -> tuple:
    if not source_id_str or ':' not in source_id_str:
        return None, None
    source, external_id = source_id_str.split(':', 1)
    return source.strip(), external_id.strip()


def read_xref_file(filename: str, record_type: str) -> list:
    records = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            source_id_str = parts[0]
            mnx_id = parts[1]
            source, external_id = _parse_source_id(source_id_str)
            if source and external_id and mnx_id:
                normalized_source = SOURCE_NORMALIZATION.get(source, source)
                records.append((mnx_id, normalized_source, external_id, record_type))
    return records


def build_database(db_path: str, chem_xref_path: str, reac_xref_path: str):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS xref (
            mnx_id TEXT,
            source TEXT,
            external_id TEXT,
            type TEXT,
            PRIMARY KEY (mnx_id, source, external_id, type)
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_external ON xref(external_id, type)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_mnx ON xref(mnx_id)")

    chem_records = read_xref_file(chem_xref_path, 'metabolite')
    reac_records = read_xref_file(reac_xref_path, 'reaction')

    all_records = chem_records + reac_records
    cursor.executemany(
        "INSERT OR IGNORE INTO xref (mnx_id, source, external_id, type) VALUES (?, ?, ?, ?)",
        all_records
    )
    conn.commit()

    count = cursor.execute("SELECT COUNT(*) FROM xref").fetchone()[0]
    conn.close()

    print(f"Loaded {len(chem_records)} metabolite and {len(reac_records)} reaction records")
    print(f"Total unique entries in {db_path}: {count}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Build xref SQLite DB from MetaNetX TSV files')
    parser.add_argument('--db',   default='xref.db')
    parser.add_argument('--chem', default='chem_xref.tsv')
    parser.add_argument('--reac', default='reac_xref.tsv')
    args = parser.parse_args()

    build_database(args.db, args.chem, args.reac)
