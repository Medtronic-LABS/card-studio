"""Re-key card-studio's anc_brac pack into a pack with id `anc` whose fields carry the names the app's ANC scan expects.

    python rekey_anc_brac_to_anc.py DST [SRC] [VERSION] [NAME]

The source fields are row_01..row_22, in the same order as the ANC card's rows; the names below are those rows' names (the order of the
shipped anc_v9 pack: row_01 visit_date ... row_22 complications_referral). Only names, id, version and the file hashes change; the reader
weights, template and grid positions are untouched. The pack name says what it is.
"""
import datetime
import hashlib
import json
import sys
import zipfile
from pathlib import Path

NAMES = ['visit_date', 'gestational_month', 'weight_kg', 'height_cm', 'temp_f', 'pulse', 'bp', 'fundal_height_cm', 'fetal_movement', 'edema',
         'glucose', 'hemoglobin', 'urine_albumin', 'urine_bilirubin', 'usg', 'tt_vaccine', 'iron_tablet', 'calcium_tablet', 'discharge_pain',
         'perineal_stitch', 'excess_bleeding', 'complications_referral']
OLD = ['row_%02d' % i for i in range(1, 23)]
REN = dict(zip(OLD, NAMES))
MEMBERS = ('fallback.json', 'fields.json', 'grid.json', 'manifest.json', 'reader.onnx', 'template.png')


def rekey_members(src, version, name):
    """The members {file name: bytes} of the re-keyed pack made from the members `src` of an anc_brac pack. ValueError when the source is not
    an anc_brac pack as this script knows it (22 rows named row_01..row_22) or a member does not match its recorded hash."""
    m = json.loads(src['manifest.json']); fld = json.loads(src['fields.json']); grid = json.loads(src['grid.json'])
    if grid['rows'] != OLD or [f['key'] for f in fld['fields']] != OLD: raise ValueError('not an anc_brac pack: its fields are not row_01..row_22')
    for f in fld['fields']: f['key'] = REN[f['key']]
    grid['rows'] = [REN[r] for r in grid['rows']]
    if 'cols' in grid: grid['cols'] = [REN.get(c, c) for c in grid['cols']]
    ho = (m.get('metrics') or {}).get('heldout')
    if ho: ho['per_field'] = {REN.get(k, k): v for k, v in ho['per_field'].items()}
    out = {n: b for n, b in src.items() if n not in ('fields.json', 'grid.json', 'manifest.json')}
    out['fields.json'] = json.dumps(fld, indent=1, ensure_ascii=False).encode()
    out['grid.json'] = json.dumps(grid, indent=1).encode()
    for n in ('fields.json', 'grid.json'): m['files'][n] = hashlib.sha256(out[n]).hexdigest()
    for n, b in out.items():
        if n in m['files'] and hashlib.sha256(b).hexdigest() != m['files'][n]: raise ValueError(f'{n} does not match the hash in the manifest')
    m['id'] = 'anc'; m['version'] = int(version); m['name'] = name; m['created'] = datetime.date.today().isoformat()
    out['manifest.json'] = json.dumps(m, indent=1, ensure_ascii=False).encode()
    return {n: out[n] for n in MEMBERS}


def rekey(src_path, dst_path, version, name):
    """Write the re-keyed pack. -> the field names, in order."""
    with zipfile.ZipFile(src_path) as z: src = {n: z.read(n) for n in z.namelist()}
    members = rekey_members(src, version, name)
    with zipfile.ZipFile(dst_path, 'w', zipfile.ZIP_DEFLATED) as out:
        for n in MEMBERS: out.writestr(n, members[n])
    return [f['key'] for f in json.loads(members['fields.json'])['fields']]


if __name__ == '__main__':
    dst = sys.argv[1]
    src = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parent / 'out' / 'anc_brac_v4.cardpack')
    version = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    name = sys.argv[4] if len(sys.argv) > 4 else 'ANC card (EXPERIMENTAL: anc_brac v4 weights, 13 pages)'
    keys = rekey(src, dst, version, name)
    print('wrote', dst, f'id anc v{version}, fields', keys[:8], '...')
