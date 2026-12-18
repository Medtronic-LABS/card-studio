"""Re-key card-studio's anc_brac v4 pack into a pack with id `anc` whose fields carry the names the app's ANC scan expects.

The v4 fields are row_01..row_22, in the same order as the ANC card's rows; the names below are those rows' names (the order of the shipped
anc_v9 pack: row_01 visit_date ... row_22 complications_referral). Only names, id, version and the file hashes change; the reader weights,
template and grid positions are untouched. The pack name says what it is.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

DST = sys.argv[1]
SRC = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parent / 'out' / 'anc_brac_v4.cardpack')
VERSION = int(sys.argv[3]) if len(sys.argv) > 3 else 10
NAME = sys.argv[4] if len(sys.argv) > 4 else 'ANC card (EXPERIMENTAL: anc_brac v4 weights, 13 pages)'
NAMES = ['visit_date', 'gestational_month', 'weight_kg', 'height_cm', 'temp_f', 'pulse', 'bp', 'fundal_height_cm', 'fetal_movement', 'edema',
         'glucose', 'hemoglobin', 'urine_albumin', 'urine_bilirubin', 'usg', 'tt_vaccine', 'iron_tablet', 'calcium_tablet', 'discharge_pain',
         'perineal_stitch', 'excess_bleeding', 'complications_referral']
OLD = ['row_%02d' % i for i in range(1, 23)]
REN = dict(zip(OLD, NAMES))

z = zipfile.ZipFile(SRC)
m = json.loads(z.read('manifest.json'))
fld = json.loads(z.read('fields.json'))
grid = json.loads(z.read('grid.json'))
assert grid['rows'] == OLD, grid['rows']
assert [f['key'] for f in fld['fields']] == OLD

for f in fld['fields']:
    f['key'] = REN[f['key']]
grid['rows'] = [REN[r] for r in grid['rows']]
if 'cols' in grid:
    grid['cols'] = [REN.get(c, c) for c in grid['cols']]
ho = (m.get('metrics') or {}).get('heldout')
if ho:
    ho['per_field'] = {REN.get(k, k): v for k, v in ho['per_field'].items()}

members = {n: z.read(n) for n in z.namelist() if n not in ('fields.json', 'grid.json', 'manifest.json')}
members['fields.json'] = json.dumps(fld, indent=1, ensure_ascii=False).encode()
members['grid.json'] = json.dumps(grid, indent=1).encode()
for n in ('fields.json', 'grid.json'):
    m['files'][n] = hashlib.sha256(members[n]).hexdigest()
for n, b in members.items():
    if n in m['files']:
        assert hashlib.sha256(b).hexdigest() == m['files'][n], n
m['id'] = 'anc'
m['version'] = VERSION
m['name'] = NAME
m['created'] = __import__('datetime').date.today().isoformat()
members['manifest.json'] = json.dumps(m, indent=1, ensure_ascii=False).encode()

with zipfile.ZipFile(DST, 'w', zipfile.ZIP_DEFLATED) as out:
    for n in ('fallback.json', 'fields.json', 'grid.json', 'manifest.json', 'reader.onnx', 'template.png'):
        out.writestr(n, members[n])
print('wrote', DST, f'id anc v{VERSION}, fields', [f['key'] for f in fld['fields']][:8], '...')
