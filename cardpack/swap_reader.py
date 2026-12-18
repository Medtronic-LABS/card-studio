"""Build a card pack that is an existing pack with a different reader: the best fold model of a cross-validation run, exported to ONNX.

    python3 cardpack/swap_reader.py BASE.cardpack RUN_DIR OUT.cardpack --version N --name "..."

Template, grid, field rules and fallback come from BASE unchanged; reader.onnx is replaced and every hash in the manifest is refreshed.
For comparing readers in the app (each fold model saw 4/5 of the labelled pages); a shipping pack is built from a full trainer run instead.
"""
import argparse
import datetime
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'work_phaseA')]


def best_fold(run):
    """The fold checkpoint with the highest validation exact match (from its curve), else fold 0."""
    best, score = 0, -1.0
    for f in sorted((run / 'curves').glob('fold-*.json')):
        hist = json.loads(f.read_text())
        s = max((h.get('val_exact') or h.get('exact') or 0) for h in hist) if hist else 0
        if s > score:
            best, score = int(f.stem.split('-')[1]), s
    return run / 'checkpoints' / f'fold-{best}-best.pt', best, score


def export(run, ckpt):
    import torch
    import train as T
    arch = json.loads((run / 'trainer_args.json').read_text()).get('settings_raw', {}).get('arch')
    m = T.new_model(arch)
    m.load_state_dict(torch.load(ckpt, map_location='cpu'))
    m.eval()

    class Logits(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            o = self.net(x)
            return o[0] if isinstance(o, tuple) else o

    buf = io.BytesIO()
    torch.onnx.export(Logits(m), torch.zeros(1, 1, 48, 192), buf, input_names=['image'], output_names=['logits'], opset_version=17, dynamo=False)
    return buf.getvalue(), arch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('run'); ap.add_argument('out')
    ap.add_argument('--version', type=int, required=True); ap.add_argument('--name', required=True)
    a = ap.parse_args()
    run = Path(a.run)
    ckpt, fold, score = best_fold(run)
    onnx, arch = export(run, ckpt)
    z = zipfile.ZipFile(a.base)
    members = {n: z.read(n) for n in z.namelist()}
    members['reader.onnx'] = onnx
    m = json.loads(members['manifest.json'])
    m['version'] = a.version
    m['name'] = f'{a.name} [{run.name} fold {fold}]'
    m['created'] = datetime.date.today().isoformat()
    for n, b in members.items():
        if n in m.get('files', {}):
            m['files'][n] = hashlib.sha256(b).hexdigest()
    members['manifest.json'] = json.dumps(m, indent=1, ensure_ascii=False).encode()
    with zipfile.ZipFile(a.out, 'w', zipfile.ZIP_DEFLATED) as out:
        for n in z.namelist():
            out.writestr(n, members[n])
    print(f'wrote {a.out}: v{a.version}, reader from {run.name} fold {fold} (val exact {score:.3f}), {len(onnx) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
