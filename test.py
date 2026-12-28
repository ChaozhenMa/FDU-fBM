"""One inference entry point for a file pair or explicitly selected folders.

This script generates fusion images. It does not calculate benchmark metrics.
No operation runs merely by importing this module.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import numpy as np
from PIL import Image
import torch

from config import cfg, ROOT
from runtime_io import select_device, load_model, read_pair, crop, output_u8, empty_output, sha256


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ir', type=Path, required=True)
    ap.add_argument('--vi', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, default=Path(cfg.checkpoint))
    ap.add_argument('--dataset-type', choices=['MSRS', 'M3FD', 'TNO'], default='MSRS')
    ap.add_argument('--out', type=Path, default=ROOT/'results/fused')
    ap.add_argument('--reference', type=Path, help='Existing PNG or folder for an exact pixel comparison')
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()
    if args.ir.is_file() and args.vi.is_file():
        pairs = [(args.ir, args.vi)]
    elif args.ir.is_dir() and args.vi.is_dir():
        pairs = []
        for ir in sorted(args.ir.iterdir()):
            if ir.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'):
                continue
            if args.dataset_type == 'TNO' and not (args.vi / ir.name).is_file():
                match = re.fullmatch(r'IR(\d+)\.tif', ir.name, re.IGNORECASE)
                if not match:
                    raise ValueError(f'Unrecognized TNO IR filename: {ir.name}')
                vi = args.vi / f'VIS{match.group(1)}.tif'
            else:
                vi = args.vi / ir.name
            if not vi.is_file():
                raise FileNotFoundError(f'No aligned visible input: {vi}')
            pairs.append((ir, vi))
    else:
        ap.error('Provide either two existing files or two existing folders')
    if not pairs:
        ap.error('No image pairs found')
    if args.reference and not args.reference.exists():
        ap.error('The requested reference path does not exist')
    if args.reference and args.reference.is_file() and len(pairs) != 1:
        ap.error('A single reference file requires a single input pair')
    if not args.checkpoint.is_file():
        ap.error('Supply --checkpoint with a trained fusion state_dict. See README.md.')
    if len({ir.stem.casefold() for ir, _ in pairs}) != len(pairs):
        ap.error('Input filenames produce duplicate PNG names')
    out = empty_output(args.out)
    device = select_device(args.device)
    model = load_model(args.checkpoint, device)
    records = []
    with torch.inference_mode():
        for ir, vi in pairs:
            u, v, cb, cr, info = read_pair(ir, vi, device)
            result = model(u, v)[0][-1]
            array = output_u8(crop(result, info), crop(cb, info), crop(cr, info), args.dataset_type != 'TNO')
            target = out / (ir.stem + '.png')
            Image.fromarray(array).save(target)
            rec = {'input_ir': ir.name, 'input_vi': vi.name, 'ir_sha256': sha256(ir), 'vi_sha256': sha256(vi),
                   'output': target.name, 'output_sha256': sha256(target)}
            if args.reference:
                ref = args.reference / target.name if args.reference.is_dir() else args.reference
                if not ref.is_file():
                    raise FileNotFoundError(f'Missing requested reference: {ref}')
                with Image.open(ref) as im:
                    expected = np.asarray(im.convert('RGB'))
                if expected.shape != array.shape:
                    raise ValueError(f'Reference has a different shape: {ref}')
                difference = np.abs(array.astype(np.int16) - expected.astype(np.int16))
                rec.update(reference_sha256=sha256(ref), exact_pixels=bool(np.array_equal(array, expected)),
                           max_u8_difference=int(difference.max()), mean_u8_difference=float(difference.mean()))
            records.append(rec)
            print(f'{target.name}: ' + (f'exact_pixels={rec["exact_pixels"]}' if args.reference else 'saved'))
    report = {'dataset_type': args.dataset_type, 'stages': cfg.num_stages, 'hurst_index': cfg.hurst_index, 'checkpoint_sha256': sha256(args.checkpoint),
              'device': str(device), 'torch_version': torch.__version__, 'samples': len(records), 'records': records}
    (out/'inference_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.reference and not all(r['exact_pixels'] for r in records):
        print('Reference pixels differ; see inference_report.json', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
