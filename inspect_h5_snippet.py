import sys
import argparse
from pathlib import Path

try:
    import h5py
    import numpy as np
except Exception:
    print('H5PY_MISSING')
    sys.exit(0)


    def analyze_file(fpath: str, thresholds):
        """Open an HDF5 file, list datasets and print basic stats plus threshold counts.

        Prints lines in the following formats:
          KEYS|key1,key2,...
          KEY_STATS|<key>|<shape>|<dtype>|min|max|mean|std
          THRESH|<key>|<threshold>|<count_above>|<proportion>
        """
        p = Path(fpath)
        if not p.exists():
            print('OPEN_ERROR|File not found: ' + str(p))
            return

        try:
            with h5py.File(str(p), 'r') as f:
                keys = list(f.keys())
                print('KEYS|' + ','.join(keys))

                for k in keys:
                    try:
                        arr = np.array(f[k])

                        # Only analyze numeric arrays
                        if not np.issubdtype(arr.dtype, np.number):
                            print(f'KEY_STATS|{k}|{arr.shape}|{arr.dtype}|NON_NUMERIC')
                            continue

                        # Flatten to 1D for statistics
                        flat = arr.ravel()

                        # Compute basic stats (use float for safety)
                        flat_f = flat.astype(np.float64)
                        amin = float(np.nanmin(flat_f)) if flat_f.size else float('nan')
                        amax = float(np.nanmax(flat_f)) if flat_f.size else float('nan')
                        amean = float(np.nanmean(flat_f)) if flat_f.size else float('nan')
                        astd = float(np.nanstd(flat_f)) if flat_f.size else float('nan')

                        print(f'KEY_STATS|{k}|{arr.shape}|{arr.dtype}|{amin:.6g}|{amax:.6g}|{amean:.6g}|{astd:.6g}')

                        # For each threshold, compute count and proportion of elements > threshold
                        for t in thresholds:
                            try:
                                tval = float(t)
                            except Exception:
                                continue

                            if flat.size == 0:
                                cnt = 0
                                prop = 0.0
                            else:
                                cnt = int(np.sum(flat_f > tval))
                                prop = float(cnt) / float(flat_f.size)

                            print(f'THRESH|{k}|{tval:.6g}|{cnt}|{prop:.6f}')

                    except Exception as e:
                        print('KEY_READ_ERROR|' + k + '|' + str(e))
        except Exception as e:
            print('OPEN_ERROR|' + str(e))


    def parse_thresholds(s: str):
        if not s:
            return [0.5]
        parts = [p.strip() for p in s.split(',') if p.strip()]
        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except Exception:
                pass
        return vals if vals else [0.5]


    def main():
        parser = argparse.ArgumentParser(description='Inspect HDF5 file and compute stats at multiple thresholds')
        parser.add_argument('--file', '-f', type=str, required=False,
                            default=r"D:\\DC Package\\data\\brats2020\\volume_70_slice_50.h5",
                            help='Path to .h5 file')
        parser.add_argument('--thresholds', '-t', type=str, required=False,
                            default='0.5',
                            help='Comma-separated thresholds to evaluate (e.g. "0.1,0.5,0.9")')

        args = parser.parse_args()
        thresholds = parse_thresholds(args.thresholds)
        analyze_file(args.file, thresholds)


    if __name__ == '__main__':
        main()
