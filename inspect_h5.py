import h5py, os
p='data/brats2020/volume_1_slice_0.h5'
print('path', p, 'exists', os.path.exists(p))
if os.path.exists(p):
    with h5py.File(p,'r') as f:
        print('keys:', list(f.keys()))
        for k in f.keys():
            try:
                d = f[k]
                print(k, getattr(d,'shape', None), getattr(d,'dtype', None))
            except Exception as e:
                print('error reading key', k, e)
else:
    print('file not found')
