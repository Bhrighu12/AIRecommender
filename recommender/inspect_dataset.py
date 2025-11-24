from datasets import load_dataset

DATASET_NAME = 'ms_marco'
DATASET_CONFIG = 'v1.1'

print('Loading dataset...')
ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split='train[:100]')
print('Columns:', ds.column_names)

# print first 5 records for relevant fields
for i in range(5):
    item = ds[i]
    print('--- item', i)
    for k, v in item.items():
        if k == 'passages':
            print(k, '->', type(v))
            # show passages contents
            print('passages keys:', list(v.keys()))
            # if passages contains a list under some key, show its first element
            for pk, pv in v.items():
                print('  ', pk, '->', type(pv))
                if isinstance(pv, (list, tuple)) and len(pv) > 0:
                    print('    first element type:', type(pv[0]))
                    print('    first element sample:', pv[0])
        else:
            print(k, '->', type(v), v if (isinstance(v, (str, int)) or (isinstance(v, list) and len(str(v))<200)) else str(type(v)))
