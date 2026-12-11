import csv
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr

root = Path(__file__).resolve().parent
folders = list((root / 'output').glob('*/ckpt'))
if len(folders) != 1:
    raise RuntimeError(f'Expected one run, found {folders}')
run = folders[0].parent
rows = []
for index, (domain, count) in enumerate([('UBFC',42), ('UBFCA',42), ('PURE',59), ('PUREA',59)]):
    for model in ('stu','teacher'):
        assert (run/'ckpt'/f'rppg_estimator_{model}_dataset_{index}.pth').is_file()
    with (run / f'{domain}_hr.csv').open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == len({r['recording'] for r in records}) == count
    reference = np.array([float(r['reference_bpm']) for r in records])
    prediction = np.array([float(r['predicted_bpm']) for r in records])
    error = prediction - reference
    metrics = [abs(error).mean(), np.sqrt((error**2).mean()), error.std(), pearsonr(reference,prediction).statistic]
    assert np.isfinite(metrics).all()
    rows.append([domain, count, *metrics])
means = np.mean([row[2:] for row in rows], axis=0)
with (root/'metrics.csv').open('w',newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['domain','videos','MAE_bpm','RMSE_bpm','SD_bpm','Pearson_r'])
    writer.writerows(rows)
    writer.writerow(['MEAN','',*means])
print((root/'metrics.csv').read_text(), flush=True)
