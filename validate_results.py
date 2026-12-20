"""Kaydedilen sonuçları yeniden model eğitmeden bağımsız olarak denetle."""
from pathlib import Path
import gzip
import hashlib
import io
import json
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score

root = Path(__file__).resolve().parent
r = root / 'results'
audit = json.loads((r / 'data_audit.json').read_text())
manifest = pd.read_csv(r / 'split_manifest.csv', dtype={'group': str})
train = manifest.query('split == "train"')
test = manifest.query('split == "test"')
assert set(train.group).isdisjoint(set(test.group))
assert len(train) == audit['train_n'] and len(test) == audit['test_n']
assert len(manifest) == audit['model_rows'] >= 1000
features = pd.read_csv(r / 'used_features.csv')
assert len(features) >= 8 and set(features.type) == {'categorical', 'numerical'}
assert not {'flow_duration', 'Attack_type', 'y_class', 'Unnamed: 0'}.intersection(features.feature)
assert not any('iat' in c or 'rate' in c or 'per_sec' in c or 'bulk' in c or 'subflow' in c for c in features.feature)
assert pd.read_csv(r / 'cv_split_audit.csv').overlap_groups.eq(0).all()
raw_bytes = gzip.decompress((root / 'data/RT_IOT2022.csv.gz').read_bytes())
assert hashlib.sha256(raw_bytes).hexdigest() == audit['source_sha256']
raw = pd.read_csv(io.BytesIO(raw_bytes))
raw_x = raw.loc[manifest.source_row, features.feature].copy()
raw_x['service'] = raw_x['service'].replace('-', 'unknown_service')
assert pd.util.hash_pandas_object(raw_x, index=False).astype(str).tolist() == manifest.group.tolist()

cm = pd.read_csv(r / 'classification_metrics.csv').set_index('model')
cp = pd.read_csv(r / 'classification_test_predictions.csv')
assert set(cp.source_row) == set(test.source_row)
normal_types = {'Thing_Speak', 'MQTT_Publish', 'Wipro_bulb'}
expected_y = (~raw.iloc[cp.source_row]['Attack_type'].isin(normal_types)).astype(int).to_numpy()
assert np.array_equal(expected_y, cp.actual)
for model in cm.index:
    p = cp[model]
    assert np.isclose(accuracy_score(cp.actual, p), cm.loc[model, 'test_accuracy'])
    assert np.isclose(f1_score(cp.actual, p, average='macro'), cm.loc[model, 'test_f1_macro'])
    matrix = pd.read_csv(r / f'confusion_{model}.csv', index_col=0).to_numpy()
    assert np.array_equal(matrix, confusion_matrix(cp.actual, p, labels=[0, 1]))
    assert matrix.sum() == len(test)
assert cp.Baseline_majority.nunique() == 1
expected_majority = int((~raw.iloc[train.source_row]['Attack_type'].isin(normal_types)).astype(int).mode().iloc[0])
assert cp.Baseline_majority.eq(expected_majority).all()

rm = pd.read_csv(r / 'regression_metrics.csv').set_index('model')
rp = pd.read_csv(r / 'regression_test_predictions.csv')
assert set(rp.source_row) == set(test.source_row)
assert np.allclose(raw.iloc[rp.source_row].flow_duration, rp.actual_seconds)
for model in rm.index:
    p = rp[model]
    assert np.isfinite(p).all()
    for metric, calculated in {
        'MAE': mean_absolute_error(rp.actual_seconds, p),
        'MSE': mean_squared_error(rp.actual_seconds, p),
        'RMSE': np.sqrt(mean_squared_error(rp.actual_seconds, p)),
        'R2': r2_score(rp.actual_seconds, p),
    }.items():
        assert np.isclose(calculated, rm.loc[model, 'test_' + metric], rtol=1e-10, atol=1e-10)
assert rp.Baseline_mean.nunique() == 1
assert rp.Baseline_median.nunique() == 1
train_duration = raw.iloc[train.source_row].flow_duration
assert np.isclose(rp.Baseline_mean.iloc[0], train_duration.mean())
assert np.isclose(rp.Baseline_median.iloc[0], train_duration.median())

cv_c = pd.read_csv(r / 'classification_cv_all.csv')
cv_r = pd.read_csv(r / 'regression_cv_all.csv')
c_select = json.loads((r / 'classification_selection.json').read_text())
r_select = json.loads((r / 'regression_selection.json').read_text())
assert cv_c.groupby('family').mean_test_score.max().idxmax() == c_select['selected_family_by_training_cv']
assert cv_r.groupby('family').mean_test_mae.max().idxmax() == r_select['selected_family_by_training_cv']
assert not c_select['test_used_for_selection'] and not r_select['test_used_for_selection']
cluster = pd.read_csv(r / 'clustering_k_selection.csv')
k_select = json.loads((r / 'clustering_selection.json').read_text())
assert int(cluster.loc[cluster.silhouette_sample.idxmax(), 'k']) == k_select['selected_k']
assert pd.read_csv(r / 'cluster_profiles.csv').n.sum() == len(train)
assert not k_select['targets_used']

notebook = nbformat.read(root / 'IoT_ML_F26.ipynb', as_version=4)
nbformat.validate(notebook)
code_cells = [c for c in notebook.cells if c.cell_type == 'code']
assert all(c.execution_count is not None for c in code_cells)
assert not any(o.output_type == 'error' for c in code_cells for o in c.outputs)
assert any(o.output_type == 'display_data' and 'image/png' in o.data for c in code_cells for o in c.outputs)
# Defterde çalıştırılan kod ile .py deney kodu aynı mı? Kurulum hücresi hariç.
script = (root / 'run_experiment.py').read_text()
sections = []
buffer = []
mode = None
for line in script.splitlines():
    if line.startswith('# %%'):
        if mode == 'code' and '\n'.join(buffer).strip():
            sections.append('\n'.join(buffer).strip())
        buffer = []
        mode = 'markdown' if '[markdown]' in line else 'code'
    else:
        buffer.append(line)
if mode == 'code' and '\n'.join(buffer).strip():
    sections.append('\n'.join(buffer).strip())
assert sections == [c.source for c in code_cells[1:]]
summary = {'result': 'PASS', 'checks': ['source SHA-256', 'source-linked input group hashes', 'source-linked ground truth',
    'training-only baselines', 'target-free X', 'disjoint input groups',
    'CV split overlap', 'row alignment', 'recomputed test metrics', 'confusion counts',
    'CV-only model selection', 'target-free clustering', 'executed notebook outputs',
    'notebook / Python source equivalence'],
    'note': 'Bu denetimler metrik/bölme tutarlılığını sınar; modelin başka ağlara genellemesini kanıtlamaz.'}
(r / 'validation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(summary, ensure_ascii=False, indent=2))
