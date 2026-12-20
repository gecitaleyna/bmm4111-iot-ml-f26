# %% [markdown]
# # IoT ağ trafiği: bir veri kümesi, üç problem
# BMM4111 / Aleyna Geçit. Bu defter kodu, gerçek deney sonuçlarını ve öğrenme
# açıklamalarını içerir. El yazısı rapor için kendi yorumlarını oluştur.
#
# **Gözlem:** tamamlanmış bir bağlantının trafik özeti. **Sınıflandırma:**
# normal/saldırı. **Regresyon:** `flow_duration` (saniye). **Kümeleme:**
# hedefler kullanılmadan trafik davranışları. Canlı saldırı engelleme veya
# görülmemiş kurumlara genelleme bu deneyde sınanmıyor.
#
# Veri: https://archive.ics.uci.edu/dataset/942/rt-iot2022
# DOI: https://doi.org/10.24432/C5P338 ; lisans: CC BY 4.0.
# Alan tanımları: https://github.com/zeek-flowmeter/zeek-flowmeter

# %%
# Colab'da önce aşağıdaki kurulum hücresini, ardından tüm hücreleri çalıştır.
# Yerelde: python -m pip install -r requirements.txt ; python run_experiment.py
import gzip
import hashlib
import io
import json
import platform
import time
import warnings
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, recall_score, r2_score, silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
np.random.seed(SEED)
ROOT = Path.cwd()
DATA_DIR = ROOT / 'data'
OUT = ROOT / 'results'
FIG = OUT / 'figures'
for directory in [DATA_DIR, OUT, FIG]:
    directory.mkdir(parents=True, exist_ok=True)
SOURCE_URL = 'https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip'
EXPECTED_SHA256 = '956956c09c1764584fa08acd0f6876475626bcedcd6a6b1f8c492c2e9a2089ea'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 120, 'savefig.dpi': 170})
COLORS = ['#187f8c', '#df7a36', '#4359a1', '#79579b', '#7c963c', '#ca6380', '#6e7b85', '#a37736']

def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')

def show_table(frame):
    try:
        from IPython import get_ipython
        from IPython.display import display
        if get_ipython() is not None:
            display(frame)
            return
    except ImportError:
        pass
    print(frame.to_string(index=False))

def finish_figure(name):
    plt.tight_layout()
    path = FIG / name
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
        if get_ipython() is not None:
            display(Image(filename=str(path)))
    except ImportError:
        pass

VERSIONS = {'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
            'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__, 'seed': SEED}
save_json('environment.json', VERSIONS)
print(VERSIONS)

# %% [markdown]
# ## 1. Kaynağı doğrula ve veriyi tanı
# Kaynak dosyanın SHA-256 özeti kontrol edilir; böylece değişmiş bir veriyle
# farkında olmadan başka sonuçlar üretmeyiz. Paketle gelen sıkıştırılmış kopya
# varsa internet gerekmez; yoksa özgün UCI dosyası indirilir.

# %%
csv_path = DATA_DIR / 'RT_IOT2022.csv'
gz_path = DATA_DIR / 'RT_IOT2022.csv.gz'
if csv_path.exists():
    raw_bytes = csv_path.read_bytes()
elif gz_path.exists():
    raw_bytes = gzip.decompress(gz_path.read_bytes())
else:
    request = Request(SOURCE_URL, headers={'User-Agent': 'BMM4111-course-project/1.0'})
    with urlopen(request, timeout=90) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    raw_bytes = archive.read('RT_IOT2022')
    gz_path.write_bytes(gzip.compress(raw_bytes, mtime=0))
source_hash = hashlib.sha256(raw_bytes).hexdigest()
if source_hash != EXPECTED_SHA256:
    raise ValueError('UCI dosyası beklenen sürümle aynı değil. Veri sürümünü kontrol edin.')
raw = pd.read_csv(io.BytesIO(raw_bytes))
assert raw.shape == (123117, 85)
assert raw['flow_duration'].ge(0).all()
normal_types = {'Thing_Speak', 'MQTT_Publish', 'Wipro_bulb'}
expected_types = normal_types | {'DOS_SYN_Hping', 'ARP_poisioning', 'NMAP_UDP_SCAN',
    'NMAP_XMAS_TREE_SCAN', 'NMAP_OS_DETECTION', 'NMAP_TCP_scan', 'DDOS_Slowloris',
    'Metasploit_Brute_Force_SSH', 'NMAP_FIN_SCAN'}
assert set(raw['Attack_type'].unique()) == expected_types
raw['y_class'] = (~raw['Attack_type'].isin(normal_types)).astype(int)
raw_labels = raw['Attack_type'].value_counts().rename_axis('original_label').reset_index(name='count')
raw_labels.to_csv(OUT / 'original_label_counts.csv', index=False)
show_table(raw_labels)
print('Ham kayıt:', len(raw), '| Kimlik ve hedef hariç özgün özellik:', 83)
print('Eksik hücre:', int(raw.isna().sum().sum()))
print('Sonsuz sayısal değer:', int((~np.isfinite(raw.select_dtypes('number'))).sum().sum()))
print('Tam satır tekrarı (CSV sıra sütunu hariç):', int(raw.drop(columns='Unnamed: 0').duplicated().sum()))

# %% [markdown]
# ## 2. Ortak X ve iki ayrı y oluştur
# `Attack_type` ve ondan türeyen `y_class` bütün X'lerden çıkarılır.
# `flow_duration` da bütün X'lerden çıkarılır. Süre = paket sayısı / paket hızı
# gibi bir hesapla hedefin geri elde edilmesini önlemek için hız, paketler arası
# zaman, aktif/boşta zaman, subflow ve bulk alanlarını da kullanmayız.
# Portlar deney kurulumunu ezberletme riski nedeniyle dışarıda tutulur.
# Geriye **39 sayısal + 2 kategorik = 41 özellik** kalır.
#
# `service` UCI önizlemesinde sayısal gibi etiketlense de dosyada `dns`, `http`,
# `mqtt` gibi metinlerdir; kategorik işlenir. `-` tanınmayan/uygulanmayan servisi
# gösteren ayrı bir kategori olarak `unknown_service` adına çevrilir.

# %%
def exclusion_reason(column):
    if column in ['Attack_type', 'y_class']:
        return 'Sınıflandırma hedefi veya kaynağı'
    if column == 'flow_duration':
        return 'Regresyon hedefi'
    if column == 'Unnamed: 0':
        return 'CSV sıra/kimlik sütunu'
    if column in ['id.orig_p', 'id.resp_p']:
        return 'Port: deney ortamına özgü ipucu riski'
    if 'iat' in column or column.startswith(('active.', 'idle.')):
        return 'Zaman bilgisi: süre hedefini açığa çıkarabilir'
    if 'per_sec' in column or 'rate' in column:
        return 'Süre kullanılarak hesaplanmış hız'
    if 'subflow' in column or 'bulk' in column:
        return 'Zaman eşiklerine dayalı alt akış/iletim özeti'
    return None

excluded = {c: exclusion_reason(c) for c in raw if exclusion_reason(c)}
feature_cols = [c for c in raw if c not in excluded]
cat_cols = ['proto', 'service']
num_cols = [c for c in feature_cols if c not in cat_cols]
assert len(feature_cols) == 41 and len(num_cols) == 39
assert not {'flow_duration', 'Attack_type', 'y_class'}.intersection(feature_cols)
raw['service'] = raw['service'].replace('-', 'unknown_service')
pd.DataFrame([{'column': c, 'reason': r} for c, r in excluded.items()]).to_csv(OUT / 'excluded_features.csv', index=False)
pd.DataFrame({'feature': feature_cols,
              'type': ['categorical' if c in cat_cols else 'numerical' for c in feature_cols]}).to_csv(OUT / 'used_features.csv', index=False)

# %% [markdown]
# ## 3. Tekilleştirme ve grup korumalı eğitim/test bölmesi
# İki farklı tekrar kavramını ayırıyoruz: özgün dosyada tüm alanları aynı olan
# kayıtlar ile seçtiğimiz modelleme temsilinde aynı olan kayıtlar aynı şey değildir.
# X, y_class ve y_duration üçlüsü aynı olanları bir kez tutarız. Bu işlem ham
# trafikteki sıklıkları değiştirir: sonuçlar ham ağ prevalansına değil, bu
# **benzersiz modelleme kayıtlarına** aittir. Farklı hedefi olan aynı X korunur.
#
# Aynı X'e sahip kayıtlar bir grup sayılır. Sabit seed ile StratifiedGroupKFold'un
# ilk dış katı test olarak ayrılır. Model başarısına bakıp kat seçilmez.
# İç üç CV katı sadece eğitimde kurulur; regresyonda da aynı bölmeler kullanılır.
# Kaynak CSV'de yakalama zamanı/cihaz kimliği yoktur: bu gruplama gerçek oturum,
# kurum veya zaman bakımından bağımsızlığı garanti etmez.

# %%
model_data = raw.drop_duplicates(subset=feature_cols + ['y_class', 'flow_duration']).reset_index(drop=False).rename(columns={'index': 'source_row'})
X = model_data[feature_cols].copy()
y_class = model_data['y_class'].copy()
y_duration = model_data['flow_duration'].copy()
assert X[num_cols].min().min() >= 0
groups = pd.util.hash_pandas_object(X, index=False).astype(str)
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(outer.split(X, y_class, groups))
X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
yc_train, yc_test = y_class.iloc[train_idx], y_class.iloc[test_idx]
yr_train, yr_test = y_duration.iloc[train_idx], y_duration.iloc[test_idx]
g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]
assert set(g_train).isdisjoint(set(g_test))
inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
cv_splits = list(inner.split(X_train, yc_train, g_train))
fold_audit = []
for fold, (a, b) in enumerate(cv_splits, 1):
    assert set(g_train.iloc[a]).isdisjoint(set(g_train.iloc[b]))
    fold_audit.append({'fold': fold, 'train_n': len(a), 'validation_n': len(b),
                       'train_attack_ratio': float(yc_train.iloc[a].mean()),
                       'validation_attack_ratio': float(yc_train.iloc[b].mean()),
                       'overlap_groups': 0})
pd.DataFrame(fold_audit).to_csv(OUT / 'cv_split_audit.csv', index=False)
pd.DataFrame({'source_row': model_data['source_row'], 'group': groups,
              'split': np.where(np.isin(np.arange(len(model_data)), test_idx), 'test', 'train')}).to_csv(OUT / 'split_manifest.csv', index=False)
quality = {
    'source_sha256': source_hash, 'raw_rows': len(raw), 'raw_features': 83,
    'raw_missing_cells': int(raw.isna().sum().sum()),
    'original_duplicates_excluding_index': int(raw.drop(columns=['Unnamed: 0']).duplicated().sum()),
    'model_rows': len(model_data), 'removed_repeated_model_records': len(raw) - len(model_data),
    'features': len(feature_cols), 'numerical_features': len(num_cols), 'categorical_features': len(cat_cols),
    'unique_input_groups': int(groups.nunique()),
    'ambiguous_class_input_groups': int(pd.DataFrame({'g': groups, 'y': y_class}).groupby('g').y.nunique().gt(1).sum()),
    'train_n': len(train_idx), 'test_n': len(test_idx), 'train_groups': int(g_train.nunique()), 'test_groups': int(g_test.nunique()),
    'train_normal': int(yc_train.eq(0).sum()), 'train_attack': int(yc_train.eq(1).sum()),
    'test_normal': int(yc_test.eq(0).sum()), 'test_attack': int(yc_test.eq(1).sum()),
    'raw_class_counts': raw['y_class'].value_counts().sort_index().to_dict(),
    'model_class_counts': y_class.value_counts().sort_index().to_dict(),
    'train_duration_quantiles': yr_train.quantile([0, .25, .5, .75, .95, .99, 1]).to_dict(),
    'zero_durations_model': int(y_duration.eq(0).sum()),
    'train_test_group_overlap': 0,
}
save_json('data_audit.json', quality)
print(json.dumps(quality, ensure_ascii=False, indent=2))
show_table(pd.DataFrame(fold_audit))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, data, title in zip(axes, [raw.y_class, y_class], ['Ham veri', 'Benzersiz modelleme kayıtları']):
    counts = data.value_counts().reindex([0, 1])
    ax.bar(['Normal', 'Saldırı'], counts, color=COLORS[:2])
    ax.set(title=title, ylabel='Kayıt sayısı')
finish_figure('01_class_distribution.png')
plt.figure(figsize=(7, 3.2))
plt.hist(np.log1p(yr_train), bins=55, color=COLORS[0])
plt.xlabel('log(1 + bağlantı süresi [s])'); plt.ylabel('Eğitim kaydı sayısı')
plt.title('Süre dağılımı: uzun kuyruk ve sıfır süreler')
finish_figure('02_duration_distribution.png')

# %% [markdown]
# ## 4. Ön işlemeyi her eğitim katında yeniden öğren
# Sayısallarda medyan tamamlama, sabit log1p dönüşümü ve StandardScaler;
# kategoriklerde en sık değerle tamamlama ve OneHotEncoder kullanılır.
# Sabit sütunlar VarianceThreshold ile yalnız eğitimden belirlenir.
# Log1p uç değerlerin baskısını azaltır; geçerli uzun bağlantıları silmeyiz.
# Pipeline, GridSearchCV içinde klonlandığından her doğrulama katının ölçek ve
# kategori bilgisi o katın eğitim kısmından öğrenilir.
# ANN'de early_stopping=False: otomatik satır bazlı iç bölmeyle aynı grubun
# iki tarafa da düşmesini önlüyoruz; eğitim kaybına dayalı durma kullanılır.

# %%
def make_preprocessor():
    numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scale', StandardScaler()),
    ])
    categorical = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return Pipeline([
        ('columns', ColumnTransformer([('numeric', numeric, num_cols),
                                      ('categorical', categorical, cat_cols)])),
        ('nonconstant', VarianceThreshold()),
    ])

def class_metrics(y, prediction):
    return {'accuracy': accuracy_score(y, prediction),
            'precision_attack': precision_score(y, prediction, zero_division=0),
            'recall_attack': recall_score(y, prediction, zero_division=0),
            'f1_attack': f1_score(y, prediction, zero_division=0),
            'precision_macro': precision_score(y, prediction, average='macro', zero_division=0),
            'recall_macro': recall_score(y, prediction, average='macro', zero_division=0),
            'f1_macro': f1_score(y, prediction, average='macro', zero_division=0)}

def reg_metrics(y, prediction):
    return {'MAE': mean_absolute_error(y, prediction), 'MSE': mean_squared_error(y, prediction),
            'RMSE': float(np.sqrt(mean_squared_error(y, prediction))), 'R2': r2_score(y, prediction)}

def nonnegative_expm1(values):
    return np.maximum(np.expm1(values), 0.0)

# %% [markdown]
# ## 5. Sınıflandırma: ANN ve Random Forest'ı eğitim CV'siyle karşılaştır
# 0 normal, 1 saldırıdır. Karar eşiği varsayılan 0.5 kalır; testle ayarlanmaz.
# Birincil ölçüt macro F1: iki sınıfa eşit önem verir. Saldırı recall ve precision
# ayrıca raporlanır; yüksek doğruluk tek başına yeterli değildir.
# ANN'de (32,) ve (64,32) mimarileri, iki L2 alpha değeri denenir.
# Random Forest'ta derinlik ve yaprak büyüklüğü eğitim CV'sinde seçilir.

# %%
classification_searches = {}
classification_cv_tables = []
warning_records = []
classification_specs = [
    ('ANN', MLPClassifier(max_iter=400, batch_size=256, early_stopping=False,
        n_iter_no_change=25, tol=1e-4, random_state=SEED),
        {'model__hidden_layer_sizes': [(32,), (64, 32)], 'model__alpha': [0.001, 0.01]}),
    ('RandomForest', RandomForestClassifier(n_estimators=120, class_weight='balanced',
        random_state=SEED, n_jobs=2),
        {'model__max_depth': [8, None], 'model__min_samples_leaf': [2, 8]}),
]
for name, estimator, grid in classification_specs:
    print('Eğitim CV başlıyor:', name, flush=True)
    search = GridSearchCV(Pipeline([('prep', make_preprocessor()), ('model', estimator)]),
        grid, scoring='f1_macro', cv=cv_splits, n_jobs=1, refit=True,
        return_train_score=True, error_score='raise')
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always')
        search.fit(X_train, yc_train)
    warning_records += [{'stage': name, 'category': w.category.__name__, 'message': str(w.message)} for w in caught]
    result = pd.DataFrame(search.cv_results_)
    result.insert(0, 'family', name)
    classification_cv_tables.append(result)
    classification_searches[name] = search
    print(name, 'CV macro F1=', round(search.best_score_, 5), 'ayar=', search.best_params_,
          'süre=', round(time.perf_counter() - started, 1), 's', flush=True)
classification_cv = pd.concat(classification_cv_tables, ignore_index=True)
classification_cv.to_csv(OUT / 'classification_cv_all.csv', index=False)
best_classification_name = max(classification_searches, key=lambda k: classification_searches[k].best_score_)
classification_models = {k: v.best_estimator_ for k, v in classification_searches.items()}
class_baseline = Pipeline([('prep', make_preprocessor()), ('model', DummyClassifier(strategy='most_frequent'))])
with threadpool_limits(limits=1):
    class_baseline_cv = cross_val_score(class_baseline, X_train, yc_train, cv=cv_splits, scoring='f1_macro', n_jobs=1)
class_baseline.fit(X_train, yc_train)
classification_models = {'Baseline_majority': class_baseline, **classification_models}
save_json('classification_selection.json', {'primary_metric': 'f1_macro', 'selected_family_by_training_cv': best_classification_name,
    'best_parameters': {k: v.best_params_ for k, v in classification_searches.items()},
    'decision_threshold': 0.5, 'test_used_for_selection': False})
show_table(classification_cv[['family', 'params', 'mean_train_score', 'mean_test_score', 'std_test_score']])

# %% [markdown]
# ## 6. Regresyon: süreyi eğitim CV'siyle modelle
# Süre gerçek bir sayısal ölçümdür. Sabit log1p hedef dönüşümü, ağır kuyruğun
# etkisini azaltabilir. Ridge bu dönüşümle denenir; Random Forest için özgün
# hedef ve log hedef seçenekleri eğitim CV'sinde karşılaştırılır.
# CV seçimi **özgün saniye ölçeğinde MAE** ile yapılır. Sonuçtaki negatif CV
# skorunun eksi işaretini kaldırmak gerekir; hata negatif değildir.
# Ortalama baseline zorunlu karşılaştırmadır; MAE için güçlü bir referans olan
# medyan baseline da eklenir. Hiçbir uzun bağlantı hedef değerine bakılarak atılmaz.

# %%
ridge = Pipeline([('prep', make_preprocessor()), ('model', TransformedTargetRegressor(
    regressor=Ridge(), func=np.log1p, inverse_func=nonnegative_expm1))])
rf_raw = RandomForestRegressor(n_estimators=120, random_state=SEED, n_jobs=2)
rf_log = TransformedTargetRegressor(regressor=clone(rf_raw), func=np.log1p, inverse_func=nonnegative_expm1)
regression_specs = [
    ('Ridge_log_target', ridge, {'model__regressor__alpha': [0.1, 10.0, 100.0]}),
    ('RandomForestRegressor', Pipeline([('prep', make_preprocessor()), ('model', clone(rf_raw))]), [
        {'model': [clone(rf_raw)], 'model__max_depth': [10, None], 'model__min_samples_leaf': [2, 8]},
        {'model': [rf_log], 'model__regressor__max_depth': [10, None], 'model__regressor__min_samples_leaf': [2, 8]},
    ]),
]
regression_searches = {}
regression_cv_tables = []
for name, estimator, grid in regression_specs:
    print('Eğitim CV başlıyor:', name, flush=True)
    search = GridSearchCV(estimator, grid,
        scoring={'mae': 'neg_mean_absolute_error', 'rmse': 'neg_root_mean_squared_error', 'r2': 'r2'},
        refit='mae', cv=cv_splits, n_jobs=1, return_train_score=True, error_score='raise')
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always')
        search.fit(X_train, yr_train)
    warning_records += [{'stage': name, 'category': w.category.__name__, 'message': str(w.message)} for w in caught]
    result = pd.DataFrame(search.cv_results_)
    result.insert(0, 'family', name)
    regression_cv_tables.append(result)
    regression_searches[name] = search
    print(name, 'CV MAE=', round(-search.best_score_, 5), 's |', search.best_params_,
          '| süre=', round(time.perf_counter() - started, 1), 's', flush=True)
regression_cv = pd.concat(regression_cv_tables, ignore_index=True)
regression_cv.to_csv(OUT / 'regression_cv_all.csv', index=False)
best_regression_name = max(regression_searches, key=lambda k: regression_searches[k].best_score_)
regression_models = {}
regression_baseline_cv = {}
for strategy in ['mean', 'median']:
    name = 'Baseline_' + strategy
    estimator = Pipeline([('prep', make_preprocessor()), ('model', DummyRegressor(strategy=strategy))])
    with threadpool_limits(limits=1):
        scores = cross_val_score(estimator, X_train, yr_train, cv=cv_splits, scoring='neg_mean_absolute_error', n_jobs=1)
    estimator.fit(X_train, yr_train)
    regression_baseline_cv[name] = -scores
    regression_models[name] = estimator
regression_models.update({k: v.best_estimator_ for k, v in regression_searches.items()})
save_json('regression_selection.json', {'primary_metric': 'MAE_seconds',
    'selected_family_by_training_cv': best_regression_name,
    'best_parameters': {k: v.best_params_ for k, v in regression_searches.items()},
    'test_used_for_selection': False, 'MAPE': 'Hedef sıfır/sıfıra yakın süreler içerdiği için kullanılmadı.'})
show_table(regression_cv[['family', 'params', 'mean_test_mae', 'mean_test_rmse', 'mean_test_r2']])

# %% [markdown]
# ## 7. Kümeleme: hedeflerden tamamen bağımsız trafik grupları
# Yalnız X_train kullanılır; sınıf, süre ve test verisi bu seçime girmez.
# Ölçeklenmiş uzayda KMeans k=2..8 denenir. Silhouette en yüksek k seçilir;
# inertia/dirsek grafiği de sunulur. Silhouette, sabit seed'li en çok 2000 eğitim
# kaydından hesaplanan yaklaşık bir değerdir. Gerçek saldırı etiketi değildir.
# PCA sadece 2 boyutlu gösterimdir; KMeans tüm dönüştürülmüş özelliklerde çalışır.

# %%
cluster_preprocessor = make_preprocessor()
Z_train = cluster_preprocessor.fit_transform(X_train)
cluster_candidates = {}
cluster_rows = []
for k in range(2, 9):
    with threadpool_limits(limits=1):
        candidate = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = candidate.fit_predict(Z_train)
        silhouette = silhouette_score(Z_train, labels, sample_size=min(2000, len(Z_train)), random_state=SEED)
    cluster_candidates[k] = (candidate, labels)
    cluster_rows.append({'k': k, 'inertia': candidate.inertia_, 'silhouette_sample': silhouette,
                         'smallest_cluster': int(np.bincount(labels).min())})
cluster_scores = pd.DataFrame(cluster_rows)
best_k = int(cluster_scores.loc[cluster_scores.silhouette_sample.idxmax(), 'k'])
cluster_model, cluster_labels = cluster_candidates[best_k]
cluster_scores.to_csv(OUT / 'clustering_k_selection.csv', index=False)
profile_source = X_train.copy()
profile_source['cluster'] = cluster_labels
profile_columns = ['fwd_pkts_tot', 'bwd_pkts_tot', 'fwd_pkts_payload.tot', 'bwd_pkts_payload.tot', 'flow_SYN_flag_count', 'flow_ACK_flag_count']
cluster_profile = profile_source.groupby('cluster')[profile_columns].median().add_suffix('_median')
cluster_profile.insert(0, 'n', profile_source.groupby('cluster').size())
cluster_profile['proto_mode'] = profile_source.groupby('cluster')['proto'].agg(lambda v: v.mode().iat[0])
cluster_profile['service_mode'] = profile_source.groupby('cluster')['service'].agg(lambda v: v.mode().iat[0])
cluster_profile.to_csv(OUT / 'cluster_profiles.csv')
pd.crosstab(profile_source.cluster, profile_source.service, normalize='index').to_csv(OUT / 'cluster_service_shares.csv')
save_json('clustering_selection.json', {'selected_k': best_k, 'criterion': 'maximum sampled silhouette for k=2..8',
    'silhouette_sample_size': min(2000, len(Z_train)), 'fitted_on': 'X_train only', 'targets_used': False})
show_table(cluster_scores)
show_table(cluster_profile.reset_index())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(cluster_scores.k, cluster_scores.inertia, 'o-', color=COLORS[0])
axes[0].set(xlabel='Küme sayısı k', ylabel='Inertia (SSE)', title='Dirsek incelemesi')
axes[1].plot(cluster_scores.k, cluster_scores.silhouette_sample, 'o-', color=COLORS[1])
axes[1].axvline(best_k, linestyle='--', color='#666666', alpha=.7)
axes[1].set(xlabel='Küme sayısı k', ylabel='Örneklem silhouette', title='Küme sayısı seçimi')
finish_figure('03_cluster_selection.png')
with threadpool_limits(limits=1):
    pca = PCA(n_components=2, random_state=SEED).fit(Z_train)
    projection = pca.transform(Z_train)
sample_idx = np.random.default_rng(SEED).choice(len(Z_train), min(6000, len(Z_train)), replace=False)
plt.figure(figsize=(7, 4))
for cluster_id in range(best_k):
    idx = sample_idx[cluster_labels[sample_idx] == cluster_id]
    plt.scatter(projection[idx, 0], projection[idx, 1], s=9, alpha=.4,
                color=COLORS[cluster_id], label=f'Küme {cluster_id}')
plt.legend(markerscale=2); plt.xlabel('PCA 1'); plt.ylabel('PCA 2')
plt.title(f'Trafik grupları | 2 bileşen varyansı: %{pca.explained_variance_ratio_.sum()*100:.1f}')
finish_figure('04_cluster_pca.png')

# %% [markdown]
# ## 8. Ayarlar sabitlendikten sonra son test değerlendirmesi
# Aile ve ayarlar yukarıda yalnız eğitim CV'siyle seçildi. Aşağıda her ailenin
# seçilmiş sürümü ile baseline'ın eğitim/test ölçütleri hesaplanır. Test
# sonucuna göre ayar, özellik, eşik veya model değişikliği yapılmaz.
# Teste ait gerçek-tahmin çiftleri denetlenebilmesi için CSV olarak saklanır.

# %%
classification_rows = []
class_predictions = pd.DataFrame({'source_row': model_data.iloc[test_idx]['source_row'].to_numpy(), 'actual': yc_test.to_numpy()})
class_reports = {}
for name, fitted in classification_models.items():
    train_prediction, test_prediction = fitted.predict(X_train), fitted.predict(X_test)
    cv_mean = class_baseline_cv.mean() if name.startswith('Baseline') else classification_searches[name].best_score_
    cv_std = class_baseline_cv.std() if name.startswith('Baseline') else classification_searches[name].cv_results_['std_test_score'][classification_searches[name].best_index_]
    classification_rows.append({'model': name, 'CV_f1_macro': cv_mean, 'CV_std': cv_std,
        **{'train_' + k: v for k, v in class_metrics(yc_train, train_prediction).items()},
        **{'test_' + k: v for k, v in class_metrics(yc_test, test_prediction).items()}})
    class_predictions[name] = test_prediction
    class_reports[name] = classification_report(yc_test, test_prediction,
        target_names=['Normal', 'Saldırı'], output_dict=True, zero_division=0)
    matrix = confusion_matrix(yc_test, test_prediction, labels=[0, 1])
    pd.DataFrame(matrix, index=['actual_normal', 'actual_attack'], columns=['pred_normal', 'pred_attack']).to_csv(OUT / f'confusion_{name}.csv')
    fig, ax = plt.subplots(figsize=(4.5, 3.7))
    ConfusionMatrixDisplay(matrix, display_labels=['Normal', 'Saldırı']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set(title=f'{name} | test', xlabel='Tahmin', ylabel='Gerçek')
    finish_figure(f'05_confusion_{name}.png')
classification_results = pd.DataFrame(classification_rows)
classification_results.to_csv(OUT / 'classification_metrics.csv', index=False)
class_predictions.to_csv(OUT / 'classification_test_predictions.csv', index=False)
save_json('classification_reports.json', class_reports)
show_table(classification_results.round(5))
ann_model = classification_searches['ANN'].best_estimator_.named_steps['model']
plt.figure(figsize=(6, 3))
plt.plot(ann_model.loss_curve_, color=COLORS[0]); plt.xlabel('Epoch'); plt.ylabel('Eğitim kaybı')
plt.title(f'ANN | {ann_model.hidden_layer_sizes} | {ann_model.n_iter_} epoch')
finish_figure('06_ann_loss.png')

# %%
regression_rows = []
reg_predictions = pd.DataFrame({'source_row': model_data.iloc[test_idx]['source_row'].to_numpy(), 'actual_seconds': yr_test.to_numpy()})
for name, fitted in regression_models.items():
    train_prediction, test_prediction = fitted.predict(X_train), fitted.predict(X_test)
    cv_values = regression_baseline_cv.get(name)
    if cv_values is None:
        search = regression_searches[name]
        cv_mean, cv_std = -search.best_score_, search.cv_results_['std_test_mae'][search.best_index_]
    else:
        cv_mean, cv_std = cv_values.mean(), cv_values.std()
    regression_rows.append({'model': name, 'CV_MAE': cv_mean, 'CV_std': cv_std,
        **{'train_' + k: v for k, v in reg_metrics(yr_train, train_prediction).items()},
        **{'test_' + k: v for k, v in reg_metrics(yr_test, test_prediction).items()}, 'MAPE': np.nan})
    reg_predictions[name] = test_prediction
regression_results = pd.DataFrame(regression_rows)
regression_results.to_csv(OUT / 'regression_metrics.csv', index=False)
reg_predictions.to_csv(OUT / 'regression_test_predictions.csv', index=False)
show_table(regression_results.round(5))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, name in zip(axes, regression_searches):
    actual, predicted = yr_test.to_numpy(), reg_predictions[name].to_numpy()
    ax.scatter(actual, predicted, s=10, alpha=.35, color=COLORS[0])
    upper = max(float(actual.max()), float(predicted.max()))
    ax.plot([0, upper], [0, upper], '--', color=COLORS[1], label='İdeal: tahmin = gerçek')
    ax.set_xscale('symlog', linthresh=.01); ax.set_yscale('symlog', linthresh=.01)
    ax.set(xlabel='Gerçek süre [s]', ylabel='Tahmin edilen süre [s]', title=name)
    ax.legend(fontsize=8)
finish_figure('07_actual_vs_predicted.png')
plt.figure(figsize=(7, 3.2))
plt.scatter(yr_test, reg_predictions[best_regression_name] - yr_test.to_numpy(), s=10, alpha=.4, color=COLORS[0])
plt.xscale('symlog', linthresh=.01); plt.yscale('symlog', linthresh=.01)
plt.axhline(0, color=COLORS[1], linestyle='--')
plt.xlabel('Gerçek süre [s]'); plt.ylabel('Tahmin - gerçek [s]'); plt.title('Süre tahmininin hataları')
finish_figure('08_regression_residuals.png')
save_json('fit_warnings.json', warning_records)

# %% [markdown]
# ## 9. Sonuçları yorumlamayı öğren
# Eğitim skoru yüksek, CV/test düşükse aşırı uyum olasılığı vardır; bunun tek
# açıklaması aşırı uyum değildir, grup farkı da etkili olabilir. İkisi de düşükse
# özelliklerin sınırlı olması veya eksik uyum araştırılır. Sonuçlar CV katları
# arasında çok değişiyorsa tek bir test sayısını kesin başarı gibi sunma.
# Regresyonda küçük MAE ile zayıf R² aynı anda görülebilir: nadir çok uzun
# bağlantılar MSE/RMSE'yi baskılayabilir. Hedef uçlarını silerek sonucu güzelleştirme.
# Küme, saldırı etiketi değildir; paket hacmi/protokol/servis profiliyle yorumlanır.

# %%
class_summary = classification_results.loc[classification_results.model.eq(best_classification_name)].iloc[0]
reg_summary = regression_results.loc[regression_results.model.eq(best_regression_name)].iloc[0]
summary = {
    'classification_selected_by_cv': best_classification_name,
    'classification_test_macro_f1': float(class_summary.test_f1_macro),
    'classification_test_attack_recall': float(class_summary.test_recall_attack),
    'regression_selected_by_cv': best_regression_name,
    'regression_test_MAE_seconds': float(reg_summary.test_MAE),
    'regression_test_R2': float(reg_summary.test_R2),
    'clustering_k': best_k, 'ann_epochs': int(ann_model.n_iter_),
    'ann_hit_max_iter': bool(ann_model.n_iter_ >= ann_model.max_iter),
    'fit_warning_count': len(warning_records),
    'transformed_feature_count': int(Z_train.shape[1]),
    'test_used_for_model_or_k_selection': False,
    'scope': 'UCI RT-IoT2022 benzersiz modelleme kayıtları; aynı X grupları eğitim/test/CV arasında ayrık.',
}
save_json('summary.json', summary)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print('Tüm sonuçlar ve grafikler:', OUT.resolve())
print('Sözlü savunma: X ve iki y nedir? Hız alanları neden çıkarıldı? Gruplu bölme neyi önler?')
print('Macro F1 neden seçildi? Baseline ne öğretiyor? Süre için MAPE neden kullanılmadı?')
print('Kümeler niçin normal/saldırı etiketi değildir? Sonuçlar hangi veriye genellenebilir?')
