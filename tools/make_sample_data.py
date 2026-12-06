# /// script
# dependencies = ["scikit-learn"]
# ///
"""Write the real sample datasets used by the playgrounds' "Your data" panel to site/data/samples/*.csv.

All three come from the UCI Machine Learning Repository, CC BY 4.0 (checked on each dataset's page, Dec 2026);
scikit-learn bundles the same tables (its Iris has the two values corrected to match Fisher's paper).
  Iris:   Fisher, R. (1936). Iris [Dataset]. https://doi.org/10.24432/C56C76
  Wine:   Aeberhard, S. & Forina, M. (1992). Wine [Dataset]. https://doi.org/10.24432/C5PC7J
  Breast cancer: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993).
          Breast Cancer Wisconsin (Diagnostic) [Dataset]. https://doi.org/10.24432/C5DW2B
Run:  uv run tools/make_sample_data.py
"""
import csv, os
from sklearn import datasets

OUT = os.path.join(os.path.dirname(__file__), '..', 'site', 'data', 'samples')
os.makedirs(OUT, exist_ok=True)

def write(name, header, rows):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(header); w.writerows(rows)
    print(name, len(rows), 'rows,', len(header), 'columns')

fmt = lambda v: ('%.6g' % v)

d = datasets.load_iris()
cols = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
write('iris.csv', cols + ['species'], [[fmt(v) for v in x] + [d.target_names[t]] for x, t in zip(d.data, d.target)])

d = datasets.load_wine()
cols = ['alcohol', 'malic acid', 'ash', 'alkalinity of ash', 'magnesium', 'total phenols', 'flavanoids',
        'nonflavanoid phenols', 'proanthocyanins', 'color intensity', 'hue', 'OD280/OD315 of diluted wines', 'proline']
write('wine.csv', cols + ['cultivar'], [[fmt(v) for v in x] + ['cultivar %d' % (t + 1)] for x, t in zip(d.data, d.target)])

d = datasets.load_breast_cancer()
write('breast-cancer.csv', list(d.feature_names) + ['diagnosis'], [[fmt(v) for v in x] + [d.target_names[t]] for x, t in zip(d.data, d.target)])
