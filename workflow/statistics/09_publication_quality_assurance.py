# Automatically recovered from the research notebook.
# INTERNAL SCRIPT DRAFT -- NOT YET EXECUTION VALIDATED.
# Use only a separate disposable reproduction workspace.

import os as _replication_os
from pathlib import Path as _ReplicationPath

if "COLDSTART_ROOT" not in _replication_os.environ:
    raise RuntimeError(
        "Set COLDSTART_ROOT to a separate reproduction workspace."
    )

_REPLICATION_ROOT = _ReplicationPath(
    _replication_os.environ["COLDSTART_ROOT"]
).expanduser().resolve()

if str(_REPLICATION_ROOT).startswith("/content/drive/"):
    raise RuntimeError(
        "Do not run draft scripts against mounted Google Drive."
    )

if not _REPLICATION_ROOT.is_dir():
    raise RuntimeError("Reproduction workspace does not exist.")


import json
import hashlib
import pandas as pd
import numpy as np

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from matplotlib import font_manager
from IPython.display import display




ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'
FROZEN = RESULTS / 'frozen_publication'
MAIN = RESULTS / 'controlled_regeneration/caf0ffcdc4cf72d8'
ANALYSES = MAIN / 'final_analyses'

REVIEW = ROOT / 'publication_review'
REVIEW.mkdir(parents=True, exist_ok=True)

print("=== PUBLICATION QUALITY ASSURANCE ===")

# ==========================================
# 1. VERIFY ALL FROZEN AND PUBLICATION FILES
# ==========================================

def sha256(path):

    digest = hashlib.sha256()

    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            digest.update(block)

    return digest.hexdigest()


freeze = json.loads(
    (FROZEN / 'publication_freeze.json').read_text()
)

registry_path = FROZEN / 'canonical_artifact_registry.csv'

assert sha256(registry_path) == freeze['registry_sha256']

registry = pd.read_csv(registry_path)

manifest = pd.read_csv(
    FROZEN / 'publication_output_manifest.csv'
)

assert len(registry) == 78
assert len(manifest) == 44

for frame in [registry, manifest]:

    assert frame['relative_path'].is_unique

    for row in frame.itertuples(index=False):

        path = ROOT / row.relative_path

        assert path.is_file(), f"Missing: {path}"
        assert path.stat().st_size == row.bytes
        assert sha256(path) == row.sha256

print("Frozen artifacts verified:", len(registry))
print("Publication artifacts verified:", len(manifest))

# ==========================================
# 2. FIGURE TECHNICAL QUALITY CHECK
# ==========================================

figure_paths = sorted([
    ROOT / path
    for path in manifest['relative_path']
    if path.endswith('.png')
])

assert len(figure_paths) == 12

figure_records = []

for path in figure_paths:

    with Image.open(path) as image:

        width, height = image.size
        dpi = image.info.get('dpi', (0, 0))

        assert width > 0 and height > 0
        assert min(dpi) >= 599

        image.verify()

    pdf = path.with_suffix('.pdf')

    assert pdf.is_file()

    with open(pdf, 'rb') as f:
        assert f.read(5) == b'%PDF-'

    figure_records.append({
        'figure': path.stem,
        'width_pixels': width,
        'height_pixels': height,
        'dpi_x': dpi[0],
        'dpi_y': dpi[1],
        'png_readable': True,
        'pdf_signature_valid': True
    })

figure_audit = pd.DataFrame(figure_records)

figure_audit.to_csv(
    REVIEW / 'figure_technical_audit.csv',
    index=False
)

print("\n=== FIGURE TECHNICAL AUDIT ===\n")
print(figure_audit.to_string(index=False))

# ==========================================
# 3. GENERATE FIGURE REVIEW SHEETS
# ==========================================

font_path = font_manager.findfont('DejaVu Sans')

title_font = ImageFont.truetype(font_path, 36)
label_font = ImageFont.truetype(font_path, 25)

CELL_W = 1400
CELL_H = 1050
HEADER_H = 90

review_sheets = []

for start in range(0, len(figure_paths), 4):

    selected = figure_paths[start:start + 4]

    sheet_number = start // 4 + 1

    sheet = Image.new(
        'RGB',
        (CELL_W * 2, CELL_H * 2 + HEADER_H),
        'white'
    )

    draw = ImageDraw.Draw(sheet)

    draw.text(
        (30, 25),
        f'Cold-Start SPE | Figure Review {sheet_number}/3',
        fill='black',
        font=title_font
    )

    for i, path in enumerate(selected):

        col = i % 2
        row = i // 2

        x = col * CELL_W
        y = HEADER_H + row * CELL_H

        draw.rectangle(
            (x + 10, y + 10,
             x + CELL_W - 10, y + CELL_H - 10),
            outline='#BBBBBB',
            width=2
        )

        draw.text(
            (x + 25, y + 25),
            path.stem,
            fill='black',
            font=label_font
        )

        with Image.open(path) as original:

            thumbnail = ImageOps.contain(
                original.convert('RGB'),
                (CELL_W - 60, CELL_H - 100),
                method=Image.Resampling.LANCZOS
            )

        offset_x = x + (CELL_W - thumbnail.width) // 2

        offset_y = (
            y + 70 +
            (CELL_H - 100 - thumbnail.height) // 2
        )

        sheet.paste(
            thumbnail,
            (offset_x, offset_y)
        )

    output = REVIEW / f'figure_review_{sheet_number}.png'

    sheet.save(output)

    review_sheets.append(output)

    print("\nSaved:", output.name)

    display(ImageOps.contain(
        sheet,
        (1500, 1300)
    ))

assert len(review_sheets) == 3

# ==========================================
# 4. SOURCE-ONLY PERFORMANCE AT N=0
# ==========================================

metrics = pd.read_csv(
    ANALYSES / 'final_secondary_metrics.csv'
)

assert len(metrics) == 2916

source_only = metrics.loc[
    metrics['regime'].eq('SO')
].copy()

assert len(source_only) == 216
assert source_only['history_size'].eq(0).all()

assert set(source_only['source_budget']) == {
    'all', 'fixed'
}

assert np.isfinite(
    source_only[['mae', 'mdae', 'sa']]
).all().all()

source_summary = source_only.groupby(
    ['dataset', 'model', 'source_budget'],
    as_index=False
).agg(
    projects=('project_id', 'nunique'),
    median_project_mae=('mae', 'median'),
    minimum_project_mae=('mae', 'min'),
    maximum_project_mae=('mae', 'max'),
    median_project_mdae=('mdae', 'median'),
    median_project_sa=('sa', 'median')
)

assert len(source_summary) == 24

source_only.to_csv(
    REVIEW / 'S9_source_only_project_results.csv',
    index=False
)

source_summary.to_csv(
    REVIEW / 'S9_source_only_summary.csv',
    index=False
)

print("\n=== SOURCE-ONLY PERFORMANCE AT N=0 ===\n")

print(
    source_summary.round(4).to_string(index=False)
)

# ==========================================
# 5. CONSERVATIVE INTERVAL ENVELOPE TABLE
# ==========================================

stats = pd.read_csv(
    MAIN / 'statistical_revalidation_summary.csv'
)

assert len(stats) == 240

columns = [
    'dataset', 'model', 'source_budget',
    'regime', 'history_size'
]

for metric in ['relative', 'absolute']:

    for field in [
        'estimate',
        'pointwise_lower',
        'pointwise_upper',
        'simultaneous_lower',
        'simultaneous_upper',
        'envelope_lower',
        'envelope_upper',
        'envelope_class'
    ]:

        columns.append(
            f'candidate_{metric}_{field}'
        )

missing = [
    column for column in columns
    if column not in stats.columns
]

assert not missing, f"Missing columns: {missing}"

envelope = stats[columns].copy()

for metric in ['relative', 'absolute']:

    assert envelope[
        f'candidate_{metric}_envelope_class'
    ].eq('inconclusive').all()

    lower = envelope[
        f'candidate_{metric}_envelope_lower'
    ]

    upper = envelope[
        f'candidate_{metric}_envelope_upper'
    ]

    assert lower.le(upper).all()

    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()

envelope.to_csv(
    REVIEW / 'S10_main_interval_envelopes.csv',
    index=False
)

print("\nInterval envelope conditions:", len(envelope))

# ==========================================
# 6. FINAL QUALITY ASSURANCE REPORT
# ==========================================

report = {
    'frozen_artifacts_verified': len(registry),
    'publication_artifacts_verified': len(manifest),
    'figures_technically_verified': len(figure_audit),
    'figure_review_sheets': len(review_sheets),
    'source_only_project_evaluations': len(source_only),
    'source_only_summary_conditions': len(source_summary),
    'interval_envelope_conditions': len(envelope),
    'visual_review_pending': True,
    'frozen_results_modified': False,
    'models_retrained': 0
}

(REVIEW / 'quality_assurance_report.json').write_text(
    json.dumps(report, indent=2)
)

print("\n=== FINAL QUALITY ASSURANCE ===\n")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nReview directory:", REVIEW)

print("\nPUBLICATION TECHNICAL QA: COMPLETED")