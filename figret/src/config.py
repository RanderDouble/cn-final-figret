import os

FIGRET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PROJECT_DIR = os.path.abspath(os.path.join(FIGRET_DIR, '..'))
DATA_DIR = os.path.join(FIGRET_DIR, 'Data')
RESULT_DIR = os.path.join(FIGRET_DIR, 'Result')
MODEL_DIR = os.path.join(FIGRET_DIR, 'Model')
EXPORT_RESULT_DIR = os.path.join(PROJECT_DIR, 'results', 'figret')

for directory in (RESULT_DIR, MODEL_DIR, EXPORT_RESULT_DIR):
    os.makedirs(directory, exist_ok=True)
