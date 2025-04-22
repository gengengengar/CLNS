import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))  # Add the project root to the system path

print(f"Project root: {PROJECT_ROOT}")  

# use PROJECT_ROOT path to reach a specific file under ID631_20230729_OF/ID631_20230729_OF.h5
test_h5_file = PROJECT_ROOT / 'ID631_20230729_OF/ID631_20230729_OF.h5'
print(f"Test H5 file: {test_h5_file}")
# check if the file exists
if os.path.exists(test_h5_file):
    print(f"File exists: {test_h5_file}")
else:
    print(f"File does not exist: {test_h5_file}")
