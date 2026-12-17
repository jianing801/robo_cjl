"""Open RPO SW-GP with the 200-update all-task mirror policy (simulation only)."""
from pathlib import Path
import sys

if __name__ == '__main__':
    entry = Path(__file__).resolve().parent / 'robolab/scripts/mujoco/keyboard_sim'
    sys.path.insert(0, str(entry))
    from keyboard_sim import main
    main()
