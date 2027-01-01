"""Additional training parents only. Keep separate from the original audit batch."""
import sys
import trajectory_batch as batch
from pathlib import Path
batch.ROOT=Path('training_extra')
batch.ROCKS=[(k,r) for r in (12,13) for k in ('friendly','intermediate','challenging')]
if __name__=='__main__':
    if sys.argv[1]=='audit':
        import os
        batch.ROOT=batch.ROOT.resolve()
        os.chdir(batch.ROOT)
        batch.audit()
    else:
        batch.generate(int(sys.argv[1]))
