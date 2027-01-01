import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import trajectory_batch as b
b.ROOT=Path('upgrade/fields')
b.ROCKS=[('friendly',14),('intermediate',14),('challenging',14),('friendly',15),('intermediate',15),('challenging',15),('friendly',16),('intermediate',16),('challenging',16),('tarbert',0),('tarbert',1),('upper_ness',0)]
if len(sys.argv)>2: b.ROCKS=b.ROCKS[-3:]
b.generate(int(sys.argv[1]))
