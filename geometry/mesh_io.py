from pathlib import Path
import numpy as np
def readmesh(path):
    lines=Path(path).read_text().splitlines(); out={}
    for key in ('Vertices','Triangles','Edges'):
        i=next(i for i,line in enumerate(lines) if line.strip()==key)
        n=int(lines[i+1]); out[key]=np.array([[float(x) for x in line.split()] for line in lines[i+2:i+2+n]])
    return out
