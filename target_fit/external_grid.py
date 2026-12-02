"""Keep original pixel centres; invertible right/bottom housing, not an image transform."""
import numpy as np

def house(array, grid, fill=0):
    h,w,n=grid
    if array.ndim!=2 or array.shape!=(h,w) or max(h,w)>n or min(h,w)<=0 or n%16:
        raise ValueError('Wrong native grid or non-network housing')
    result=np.full((n,n),fill,dtype=array.dtype)
    result[:h,:w]=array
    return result

def native(array,grid):
    h,w,n=grid
    if array.shape!=(n,n) or n%16 or max(h,w)>n or min(h,w)<=0:raise ValueError('Unexpected output housing')
    return np.ascontiguousarray(array[:h,:w])
