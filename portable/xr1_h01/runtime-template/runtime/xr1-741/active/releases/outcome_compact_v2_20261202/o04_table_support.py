"""O04 placement accepts indirect support, but not a dropped/floating box."""
import math

def stable_table_support(table_load, other_load, weight, object_bottom_z, table_top_z):
    values=(table_load,other_load,weight,object_bottom_z,table_top_z)
    if not all(math.isfinite(float(v)) for v in values):return None
    if weight<=0:return None
    above=object_bottom_z-table_top_z+.002
    if above < -1e-6:return False
    if abs(above)<=1e-6:return None
    return max(0.,table_load)+max(0.,other_load)>=max(.01,.10*weight)
