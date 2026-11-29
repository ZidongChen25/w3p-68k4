import numpy as np
SHANK = {'bolt_m16x50': 0.00253, 'bolt_m24x70': 0.01353, 'bolt_m30x100': 0.01994}
FLATS = {'nut_m24': 0.0252, 'nut_m30': 0.036, 'nut_m36': 0.0454}

def measured_size(style, reading, sensor, gap):
    bands = FLATS if style == 'nut_flat' else SHANK if style in ('bolt_lying', 'bolt_standing', 'bolt_leaning') else {}
    if not bands or not np.isfinite(reading):
        return None
    effective = float(np.interp(reading, sensor, gap))
    distances = sorted(((abs(effective - centre), pid) for pid, centre in bands.items()))
    tolerance = 0.0018 if style == 'nut_flat' else 0.0013
    return distances[0][1] if distances[0][0] <= tolerance else None
