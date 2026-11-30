"""Abstain on recessed-hole views known to confuse the binary pilot."""
from pathlib import Path

import cv2
import numpy as np


def descriptor(patch):
    return cv2.resize(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),(40,40),interpolation=cv2.INTER_AREA)


def similarity(image, reference):
    # Correlate the bore centre with a small translation allowance for rim fitting.
    match = cv2.matchTemplate(image,reference[7:33,7:33],cv2.TM_CCOEFF_NORMED)
    return float(match.max())


class ViewQuality:
    def __init__(self):
        with np.load(Path(__file__).with_name('screw_view_refs.npz'),allow_pickle=False) as refs:
            self.references = {hole:refs[hole] for hole in ('L20','R26')}

    def reason(self, hole, patch, prediction):
        if hole not in self.references or (hole=='R26' and prediction!='missing'):
            return ''
        image = descriptor(patch)
        refs = self.references[hole]
        if hole=='L20':
            # An empty and an installed example have the same visible inner wall.
            if all(similarity(image,ref)>=.85 for ref in refs):
                return '只看见孔壁，请调整角度露出孔底'
        elif any(similarity(image,ref)>=.70 for ref in refs):
            # The model calls known installed appearances empty at oblique angles.
            # A matching positive reference may veto a red vote, never award a green one.
            return '孔口与已装样本相似，请换角度复看'
        return ''
