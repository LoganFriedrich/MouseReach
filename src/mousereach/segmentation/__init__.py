"""
MouseReach Step 2: Segmentation
==========================

Detect pellet presentation boundaries in DLC tracking data.
"""

# The review widget (Qt, napari) is loaded on first use (PEP 562), not while this
# package is imported: importing any module under mousereach.segmentation runs this
# file first, and the segmentation code that has no window (core, v3) must not pull
# in a GUI toolkit to be imported. ``from mousereach.segmentation import
# BoundaryReviewWidget`` still works.

__all__ = ['BoundaryReviewWidget']


def __getattr__(name):
    if name == "BoundaryReviewWidget":
        from mousereach.segmentation.review_widget import BoundaryReviewWidget
        return BoundaryReviewWidget
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
