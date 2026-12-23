"""Phone re-segmentation: set a video's segment boundaries from a phone.

- session.py -- the reviewer's walk through the re-segmentation queue (no Qt)

What is asked, what is refused and what is saved are the segmentation fixer's:
the queue and the state of a video come from review/reseg_state.py, the save
gates and the save from review/hand_cuts.py, so a video can be started in one
tool and finished in the other.
"""
