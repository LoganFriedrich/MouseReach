"""Edge-crossing segmenter (): a chain of checks around the project's definition of a cut.

A cut is the instant an edge between two scoring areas passes the middle of the slit. Step 0 (events.py) finds every
tray change from the pose file alone; each check module resolves ONE kind of case and places the cut where people
put it in that kind of case; a cut no check resolves sends the WHOLE video to a person with a plain-words reason.
Never an invented, interpolated or evenly spaced cut. Reaches are never an input. See driver.py.
"""
