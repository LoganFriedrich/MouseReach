"""The facts about the testing apparatus that the tray-chain segmenter relies on, in one place.

Another set-up changes these values (and refits the fitted files in models/); nothing else in the package names the apparatus. Each constant says what it is.
"""

# ---- the tray ------------------------------------------------------------------------------------------------------------------------------------
N_PELLETS = 20          # pellet presentations of a full tray: the tray carries 20 numbered areas, one after the other in front of the slit
N_BOUNDARIES = N_PELLETS + 1    # cuts of a full tray: the cut that starts each of the 20 presentations, and the cut that closes the last one

# ---- the tracked points (names the pose estimation model gives them) --------------------------------------------------------------------------------
SCORING_AREA_CORNERS = ("SABL", "SABR", "SATL", "SATR")     # the four corners of the scoring area of the tray (bottom left / right, top left / right)
SLIT_EDGES = ("BOXL", "BOXR")                               # the fixed points on the two edges of the slit; the slit middle is halfway between them
PARTS = ["SABL", "SABR", "SATL", "SATR", "BOXL", "BOXR"]    # the points the tray-number reader's geometry needs
POSE_POINTS_CACHED = ("SABL", "SABR", "SATL", "SATR", "Pillar", "Pellet")   # points whose x and likelihood are cached from the pose file (Pillar and Pellet: the pellet holder and the pellet)

# ---- the number the tray shows above each area, as the reader crops it -----------------------------------------------------------------------------
RULER_MM = 9            # the ruler of a picture: the distance from the bottom left to the bottom right corner of a scoring area is 9 mm; lengths below are in rulers
PX_PER_RULER = 48       # pixels per ruler in the warped crop the number reader sees
X_LO, X_HI = -0.8, 8.0  # rulers, left and right edge of the crop relative to the middle of the bottom edge of the area in front of the slit (x to the right): the centre and every neighbour to its right that the frame shows
Y_LO, Y_HI = -1.0, 0.15  # rulers, top and bottom edge of the crop (y downward): the band below the pillar where the number is; the mirrored row is lower
CROP_W = int(round((X_HI - X_LO) * PX_PER_RULER))   # pixels, width of the crop
CROP_H = int(round((Y_HI - Y_LO) * PX_PER_RULER))   # pixels, height of the crop
