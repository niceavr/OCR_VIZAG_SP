BILLET DATASET - REAL CHALK GLYPH RECOMBINATION
================================================
1000 six-digit billet images, built from chalk handwritten digit strokes
extracted from the 20 reference photographs supplied by the user.

The digits are real chalk-handwriting crops, not font-rendered characters.
Each new number combines real glyph shapes with modest per-digit scale,
rotation, spacing, pressure, and placement changes.

Folders:
  train/ 800 images
  test/  200 images
  labels.csv contains the exact six-digit label for every image.

Important limitation:
These are synthetic recombinations of the handwriting available in 20 photos.
They are not photographs of 1000 different people. To model truly different
writers, more real handwritten samples from additional people are needed.
