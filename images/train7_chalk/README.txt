Chalk-handwriting version of ../train7 made by training/chalkify.py: font digits rubbed out and rewritten with handwritten MNIST/EMNIST digits drawn as chalk.

BILLET CHALK OCR DATASET — 1,000 VARIABLE-LENGTH IMAGES

- Digit strings have variable length: 4, 5, 6, 7, 8, 9, or 10 digits.
- 800 train, 100 validation, 100 test.
- Spacing conditions: touching/overlapping, very close, and normal spacing.
- Lighting: daylight/indoor and nighttime factory-style warm/cool/mixed lamps.
- Image conditions: clear, mild blur, moderate blur, stronger blur, exposure and contrast variation.
- Steel billet face includes rust, dust, scratches and surface texture.
- labels.csv contains the exact text label and metadata for every image.

IMPORTANT LIMITATION:
These are synthetic computer-generated samples using multiple font-based
handwriting-like styles and chalk rendering. They are NOT photographs written
by 1,000 different real people. Use them for preliminary OCR training and
augmentation, then fine-tune and evaluate using real labeled billet images
from the actual conveyor camera. Severe blur, occlusion or merged strokes can
make some digits inherently ambiguous.
