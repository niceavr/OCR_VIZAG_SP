Chalk-handwriting version of ../train8 made by training/chalkify.py: font digits rubbed out and rewritten with handwritten MNIST/EMNIST digits drawn as chalk.

BILLET OCR — 1,000 DIVERSE SYNTHETIC CHALK DIGIT IMAGES

- Variable digit length: 4 through 10 digits.
- 800 train, 100 validation, 100 test.
- Digit spacing: touching/overlapping, close, normal, and wide.
- Scene conditions: daylight, night, warm/cool spotlights, wet-looking steel,
  hot/warm color cast, soot/darkened surfaces, round and cut-end billet views.
- Varied chalk appearance, font-based handwriting-like glyphs, digit sizes,
  rotations, brightness, contrast, camera noise, blur and sharpening.
- labels.csv provides exact labels and per-image metadata.

IMPORTANT:
These are synthetic computer-generated samples, not real photographs from
1,000 different people. The font variations imitate different writing styles
but cannot represent all real handwriting. Use for pretraining/augmentation,
then fine-tune and validate on actual labeled images from your conveyor camera.
Severely merged, erased, occluded or blurred digits may remain ambiguous.
