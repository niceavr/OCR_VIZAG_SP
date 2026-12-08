Chalk-handwriting version of ../train2 made by training/chalkify.py: font digits rubbed out and rewritten with handwritten MNIST/EMNIST digits drawn as chalk.

BILLET CHALK DIGIT OCR DATASET — 1,000 SYNTHETIC IMAGES

- 800 train, 100 validation, 100 test images.
- Each image contains a generated six-digit billet ID.
- labels.csv gives the exact label for each image.
- Includes varied font-based handwriting-like styles, glyph slant/spacing/size,
  chalk texture, steel/rust texture, brightness, night-like low exposure,
  sensor noise, and multiple blur levels.

IMPORTANT LIMITATION:
These are computer-generated synthetic samples using varied typeface-based
writing styles. They are NOT 1,000 real photographs written by 1,000 different
people. Blur can destroy information; no OCR model can reliably recover digits
that are fully unreadable. Use this set for preliminary robustness training,
then fine-tune and test on real production camera images from multiple writers.
