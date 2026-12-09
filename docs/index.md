# he_preprocessing

`he_preprocessing` provides image processing, tissue and pen masks, stain
normalization, quality checks, and tile pipelines for hematoxylin and eosin
(H&E) images.

Start with [installation](installation.md), then follow the guide for the task
you need:

- [Explore the modules and functions](api.md)
- [Normalize stain appearance](normalization.md)
- [Configure filters and process batches](pipeline.md)
- [Run tests and reference comparisons](testing.md)

The package supports Python 3.11 or later and NumPy 2.0 or later. Its public
image examples use RGB NumPy arrays with shape `(height, width, 3)`.
